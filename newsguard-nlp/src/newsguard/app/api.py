"""aiohttp web UI and REST API server for NewsGuard NLP."""
import json
from pathlib import Path

from aiohttp import web
import pandas as pd

from ..analyze import analyze, load_model
from ..data.url_fetch import UrlFetchError, fetch_article_async, sanitize_url
from ..evaluation.robustness import PERTURBATIONS, perturb
from .ui_html import INDEX_HTML


def _serialize_analysis(res: dict) -> dict:
    out = {
        "p_fake": float(res["p_fake"]),
        "label": res["label"],
        "abstained": bool(res.get("abstained", False)),
        "abstain_margin": float(res.get("abstain_margin", 0.0)),
        "threshold": float(res["threshold"]),
        "style": {k: float(v) for k, v in res["style"].items()},
    }
    if "sentences" in res and len(res["sentences"]):
        out["sentences"] = [
            {"sentence": r["sentence"], "delta": float(r["delta"])}
            for _, r in res["sentences"].iterrows()
        ]
    else:
        out["sentences"] = []
    if "features" in res and len(res["features"]):
        out["features"] = [
            {"block": r["block"], "feature": r["feature"], "contribution": float(r["contribution"])}
            for _, r in res["features"].iterrows()
        ]
    else:
        out["features"] = []
    return out


def create_app(
    model_kind: str = "baseline",
    models_dir: str | Path = "models",
    abstain_margin: float = 0.0,
    reports_dir: str | Path = "reports",
) -> web.Application:
    model = load_model(model_kind, Path(models_dir))
    if abstain_margin:
        model.abstain_margin = abstain_margin
    reports_path = Path(reports_dir)

    async def index(request: web.Request) -> web.Response:
        return web.Response(text=INDEX_HTML, content_type="text/html")

    async def health(request: web.Request) -> web.Response:
        return web.json_response({
            "status": "ok",
            "server": "aiohttp",
            "model": getattr(model, "kind", model_kind),
            "threshold": float(model.threshold),
            "abstain_margin": float(getattr(model, "abstain_margin", 0.0)),
        })

    async def fetch_url_endpoint(request: web.Request) -> web.Response:
        payload = await request.json()
        raw_url = payload.get("url") or ""
        try:
            clean_url = sanitize_url(raw_url)
            title, text = await fetch_article_async(clean_url)
        except UrlFetchError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"url": clean_url, "title": title, "text": text})

    async def extract_html_endpoint(request: web.Request) -> web.Response:
        from ..data.url_fetch import extract_from_html

        payload = await request.json()
        raw = payload.get("content") or ""
        if "<" in raw and ">" in raw:
            title, text = extract_from_html(raw)
        else:
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
            title = lines[0] if lines else ""
            text = "\n\n".join(lines[1:]) if len(lines) > 1 else ""
        if not (title.strip() or text.strip()):
            return web.json_response({"error": "Could not extract headline or text from file."}, status=400)
        return web.json_response({"title": title, "text": text})

    async def analyze_endpoint(request: web.Request) -> web.Response:
        payload = await request.json()
        raw_url = (payload.get("url") or "").strip()
        title = payload.get("title") or ""
        text = payload.get("text") or ""
        if raw_url and not (title or text):
            try:
                title, text = await fetch_article_async(raw_url)
            except UrlFetchError as exc:
                return web.json_response({"error": str(exc)}, status=400)
        if not (title.strip() or text.strip()):
            return web.json_response({"error": "Provide 'title'/'text' or a valid 'url'."}, status=400)

        explain = bool(payload.get("explain_sentences", True))
        margin = payload.get("abstain_margin")
        res = analyze(
            model,
            title,
            text,
            explain_sentences=explain,
            abstain_margin=float(margin) if margin is not None else None,
        )
        body = _serialize_analysis(res)
        body["title"] = title
        return web.json_response(body)

    async def perturb_endpoint(request: web.Request) -> web.Response:
        payload = await request.json()
        title = payload.get("title") or ""
        text = payload.get("text") or ""
        base_df = pd.DataFrame([{"title": title, "text": text}])
        base_p = float(model.predict_proba(base_df)[0])
        results = []
        for name in ("shout_title", "exclaim_title", "clickbait_prefix", "strip_outlet_tags", "typos"):
            if name in PERTURBATIONS:
                p_val = float(model.predict_proba(perturb(base_df, name, seed=0))[0])
                results.append({
                    "perturbation": name,
                    "new_p_fake": round(p_val, 4),
                    "shift": round(p_val - base_p, 4),
                })
        return web.json_response({"base_p_fake": round(base_p, 4), "results": results})

    async def batch_endpoint(request: web.Request) -> web.Response:
        payload = await request.json()
        articles = payload.get("articles") or []
        if not articles:
            return web.json_response({"error": "Provide a non-empty 'articles' list."}, status_code=400)
        margin = float(payload.get("abstain_margin", getattr(model, "abstain_margin", 0.0)))
        df = pd.DataFrame([
            {"title": a.get("title", ""), "text": a.get("text", "")}
            for a in articles
        ])
        probs = model.predict_proba(df)
        items = []
        for p in probs:
            pf = float(p)
            abstained = bool(margin > 0.0 and abs(pf - model.threshold) < margin)
            label = "uncertain (verify source)" if abstained else ("likely fake" if pf >= model.threshold else "likely real")
            items.append({"p_fake": pf, "label": label, "abstained": abstained})
        return web.json_response({"threshold": float(model.threshold), "results": items})

    async def reports_endpoint(request: web.Request) -> web.Response:
        kind = getattr(model, "kind", model_kind)
        metrics_file = reports_path / f"{kind}_metrics.json"
        metrics = json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.exists() else None
        tables = []
        for label, fname in (
            ("Ablation (scrub x stylometry)", "ablation.csv"),
            ("Perturbation Robustness", f"{kind}_robustness.csv"),
            ("Risk-Coverage (abstention)", f"{kind}_risk_coverage.csv"),
            ("Cross-Source Generalization", "cross_source.csv"),
            ("Source Leakage Audit", "source_leakage.csv"),
        ):
            fpath = reports_path / fname
            if fpath.exists():
                df = pd.read_csv(fpath).round(4)
                tables.append({"name": label, "rows": df.to_dict(orient="records")})
        svgs = []
        for fname in (f"{kind}_calibration.svg", f"{kind}_robustness.svg", "ablation.svg"):
            spath = reports_path / fname
            if spath.exists():
                svgs.append({"name": fname, "content": spath.read_text(encoding="utf-8")})
        return web.json_response({"metrics": metrics, "tables": tables, "svgs": svgs})

    app = web.Application(client_max_size=16 * 1024 * 1024)
    app.add_routes([
        web.get("/", index),
        web.get("/health", health),
        web.post("/fetch-url", fetch_url_endpoint),
        web.post("/api/fetch-url", fetch_url_endpoint),
        web.post("/api/extract-html", extract_html_endpoint),
        web.post("/analyze", analyze_endpoint),
        web.post("/api/analyze", analyze_endpoint),
        web.post("/batch", batch_endpoint),
        web.post("/api/batch", batch_endpoint),
        web.post("/api/perturb", perturb_endpoint),
        web.get("/api/reports", reports_endpoint),
    ])
    return app


def run_server(model_kind: str = "baseline", models_dir: str | Path = "models",
               host: str = "127.0.0.1", port: int = 8000, abstain_margin: float = 0.0):
    app = create_app(model_kind=model_kind, models_dir=models_dir, abstain_margin=abstain_margin)
    web.run_app(app, host=host, port=port)


if __name__ == "__main__":
    run_server()
