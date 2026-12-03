"""Demo app:  streamlit run src/newsguard/app/streamlit_app.py"""
import html
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # allow running without install

from newsguard.analyze import analyze, load_model  # noqa: E402
from newsguard.data.url_fetch import UrlFetchError, fetch_article, sanitize_url  # noqa: E402
from newsguard.evaluation.robustness import PERTURBATIONS, perturb  # noqa: E402
from newsguard.explain.linear import global_top_words  # noqa: E402

PRESETS = {
    "(custom)": ("", ""),
    "Calm factual report": (
        "Central bank reviews interest rates",
        "WASHINGTON (Ledger Wire) - Officials said the central bank would review interest rates "
        "after a 4 percent change reported in 2025. According to a statement, \"interest rates will "
        "be assessed again next quarter,\" a spokesperson told reporters.",
    ),
    "Sensational clickbait": (
        "SHOCKING truth about interest rates they are hiding!!!",
        "THEY don't want you to know the TRUTH about interest rates!!! Share before it gets BANNED! "
        "You won't believe what leaked... the media is LYING to you!!!",
    ),
    "Sensational real (against type)": (
        "EXPOSED: the rail fares review",
        "A study of 32 households found rail fares shifted modestly, researchers said on Friday. "
        "The transport department confirmed figures were revised, officials announced.",
    ),
}

st.set_page_config(page_title="NewsGuard NLP", layout="wide")
st.title("NewsGuard NLP")
st.warning(
    "This model scores **writing style and wording**, not truth. It cannot fact-check a claim. "
    "Treat the result as a prompt to verify the source, never as a verdict."
)

with st.sidebar:
    kind = st.radio("Model", ["baseline", "transformer"])
    models_dir = st.text_input("Models folder", "models")
    abstain_margin = st.slider("Abstain margin around threshold", 0.0, 0.25, 0.05, 0.01)


@st.cache_resource
def get_model(kind, models_dir):
    return load_model(kind, models_dir)


try:
    model = get_model(kind, models_dir)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not load the {kind} model from '{models_dir}': {exc}")
    st.code("python -m newsguard train-baseline", language="bash")
    st.stop()

tab_single, tab_batch, tab_reports = st.tabs(["Analyze Article", "Batch CSV", "Diagnostics & Reports"])

with tab_single:
    c_pre, c_url, c_fetch = st.columns([1.2, 2, 0.6])
    with c_pre:
        preset = st.selectbox("Load example", list(PRESETS))
    with c_url:
        url = st.text_input("Or fetch from URL", placeholder="https://example.com/news-article")
    with c_fetch:
        st.write("")
        st.write("")
        fetch_clicked = st.button("Fetch URL")

    if preset != "(custom)" and st.session_state.get("_last_preset") != preset:
        st.session_state["headline_input"], st.session_state["body_input"] = PRESETS[preset]
        st.session_state["_last_preset"] = preset

    if fetch_clicked and url.strip():
        try:
            cleaned_url = sanitize_url(url)
            fetched_title, fetched_body = fetch_article(cleaned_url)
            st.session_state["headline_input"] = fetched_title
            st.session_state["body_input"] = fetched_body
            st.success(f"Fetched article text from {cleaned_url}")
        except UrlFetchError as exc:
            st.error(str(exc))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not fetch URL: {exc}")

    title = st.text_input("Headline", key="headline_input")
    text = st.text_area("Article body", height=220, key="body_input")

    if st.button("Analyze", type="primary") and (title.strip() or text.strip()):
        res = analyze(model, title, text, abstain_margin=abstain_margin)
        left, right = st.columns([1, 2])

        with left:
            st.metric("P(fake)", f"{res['p_fake']:.1%}", res["label"], delta_color="off")
            st.progress(min(max(res["p_fake"], 0.0), 1.0))
            st.caption(f"Decision threshold: {res['threshold']:.2f} | Abstain margin: ±{abstain_margin:.2f}")
            st.subheader("Style signals")
            style_df = pd.DataFrame(
                [{"feature": k, "value": round(v, 3)} for k, v in res["style"].items()]
            )
            st.dataframe(style_df, hide_index=True, use_container_width=True)

        with right:
            st.subheader("Which sentences drive the score")
            st.caption("Red pushes toward fake, blue toward real (removing the sentence changes P(fake)).")
            sents = res.get("sentences")
            if sents is not None and len(sents):
                scale = max(sents["delta"].abs().max(), 1e-6)
                spans = []
                for _, r in sents.iterrows():
                    a = min(abs(r["delta"]) / scale, 1.0) * 0.6
                    color = f"rgba(220,60,60,{a:.2f})" if r["delta"] > 0 else f"rgba(60,110,220,{a:.2f})"
                    spans.append(f'<span style="background:{color};padding:2px 3px;border-radius:3px" '
                                 f'title="{r["delta"]:+.3f}">{html.escape(r["sentence"])}</span>')
                st.markdown(" ".join(spans), unsafe_allow_html=True)
            else:
                st.write("No body text to explain.")

            if "features" in res and len(res["features"]):
                st.subheader("Top features (baseline)")
                st.dataframe(res["features"].round(3), hide_index=True, use_container_width=True)

            st.subheader("Live perturbation sensitivity")
            base_df = pd.DataFrame([{"title": title, "text": text}])
            sim_rows = []
            for p_name in ("shout_title", "exclaim_title", "clickbait_prefix", "strip_outlet_tags", "typos"):
                if p_name in PERTURBATIONS:
                    p_df = perturb(base_df, p_name, seed=0)
                    p_val = float(model.predict_proba(p_df)[0])
                    sim_rows.append({
                        "perturbation": p_name,
                        "new_p_fake": round(p_val, 3),
                        "shift": round(p_val - res["p_fake"], 3),
                    })
            st.dataframe(pd.DataFrame(sim_rows), hide_index=True, use_container_width=True)

with tab_batch:
    uploaded = st.file_uploader("Upload CSV with title & text columns", type=["csv"])
    if uploaded is not None:
        batch_df = pd.read_csv(uploaded)
        cols = list(batch_df.columns)
        t_col = st.selectbox("Title column", ["(none)"] + cols, index=(cols.index("title") + 1 if "title" in cols else 0))
        b_col = st.selectbox("Body text column", cols, index=(cols.index("text") if "text" in cols else 0))
        if st.button("Score CSV"):
            in_df = pd.DataFrame({
                "title": batch_df[t_col] if t_col != "(none)" else "",
                "text": batch_df[b_col],
            })
            probs = model.predict_proba(in_df)
            out_df = batch_df.copy()
            out_df["p_fake"] = probs.round(4)
            out_df["abstained"] = [bool(abstain_margin > 0 and abs(p - model.threshold) < abstain_margin) for p in probs]
            out_df["prediction"] = [
                "uncertain" if abst else ("likely fake" if p >= model.threshold else "likely real")
                for p, abst in zip(probs, out_df["abstained"])
            ]
            st.dataframe(out_df.head(100), use_container_width=True)
            st.download_button("Download predictions CSV", out_df.to_csv(index=False), "newsguard_predictions.csv", "text/csv")

with tab_reports:
    reports_dir = Path("reports")
    m_path = reports_dir / f"{kind}_metrics.json"
    if m_path.exists():
        st.subheader(f"{kind.title()} Test Metrics")
        st.json(json.loads(m_path.read_text()))
    for label, fname in (
        ("Ablation (scrub x stylometry)", "ablation.csv"),
        ("Perturbation Robustness", f"{kind}_robustness.csv"),
        ("Risk-Coverage (abstention)", f"{kind}_risk_coverage.csv"),
        ("Cross-Source Generalization", "cross_source.csv"),
        ("Source Leakage Audit", "source_leakage.csv"),
    ):
        fpath = reports_dir / fname
        if fpath.exists():
            st.subheader(label)
            st.dataframe(pd.read_csv(fpath), hide_index=True, use_container_width=True)
    if getattr(model, "kind", "") == "baseline":
        st.subheader("Global Top Word N-grams")
        top = global_top_words(model, k=12)
        c1, c2 = st.columns(2)
        c1.write("**Fake-leaning n-grams**")
        c1.write(top["fake"])
        c2.write("**Real-leaning n-grams**")
        c2.write(top["real"])
