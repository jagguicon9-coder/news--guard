import numpy as np
import pandas as pd
import pytest

from newsguard.analyze import analyze
from newsguard.app.api import create_app
from newsguard.data.loaders import load
from newsguard.data.splits import dedupe, group_split, split, temporal_split
from newsguard.data.url_fetch import UrlFetchError, extract_from_html, sanitize_url
from newsguard.evaluation.generalization import (ablation, cross_dataset, detect_source_leakage,
                                                  leave_one_source_out)
from newsguard.evaluation.metrics import choose_threshold, risk_coverage_curve, summarize
from newsguard.evaluation.plots import plot_ablation_svg, plot_calibration_svg, plot_robustness_svg
from newsguard.evaluation.robustness import PERTURBATIONS, evaluate_perturbations
from newsguard.explain.linear import global_top_words
from newsguard.explain.sentences import sentence_attribution
from newsguard.models.baseline import BaselineModel


@pytest.fixture(scope="module")
def data():
    return split(load("sample"))


@pytest.fixture(scope="module")
def model(data):
    return BaselineModel().fit(data[0])


def test_split_has_no_overlap_and_both_classes(data):
    train, val, test = data
    keys = [set((d["title"] + d["text"]).tolist()) for d in data]
    assert not (keys[0] & keys[1]) and not (keys[0] & keys[2]) and not (keys[1] & keys[2])
    assert all(d["label"].nunique() == 2 for d in data)


def test_dedupe_drops_near_duplicates():
    df = pd.DataFrame({"title": ["A story", "A  STORY!"], "text": ["Same body.", "same body"],
                       "label": [0, 0], "source": ["x", "x"]})
    assert len(dedupe(df)) == 1


def test_baseline_learns_and_roundtrips(tmp_path, model, data):
    test = data[2]
    m = summarize(test["label"], model.predict_proba(test))
    # The synthetic sample deliberately writes 15% of articles "against type", so the ceiling is
    # ~0.85 AUC. We only check the model is clearly better than chance.
    assert m["roc_auc"] > 0.65
    model.save(tmp_path)
    again = BaselineModel.load(tmp_path)
    assert np.allclose(again.predict_proba(test), model.predict_proba(test))


def test_threshold_respects_min_precision(model, data):
    val = data[1]
    p = model.predict_proba(val)
    t = choose_threshold(val["label"], p, min_precision=0.95)
    assert summarize(val["label"], p, t)["precision"] >= 0.95


def test_robustness_table_shape(model, data):
    table = evaluate_perturbations(model.predict_proba, data[2])
    assert list(table["perturbation"]) == ["clean", *PERTURBATIONS]
    assert table["delta_f1"].iloc[0] == 0.0


def test_sentence_attribution_finds_the_driver():
    def fake_model(df):  # stub: P(fake) rises with each occurrence of "BOMBSHELL"
        return np.array([min(0.1 + 0.4 * t.count("BOMBSHELL"), 1.0) for t in df["text"]])

    out = sentence_attribution(fake_model, "t", "Calm line. BOMBSHELL claim here! Another calm line.")
    assert len(out) == 3
    assert out["delta"].idxmax() == 1 and out["delta"].iloc[0] == 0


def test_analyze_end_to_end(model):
    res = analyze(model, "SHOCKING truth EXPOSED!!!", "THEY are hiding the truth!!! Wake up!")
    assert 0 <= res["p_fake"] <= 1
    assert res["label"] in {"likely fake", "likely real"}
    assert {"sentences", "features", "style"} <= set(res)


def test_global_words_split_by_class(model):
    words = global_top_words(model, k=5)
    assert len(words["fake"]) == 5 and len(words["real"]) == 5


def test_ablation_and_cross_source(data):
    grid = ablation(data[0], data[2])
    assert len(grid) == 4
    # The sample plants an outlet dateline on real articles: leaving it in must inflate AUC.
    leaky = grid[~grid["scrub_artifacts"] & ~grid["stylometry"]]["roc_auc"].iloc[0]
    clean = grid[grid["scrub_artifacts"] & ~grid["stylometry"]]["roc_auc"].iloc[0]
    assert leaky > clean
    cross = leave_one_source_out(load("sample"), min_rows=50)
    assert len(cross) >= 2


def test_group_and_temporal_splits():
    df = load("sample").copy()
    tr, va, te = group_split(df, "source", seed=42)
    assert not (set(tr["source"]) & set(te["source"]))
    df["date"] = pd.date_range("2026-01-01", periods=len(df), freq="D")
    t1, t2, t3 = temporal_split(df, "date")
    assert len(t1) > 0 and len(t2) > 0 and len(t3) > 0
    assert t1["date"].max() <= t2["date"].min() <= t3["date"].min()


def test_calibration_augment_and_abstention(tmp_path, data):
    train, val, test = data
    cal_model = BaselineModel(augment=True, calibrate="isotonic", abstain_margin=0.5).fit(train)
    probs = cal_model.predict_proba(test)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    rc = risk_coverage_curve(test["label"], probs, cal_model.threshold)
    assert len(rc) == 6 and rc["coverage"].iloc[0] == 1.0
    res = analyze(cal_model, "Neutral title", "Officials confirmed the annual budget review.")
    assert res["abstained"] is True and res["label"] == "uncertain (verify source)"
    cal_model.save(tmp_path)
    loaded = BaselineModel.load(tmp_path)
    assert np.allclose(loaded.predict_proba(val), cal_model.predict_proba(val))


def test_leakage_cross_dataset_plots_and_html(tmp_path, data):
    df = load("sample")
    summary, tokens = detect_source_leakage(df, scrub=True, top_k=3)
    assert summary["n_sources"] == 4 and len(tokens) == 12
    metrics = cross_dataset(data[0], data[2], val_df=data[1])
    assert "roc_auc" in metrics

    p = data[0]  # just shapes for SVG generation
    probs = BaselineModel().fit(p).predict_proba(data[2])
    rob = evaluate_perturbations(BaselineModel().fit(p).predict_proba, data[2])
    abl = ablation(data[0], data[2])
    for svg in (
        plot_calibration_svg(data[2]["label"], probs, tmp_path / "cal.svg"),
        plot_robustness_svg(rob, tmp_path / "rob.svg"),
        plot_ablation_svg(abl, tmp_path / "abl.svg"),
    ):
        assert svg.exists() and "<svg" in svg.read_text(encoding="utf-8")

    title, body = extract_from_html(
        "<html><head><meta property='og:title' content='City Budget Passed'></head>"
        "<body><article><p>Council members voted Thursday to approve the municipal budget.</p></article></body></html>"
    )
    assert title == "City Budget Passed" and "municipal budget" in body
    doubled = "https://example.com/news/story?a=1https://example.com/news/story?a=1"
    assert sanitize_url(doubled) == "https://example.com/news/story?a=1"
    try:
        sanitize_url("not-a-url")
        assert False, "expected UrlFetchError"
    except UrlFetchError:
        pass


def test_api_endpoints(tmp_path, model):
    import asyncio
    from aiohttp.test_utils import TestClient, TestServer

    model.save(tmp_path)
    app = create_app("baseline", tmp_path, abstain_margin=0.05)

    async def exercise():
        async with TestClient(TestServer(app)) as client:
            r_ui = await client.get("/")
            assert r_ui.status == 200 and "NewsGuard NLP" in await r_ui.text()

            r_h = await client.get("/health")
            d_h = await r_h.json()
            assert r_h.status == 200 and d_h["server"] == "aiohttp"

            r_a = await client.post("/api/analyze", json={"title": "SHOCKING news!!!", "text": "Wake up, they are hiding it!"})
            d_a = await r_a.json()
            assert r_a.status == 200 and "p_fake" in d_a

            r_b = await client.post("/api/batch", json={"articles": [{"title": "Budget review", "text": "Officials confirmed figures."}]})
            d_b = await r_b.json()
            assert r_b.status == 200 and len(d_b["results"]) == 1

            r_p = await client.post("/api/perturb", json={"title": "Budget review", "text": "Officials confirmed figures."})
            assert r_p.status == 200 and len((await r_p.json())["results"]) >= 3

            r_r = await client.get("/api/reports")
            assert r_r.status == 200 and "tables" in await r_r.json()

            r_u = await client.post("/api/fetch-url", json={"url": "bad-url"})
            assert r_u.status == 400 and "error" in await r_u.json()

            r_e = await client.post("/api/extract-html", json={"content": "<h1>Headline</h1><p>First body sentence with enough words.</p>"})
            assert r_e.status == 200 and (await r_e.json())["title"] == "Headline"

    asyncio.run(exercise())
