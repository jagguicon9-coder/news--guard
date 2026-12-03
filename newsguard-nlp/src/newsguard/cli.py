"""Command line entry point:  python -m newsguard <command> [options]"""
import argparse
import json
from pathlib import Path

import pandas as pd

from .analyze import load_model
from .data import loaders
from .data.splits import group_split, split, temporal_split
from .evaluation.generalization import (ablation, cross_dataset, detect_source_leakage,
                                        leave_one_source_out)
from .evaluation.metrics import choose_threshold, risk_coverage_curve, summarize
from .evaluation.plots import plot_ablation_svg, plot_calibration_svg, plot_robustness_svg
from .evaluation.robustness import evaluate_perturbations
from .models.baseline import BaselineModel

REPORTS = Path("reports")
MODELS = Path("models")


def add_data_args(p):
    g = p.add_argument_group("data")
    g.add_argument("--data", default="sample", help="'sample' (synthetic demo) or a CSV path")
    g.add_argument("--fake-csv", help="class-per-file layout: CSV of fake articles")
    g.add_argument("--real-csv", help="class-per-file layout: CSV of real articles")
    g.add_argument("--hf", help="Hugging Face dataset name (needs the 'transformer' extra)")
    g.add_argument("--title-col", default="title")
    g.add_argument("--text-col", default="text")
    g.add_argument("--label-col", default="label")
    g.add_argument("--source-col", default=None, help="column naming the outlet (enables cross-source test)")
    g.add_argument("--date-col", default=None, help="column naming the publication date (enables temporal split)")
    g.add_argument("--fake-label", default="1", help="label value meaning 'fake' (CSV: comma list ok)")
    g.add_argument("--split-by", choices=["random", "source", "time"], default="random")
    g.add_argument("--seed", type=int, default=42)


def get_data(a) -> pd.DataFrame:
    if a.fake_csv and a.real_csv:
        return loaders.from_fake_real_csvs(a.fake_csv, a.real_csv, a.title_col, a.text_col)
    if a.hf:
        label = int(a.fake_label) if a.fake_label.lstrip("-").isdigit() else a.fake_label
        return loaders.from_hf(a.hf, a.text_col, a.title_col, a.label_col, label, a.source_col)
    if a.data == "sample":
        return loaders.load("sample")
    return loaders.from_csv(a.data, a.title_col, a.text_col, a.label_col, a.source_col,
                            fake_values=tuple(a.fake_label.split(",")), date_col=a.date_col)


def get_split(a, df: pd.DataFrame):
    mode = getattr(a, "split_by", "random")
    if mode == "source":
        return group_split(df, "source", a.seed)
    if mode == "time":
        return temporal_split(df, "date")
    return split(df, a.seed)


def _save_table(df: pd.DataFrame, name: str):
    REPORTS.mkdir(exist_ok=True)
    df.to_csv(REPORTS / name, index=False)
    print(f"\n{name}\n{df.round(4).to_string(index=False)}")


def cmd_sample(a):
    from .data.sample import make_sample
    path = Path("data/sample/sample_news.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    make_sample(a.n, a.seed).to_csv(path, index=False)
    print(f"Wrote {path} (SYNTHETIC demo data, not real news)")


def cmd_train_baseline(a):
    train, val, test = get_split(a, get_data(a))
    model = BaselineModel(
        scrub=not a.no_scrub,
        use_style=not a.no_style,
        augment=a.augment,
        calibrate=a.calibrate,
        abstain_margin=a.abstain_margin,
        seed=a.seed,
    ).fit(train)
    val_p = model.predict_proba(val)
    model.threshold = choose_threshold(val["label"], val_p, a.min_precision)
    test_p = model.predict_proba(test)
    metrics = summarize(test["label"], test_p, model.threshold)
    print(f"train={len(train)} val={len(val)} test={len(test)}  threshold={model.threshold:.3f}")
    print(json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2))
    print("Saved", model.save(MODELS))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "baseline_metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_calibration_svg(test["label"], test_p, REPORTS / "baseline_calibration.svg")


def cmd_train_transformer(a):
    from .models.transformer import TransformerModel, fine_tune
    train, val, test = get_split(a, get_data(a))
    out = fine_tune(train, val, MODELS / "transformer", a.base_model, a.epochs, a.lr,
                    a.batch_size, a.max_len, not a.no_scrub, a.seed)
    model = TransformerModel.load(out)
    if not a.no_calibrate:
        temp = model.fit_temperature(val)
        print(f"Fitted temperature={temp:.3f}")
    model.threshold = choose_threshold(val["label"], model.predict_proba(val), a.min_precision)
    model.abstain_margin = a.abstain_margin
    model.save_meta()
    test_p = model.predict_proba(test)
    metrics = summarize(test["label"], test_p, model.threshold)
    print(json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "transformer_metrics.json").write_text(json.dumps(metrics, indent=2))
    plot_calibration_svg(test["label"], test_p, REPORTS / "transformer_calibration.svg")


def cmd_evaluate(a):
    _, _, test = get_split(a, get_data(a))
    model = load_model(a.model, MODELS)
    probs = model.predict_proba(test)
    print(json.dumps({k: round(v, 4) for k, v in summarize(
        test["label"], probs, model.threshold).items()}, indent=2))
    rob = evaluate_perturbations(model.predict_proba, test, model.threshold)
    _save_table(rob, f"{a.model}_robustness.csv")
    rc = risk_coverage_curve(test["label"], probs, model.threshold)
    _save_table(rc, f"{a.model}_risk_coverage.csv")
    plot_calibration_svg(test["label"], probs, REPORTS / f"{a.model}_calibration.svg")
    plot_robustness_svg(rob, REPORTS / f"{a.model}_robustness.svg")


def cmd_ablation(a):
    train, _, test = get_split(a, get_data(a))
    df = ablation(train, test)
    _save_table(df, "ablation.csv")
    plot_ablation_svg(df, REPORTS / "ablation.svg")


def cmd_crosssource(a):
    df = get_data(a)
    if df["source"].nunique() < 2:
        raise SystemExit("Need a source column with >= 2 outlets (use --source-col).")
    _save_table(leave_one_source_out(df), "cross_source.csv")


def cmd_leakage_check(a):
    df = get_data(a)
    if df["source"].nunique() < 2:
        raise SystemExit("Need a source column with >= 2 outlets (use --source-col).")
    summary, tokens = detect_source_leakage(df, scrub=not a.no_scrub, top_k=a.top_k, seed=a.seed)
    print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in summary.items()}, indent=2))
    _save_table(tokens, "source_leakage.csv")


def cmd_cross_dataset(a):
    train_df = loaders.load(a.train_data, title_col=a.title_col, text_col=a.text_col,
                            label_col=a.label_col, source_col=a.source_col,
                            fake_values=tuple(a.fake_label.split(",")))
    test_df = loaders.load(a.test_data, title_col=a.title_col, text_col=a.text_col,
                           label_col=a.label_col, source_col=a.source_col,
                           fake_values=tuple(a.fake_label.split(",")))
    train, val, _ = split(train_df, a.seed)
    metrics = cross_dataset(train, test_df, val_df=val, min_precision=a.min_precision,
                            scrub=not a.no_scrub, use_style=not a.no_style,
                            augment=a.augment, calibrate=a.calibrate)
    print(json.dumps({k: round(v, 4) for k, v in metrics.items()}, indent=2))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "cross_dataset_metrics.json").write_text(json.dumps(metrics, indent=2))


def cmd_predict(a):
    from .analyze import analyze
    from .data.url_fetch import fetch_article

    model = load_model(a.model, MODELS)
    if a.input_csv:
        df = pd.read_csv(a.input_csv)
        if a.title_col not in df:
            df[a.title_col] = ""
        scored_in = pd.DataFrame({"title": df[a.title_col], "text": df[a.text_col]})
        probs = model.predict_proba(scored_in)
        margin = getattr(model, "abstain_margin", 0.0) if a.abstain_margin is None else a.abstain_margin
        df["p_fake"] = probs
        df["abstained"] = [bool(margin > 0 and abs(p - model.threshold) < margin) for p in probs]
        df["prediction"] = [
            "uncertain (verify source)" if abst else ("likely fake" if p >= model.threshold else "likely real")
            for p, abst in zip(probs, df["abstained"])
        ]
        out_path = Path(a.output_csv or "reports/predictions.csv")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"Wrote {len(df)} predictions to {out_path}")
        return

    title, text = a.title or "", a.text or ""
    if a.url:
        title, text = fetch_article(a.url)
    elif a.file:
        text = Path(a.file).read_text(encoding="utf-8")

    res = analyze(model, title, text, abstain_margin=a.abstain_margin)
    print(f"{res['label']}  (P(fake) = {res['p_fake']:.3f}, threshold {res['threshold']:.2f})")
    if "features" in res:
        print("\nTop contributing features:\n", res["features"].round(3).to_string(index=False))
    if len(res["sentences"]):
        print("\nSentence influence (+ pushes toward fake):")
        for _, r in res["sentences"].iterrows():
            print(f"  {r['delta']:+.3f}  {r['sentence'][:100]}")


def cmd_serve(a):
    from .app.api import run_server

    print(f"Starting NewsGuard aiohttp UI & API at http://{a.host}:{a.port}")
    run_server(a.model, MODELS, host=a.host, port=a.port, abstain_margin=a.abstain_margin)


def build_parser():
    p = argparse.ArgumentParser(prog="newsguard", description="Fake-news detection with NLP")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("sample", help="write the synthetic demo CSV")
    s.add_argument("--n", type=int, default=800)
    s.add_argument("--seed", type=int, default=7)
    s.set_defaults(fn=cmd_sample)

    s = sub.add_parser("train-baseline", help="TF-IDF + stylometry + LogReg")
    add_data_args(s)
    s.add_argument("--no-scrub", action="store_true", help="keep outlet fingerprints (leaky)")
    s.add_argument("--no-style", action="store_true", help="drop stylometric features")
    s.add_argument("--augment", action="store_true", help="train with presentation perturbations")
    s.add_argument("--calibrate", choices=["none", "isotonic", "sigmoid"], default="none")
    s.add_argument("--abstain-margin", type=float, default=0.0)
    s.add_argument("--min-precision", type=float, default=None,
                   help="choose the threshold with best recall at this precision")
    s.set_defaults(fn=cmd_train_baseline)

    s = sub.add_parser("train-transformer", help="fine-tune a transformer (needs extras + GPU ideally)")
    add_data_args(s)
    s.add_argument("--base-model", default="distilbert-base-uncased")
    s.add_argument("--epochs", type=int, default=2)
    s.add_argument("--lr", type=float, default=3e-5)
    s.add_argument("--batch-size", type=int, default=16)
    s.add_argument("--max-len", type=int, default=256)
    s.add_argument("--no-scrub", action="store_true")
    s.add_argument("--no-calibrate", action="store_true", help="skip validation temperature scaling")
    s.add_argument("--abstain-margin", type=float, default=0.0)
    s.add_argument("--min-precision", type=float, default=None)
    s.set_defaults(fn=cmd_train_transformer)

    s = sub.add_parser("evaluate", help="test metrics, perturbation robustness, risk-coverage, and SVG plots")
    add_data_args(s)
    s.add_argument("--model", choices=["baseline", "transformer"], default="baseline")
    s.set_defaults(fn=cmd_evaluate)

    s = sub.add_parser("ablation", help="scrubbing x stylometry grid")
    add_data_args(s)
    s.set_defaults(fn=cmd_ablation)

    s = sub.add_parser("cross-source", help="leave-one-outlet-out generalization")
    add_data_args(s)
    s.set_defaults(fn=cmd_crosssource)

    s = sub.add_parser("leakage-check", help="audit whether outlets remain identifiable after scrubbing")
    add_data_args(s)
    s.add_argument("--no-scrub", action="store_true")
    s.add_argument("--top-k", type=int, default=8)
    s.set_defaults(fn=cmd_leakage_check)

    s = sub.add_parser("cross-dataset", help="train on one dataset and evaluate on another")
    s.add_argument("--train-data", required=True)
    s.add_argument("--test-data", required=True)
    s.add_argument("--title-col", default="title")
    s.add_argument("--text-col", default="text")
    s.add_argument("--label-col", default="label")
    s.add_argument("--source-col", default=None)
    s.add_argument("--fake-label", default="1")
    s.add_argument("--no-scrub", action="store_true")
    s.add_argument("--no-style", action="store_true")
    s.add_argument("--augment", action="store_true")
    s.add_argument("--calibrate", choices=["none", "isotonic", "sigmoid"], default="none")
    s.add_argument("--min-precision", type=float, default=None)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(fn=cmd_cross_dataset)

    s = sub.add_parser("predict", help="analyze one article, a URL, or a CSV batch")
    s.add_argument("--model", choices=["baseline", "transformer"], default="baseline")
    s.add_argument("--title", default="")
    s.add_argument("--text")
    s.add_argument("--file", help="read the article body from a text file")
    s.add_argument("--url", help="fetch article headline and body from a URL")
    s.add_argument("--input-csv", help="batch score all rows in a CSV")
    s.add_argument("--output-csv", help="output path for --input-csv")
    s.add_argument("--title-col", default="title")
    s.add_argument("--text-col", default="text")
    s.add_argument("--abstain-margin", type=float, default=None)
    s.set_defaults(fn=cmd_predict)

    s = sub.add_parser("serve", help="run the aiohttp web UI & REST API server")
    s.add_argument("--model", choices=["baseline", "transformer"], default="baseline")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--abstain-margin", type=float, default=0.0)
    s.set_defaults(fn=cmd_serve)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
