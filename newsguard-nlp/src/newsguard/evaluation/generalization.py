"""Generalization & leakage experiments: outlet transfer, cross-dataset eval, and source-leakage audit."""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from ..models.baseline import BaselineModel
from ..text.cleaning import clean, scrub_artifacts
from .metrics import choose_threshold, summarize


def leave_one_source_out(df: pd.DataFrame, make_model=BaselineModel, min_rows: int = 50,
                         **model_kwargs) -> pd.DataFrame:
    """Train on every outlet except one, test on the held-out outlet.

    A big gap versus the in-distribution score means the model keys on outlet-specific cues.
    """
    rows = []
    for src, held in df.groupby("source"):
        train = df[df["source"] != src]
        if len(held) < min_rows or held["label"].nunique() < 2 or train["label"].nunique() < 2:
            continue
        model = make_model(**model_kwargs).fit(train)
        m = summarize(held["label"], model.predict_proba(held))
        rows.append({"held_out_source": src, "n": m["n"], "f1": m["f1"],
                     "roc_auc": m["roc_auc"], "ece": m["ece"]})
    return pd.DataFrame(rows)


def ablation(train: pd.DataFrame, test: pd.DataFrame, make_model=BaselineModel,
             **model_kwargs) -> pd.DataFrame:
    """2x2 grid: outlet-artifact scrubbing on/off x stylometric features on/off."""
    rows = []
    for scrub in (False, True):
        for use_style in (False, True):
            model = make_model(scrub=scrub, use_style=use_style, **model_kwargs).fit(train)
            m = summarize(test["label"], model.predict_proba(test))
            rows.append({"scrub_artifacts": scrub, "stylometry": use_style,
                         "f1": m["f1"], "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"],
                         "ece": m["ece"]})
    return pd.DataFrame(rows)


def cross_dataset(train_df: pd.DataFrame, test_df: pd.DataFrame, val_df: pd.DataFrame = None,
                  min_precision: float = None, make_model=BaselineModel, **model_kwargs) -> dict:
    """Train on one dataset and evaluate on an external dataset."""
    model = make_model(**model_kwargs).fit(train_df)
    if val_df is not None and len(val_df):
        model.threshold = choose_threshold(val_df["label"], model.predict_proba(val_df), min_precision)
    return summarize(test_df["label"], model.predict_proba(test_df), model.threshold)


def detect_source_leakage(df: pd.DataFrame, scrub: bool = True, top_k: int = 8,
                          seed: int = 42) -> tuple[dict, pd.DataFrame]:
    """Audit whether the outlet/source can still be identified from article text.

    High accuracy well above the majority baseline indicates surviving publisher fingerprints.
    Returns ``(summary_dict, leaked_tokens_df)``.
    """
    if "source" not in df or df["source"].nunique() < 2:
        raise ValueError("Need at least 2 distinct values in 'source' to audit source leakage.")

    prep = scrub_artifacts if scrub else (lambda s: s or "")
    text = (df["title"].fillna("").map(prep) + " . " + df["text"].fillna("").map(prep)).map(clean)
    y = df["source"].astype(str)
    counts = y.value_counts()
    valid = counts[counts >= 2].index
    mask = y.isin(valid)
    text, y = text[mask], y[mask]
    if y.nunique() < 2:
        raise ValueError("Need at least 2 sources with >= 2 samples each.")

    X_tr, X_te, y_tr, y_te = train_test_split(text, y, test_size=0.25, stratify=y, random_state=seed)
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50_000)
    clf = LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced")
    clf.fit(vec.fit_transform(X_tr), y_tr)
    pred = clf.predict(vec.transform(X_te))

    summary = {
        "scrub": bool(scrub),
        "n_sources": int(y.nunique()),
        "majority_baseline": float(y_te.value_counts(normalize=True).iloc[0]),
        "source_accuracy": float(accuracy_score(y_te, pred)),
        "source_macro_f1": float(f1_score(y_te, pred, average="macro", zero_division=0)),
    }

    names = vec.get_feature_names_out()
    rows = []
    coefs = clf.coef_
    classes = clf.classes_
    if len(classes) == 2 and coefs.shape[0] == 1:
        coefs = np.vstack([-coefs[0], coefs[0]])
    for i, src in enumerate(classes):
        top_idx = np.argsort(coefs[i])[::-1][:top_k]
        for rank, j in enumerate(top_idx, start=1):
            rows.append({
                "source": src,
                "rank": rank,
                "ngram": names[j],
                "coef": float(coefs[i, j]),
            })
    return summary, pd.DataFrame(rows)
