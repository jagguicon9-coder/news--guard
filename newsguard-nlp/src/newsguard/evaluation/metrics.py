"""Metrics, calibration error, threshold selection, and selective abstention."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)


def expected_calibration_error(y, p, bins: int = 10) -> float:
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(ece)


def reliability_bins(y, p, bins: int = 10) -> pd.DataFrame:
    """Per-bin confidence vs empirical fake rate for reliability diagrams."""
    y, p = np.asarray(y), np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    rows = []
    for b in range(bins):
        mask = idx == b
        if mask.any():
            rows.append({
                "bin": b,
                "count": int(mask.sum()),
                "mean_confidence": float(p[mask].mean()),
                "empirical_rate": float(y[mask].mean()),
            })
    return pd.DataFrame(rows)


def summarize(y, p, threshold: float = 0.5) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    pred = (p >= threshold).astype(int)
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "accuracy": accuracy_score(y, pred),
        "roc_auc": roc_auc_score(y, p) if both else float("nan"),
        "pr_auc": average_precision_score(y, p) if both else float("nan"),
        "ece": expected_calibration_error(y, p),
    }


def choose_threshold(y, p, min_precision: float = None) -> float:
    """Pick a decision threshold on validation data.

    With ``min_precision`` set, return the threshold with the best recall among those that
    reach that precision (i.e. cap false 'fake' accusations); otherwise maximize F1.
    """
    precision, recall, thr = precision_recall_curve(y, p)
    precision, recall = precision[:-1], recall[:-1]  # align with thr
    if len(thr) == 0:
        return 0.5
    if min_precision is not None:
        ok = precision >= min_precision
        if ok.any():
            return float(thr[ok][np.argmax(recall[ok])])
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thr[np.argmax(f1)])


def risk_coverage_curve(y, p, threshold: float = 0.5,
                        margins=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25)) -> pd.DataFrame:
    """Evaluate accuracy and F1 as uncertain predictions near ``threshold`` abstain."""
    y, p = np.asarray(y), np.asarray(p)
    rows = []
    for margin in margins:
        keep = np.abs(p - threshold) >= margin
        cov = float(keep.mean()) if len(y) else 0.0
        if keep.any():
            yk, pk = y[keep], p[keep]
            pred = (pk >= threshold).astype(int)
            acc = float(accuracy_score(yk, pred))
            f1 = float(f1_score(yk, pred, zero_division=0))
            prec = float(precision_score(yk, pred, zero_division=0))
            rec = float(recall_score(yk, pred, zero_division=0))
        else:
            acc = f1 = prec = rec = float("nan")
        rows.append({
            "margin": float(margin),
            "coverage": cov,
            "n_answered": int(keep.sum()),
            "accuracy": acc,
            "f1": f1,
            "precision": prec,
            "recall": rec,
        })
    return pd.DataFrame(rows)
