"""Classical baseline: word + char TF-IDF and stylometry -> Logistic Regression.

Supports outlet-artifact ``scrub``, ``use_style``, presentation-invariant ``augment`` training,
post-hoc probability ``calibrate`` ('none' | 'isotonic' | 'sigmoid'), and an ``abstain_margin``.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..text.cleaning import clean, scrub_artifacts
from ..text.stylometry import StylometryFeatures


def prepare(df: pd.DataFrame, scrub: bool = True) -> pd.DataFrame:
    """Add the working columns: title_s, text_s (case kept) and content (cleaned, joined)."""
    out = df.copy()
    prep = scrub_artifacts if scrub else (lambda s: s or "")
    out["title_s"] = out["title"].fillna("").map(prep)
    out["text_s"] = out["text"].fillna("").map(prep)
    out["content"] = (out["title_s"] + " . " + out["text_s"]).map(clean)
    return out


def _augment_presentation(df: pd.DataFrame, ratio: float = 0.3, seed: int = 42) -> pd.DataFrame:
    """Append label-preserving presentation perturbations so the model resists headline/casing tricks."""
    from ..evaluation.robustness import perturb

    if ratio <= 0 or len(df) == 0:
        return df
    rng = np.random.default_rng(seed)
    n_aug = max(1, int(len(df) * ratio))
    aug_names = ("shout_title", "exclaim_title", "clickbait_prefix")
    parts = [df]
    per_kind = max(1, n_aug // len(aug_names))
    for i, name in enumerate(aug_names):
        idx = rng.choice(len(df), size=min(per_kind, len(df)), replace=False)
        parts.append(perturb(df.iloc[idx], name, seed=seed + i))
    return pd.concat(parts, ignore_index=True)


class _PlattCalibrator:
    """Lightweight sigmoid (Platt) probability calibrator."""

    def __init__(self):
        self._lr = LogisticRegression(C=1e6, max_iter=1000)

    def fit(self, probs: np.ndarray, y: np.ndarray):
        eps = 1e-6
        p = np.clip(probs, eps, 1 - eps)
        logits = np.log(p / (1 - p)).reshape(-1, 1)
        self._lr.fit(logits, y)
        return self

    def predict(self, probs: np.ndarray) -> np.ndarray:
        eps = 1e-6
        p = np.clip(probs, eps, 1 - eps)
        logits = np.log(p / (1 - p)).reshape(-1, 1)
        return self._lr.predict_proba(logits)[:, 1]


class BaselineModel:
    kind = "baseline"

    def __init__(
        self,
        scrub: bool = True,
        use_style: bool = True,
        C: float = 4.0,
        augment: bool = False,
        augment_ratio: float = 0.3,
        calibrate: str = "none",
        abstain_margin: float = 0.0,
        seed: int = 42,
    ):
        self.scrub, self.use_style, self.C = scrub, use_style, C
        self.augment, self.augment_ratio = augment, augment_ratio
        self.calibrate = calibrate
        self.abstain_margin = abstain_margin
        self.seed = seed
        self.threshold = 0.5
        self.calibrator = None
        self.pipeline = self._build()

    def _build(self) -> Pipeline:
        blocks = [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                     max_features=200_000), "content"),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                     sublinear_tf=True, max_features=200_000), "content"),
        ]
        if self.use_style:
            style = Pipeline([("f", StylometryFeatures()), ("scale", StandardScaler())])
            blocks.append(("style", style, ["title_s", "text_s"]))
        return Pipeline([
            ("features", ColumnTransformer(blocks)),
            ("clf", LogisticRegression(C=self.C, max_iter=3000, class_weight="balanced")),
        ])

    def fit(self, df: pd.DataFrame) -> "BaselineModel":
        train_df = _augment_presentation(df, self.augment_ratio, self.seed) if self.augment else df
        X = prepare(train_df, self.scrub)
        y = train_df["label"].values
        self.calibrator = None
        if self.calibrate in ("isotonic", "sigmoid"):
            cv = StratifiedKFold(n_splits=min(5, int(np.bincount(y).min())), shuffle=True,
                                 random_state=self.seed)
            if cv.n_splits >= 2:
                oof = cross_val_predict(self._build(), X, y, cv=cv, method="predict_proba")[:, 1]
                self._fit_calibrator(oof, y, self.calibrate)
        self.pipeline.fit(X, y)
        return self

    def _fit_calibrator(self, probs: np.ndarray, y: np.ndarray, method: str):
        if method == "isotonic":
            self.calibrator = IsotonicRegression(out_of_bounds="clip").fit(probs, y)
        elif method == "sigmoid":
            self.calibrator = _PlattCalibrator().fit(probs, y)
        else:
            self.calibrator = None

    def calibrate_on(self, val_df: pd.DataFrame, method: str = "isotonic") -> "BaselineModel":
        """Fit a post-hoc probability calibrator on a held-out validation DataFrame."""
        raw = self.pipeline.predict_proba(prepare(val_df, self.scrub))[:, 1]
        self._fit_calibrator(raw, val_df["label"].values, method)
        self.calibrate = method
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Probability that each article is fake."""
        raw = self.pipeline.predict_proba(prepare(df, self.scrub))[:, 1]
        cal = getattr(self, "calibrator", None)
        if cal is not None:
            return np.clip(cal.predict(raw), 0.0, 1.0)
        return raw

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.threshold).astype(int)

    # ---- persistence -------------------------------------------------------------------
    def save(self, directory) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "baseline.joblib"
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(directory) -> "BaselineModel":
        return joblib.load(Path(directory) / "baseline.joblib")
