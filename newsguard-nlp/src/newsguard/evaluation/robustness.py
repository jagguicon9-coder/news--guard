"""Stress tests: does the model survive changes in *presentation* that don't change the facts?

Each perturbation takes (title, text, rng) and returns a new (title, text). Applied to the
test set, the F1 drop (and the mean shift in P(fake)) shows what the model relies on.
"""
import random

import pandas as pd

from ..text.cleaning import scrub_artifacts
from .metrics import summarize


def _shout(title, text, rng):
    return title.upper(), text


def _exclaim(title, text, rng):
    return title.rstrip(".!?") + "!!!", text


def _clickbait(title, text, rng):
    return "SHOCKING: " + title, text


def _typos(title, text, rng, rate=0.06):
    def swap(word):
        if len(word) > 3 and rng.random() < rate:
            i = rng.randrange(len(word) - 1)
            return word[:i] + word[i + 1] + word[i] + word[i + 2:]
        return word
    return title, " ".join(swap(w) for w in text.split(" "))


def _zero_width(title, text, rng):
    def poke(word):
        return word[: len(word) // 2] + "​" + word[len(word) // 2:] if len(word) > 3 and rng.random() < 0.2 else word
    return " ".join(poke(w) for w in title.split(" ")), text


def _strip_tags(title, text, rng):
    return scrub_artifacts(title), scrub_artifacts(text)


def _truncate(title, text, rng):
    sents = text.split(". ")
    return title, ". ".join(sents[:2])


PERTURBATIONS = {
    "shout_title": _shout,
    "exclaim_title": _exclaim,
    "clickbait_prefix": _clickbait,
    "typos": _typos,
    "zero_width_title": _zero_width,
    "strip_outlet_tags": _strip_tags,
    "truncate_2_sentences": _truncate,
}


def perturb(df: pd.DataFrame, name: str, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    fn = PERTURBATIONS[name]
    out = df.copy()
    pairs = [fn(str(t), str(x), rng) for t, x in zip(df["title"], df["text"])]
    out["title"], out["text"] = [p[0] for p in pairs], [p[1] for p in pairs]
    return out


def evaluate_perturbations(predict_fn, df: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """``predict_fn(df) -> P(fake)``. Returns one row per perturbation, plus the clean row."""
    base_p = predict_fn(df)
    base = summarize(df["label"], base_p, threshold)
    rows = [{"perturbation": "clean", "f1": base["f1"], "delta_f1": 0.0, "mean_p_shift": 0.0}]
    for name in PERTURBATIONS:
        p = predict_fn(perturb(df, name))
        m = summarize(df["label"], p, threshold)
        rows.append({"perturbation": name, "f1": m["f1"], "delta_f1": m["f1"] - base["f1"],
                     "mean_p_shift": float((p - base_p).mean())})
    return pd.DataFrame(rows)
