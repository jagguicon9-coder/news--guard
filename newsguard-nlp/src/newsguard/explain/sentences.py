"""Model-agnostic sentence-level attribution by occlusion.

For each sentence we remove it and measure how much P(fake) changes. A positive value means
the sentence pushes the article toward "fake"; negative means toward "real". Works with any
model exposing ``predict_proba(df)``, including the transformer, with no extra dependencies.
"""
import re

import pandas as pd

_SPLIT = re.compile(r"(?<=[.!?])\s+")
MAX_SENTENCES = 40


def split_sentences(text: str):
    return [s for s in _SPLIT.split((text or "").strip()) if s]


def sentence_attribution(predict_fn, title: str, text: str) -> pd.DataFrame:
    """Return DataFrame[sentence, delta] in reading order, plus the full-text score in attrs."""
    sents = split_sentences(text)[:MAX_SENTENCES]
    if not sents:
        return pd.DataFrame(columns=["sentence", "delta"])
    variants = [{"title": title, "text": " ".join(sents)}]
    for i in range(len(sents)):
        variants.append({"title": title, "text": " ".join(sents[:i] + sents[i + 1:])})
    probs = predict_fn(pd.DataFrame(variants))
    out = pd.DataFrame({"sentence": sents, "delta": probs[0] - probs[1:]})
    out.attrs["p_full"] = float(probs[0])
    return out
