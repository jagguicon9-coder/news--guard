"""Stylometric features: *how* an article is written, independent of its topic.

These capture sensationalism and sourcing habits (all-caps shouting, exclamation marks,
loaded vocabulary, attribution to named sources, quotation density). They are used both as
model inputs and as human-readable signals in the demo app.
"""
import math
import re

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

SENSATIONAL = frozenset("""
shocking bombshell breaking exposed destroyed slams slammed outrage outrageous unbelievable
secret secrets hoax scandal explosive stunning busted meltdown evil corrupt lies liar truth
miracle banned censored cover-up coverup wake leaked horrifying disgusting insane epic
""".split())

ATTRIBUTION = frozenset("""
said says according reported spokesman spokeswoman spokesperson statement officials official
analysts researchers study percent ministry department agency announced confirmed told
""".split())

FIRST_SECOND_PERSON = frozenset("i we my our us you your yours".split())

HEDGES = frozenset("""
allegedly reportedly supposedly purportedly apparently rumored unconfirmed
claim claims claimed might could perhaps maybe
""".split())

_VAGUE_ATTR = re.compile(
    r"\b(?:sources\s+(?:say|said|claim|reveal)|experts\s+(?:say|warn)|"
    r"insiders\s+(?:say|revealed|exposed)|people\s+are\s+saying|"
    r"they\s+don'?t\s+want\s+you)\b",
    re.I,
)

# Unicode letter words (including Indic/Latin combining marks) while skipping pure digits.
_WORD = re.compile(
    r"[^\W\d_](?:[^\W\d_\u0300-\u036f\u0900-\u097f'\-])*|"
    r"[\u0900-\u097f]+",
    re.UNICODE,
)
_SENT = re.compile(r"[.!?।]+")
_VOWEL_GROUP = re.compile(r"[aeiouy]+", re.I)

BASE_FEATURE_NAMES = [
    "title_caps_ratio",
    "title_exclaim",
    "title_question",
    "title_len_words",
    "text_caps_ratio",
    "exclaim_per_100w",
    "question_per_100w",
    "quotes_per_100w",
    "digits_ratio",
    "avg_word_len",
    "avg_sentence_len",
    "sensational_per_100w",
    "attribution_per_100w",
    "person_pron_per_100w",
    "log_text_len",
]

EXTRA_FEATURE_NAMES = [
    "title_body_overlap",
    "hedge_per_100w",
    "vague_attr_per_100w",
    "proper_noun_proxy_per_100w",
    "type_token_ratio",
    "flesch_reading_ease",
]

FEATURE_NAMES = BASE_FEATURE_NAMES + EXTRA_FEATURE_NAMES


def _caps_ratio(words):
    long_words = [w for w in words if len(w) > 2 and w.isalpha()]
    if not long_words:
        return 0.0
    return sum(w.isupper() for w in long_words) / len(long_words)


def _syllables(word: str) -> int:
    groups = _VOWEL_GROUP.findall(word)
    return max(len(groups), 1)


def _proper_noun_proxy(text: str) -> int:
    """Count capitalized words that are not all-caps and not immediately sentence-initial."""
    count = 0
    for s in _SENT.split(text):
        words = _WORD.findall(s)
        for w in words[1:]:
            if len(w) > 1 and w[0].isupper() and not w.isupper():
                count += 1
    return count


def extract(title: str, text: str) -> dict:
    """Return the stylometric feature dict for one article."""
    title, text = title or "", text or ""
    tw, xw = _WORD.findall(title), _WORD.findall(text)
    n = max(len(xw), 1)
    per100 = 100.0 / n
    lower_t = {w.lower() for w in tw if len(w) > 2}
    lower = [w.lower() for w in xw]
    lower_set = set(lower)
    n_sent = max(len([s for s in _SENT.split(text) if s.strip()]), 1)
    n_chars = max(len(text), 1)
    avg_sent_len = len(xw) / n_sent
    if xw:
        avg_syl = sum(_syllables(w) for w in xw) / len(xw)
        flesch = 206.835 - 1.015 * avg_sent_len - 84.6 * avg_syl
        ttr = len(lower_set) / len(xw)
    else:
        flesch = 0.0
        ttr = 0.0
    overlap = (len(lower_t & lower_set) / len(lower_t)) if lower_t else 0.0

    return {
        "title_caps_ratio": _caps_ratio(tw),
        "title_exclaim": float(title.count("!")),
        "title_question": float(title.count("?")),
        "title_len_words": float(len(tw)),
        "text_caps_ratio": _caps_ratio(xw),
        "exclaim_per_100w": text.count("!") * per100,
        "question_per_100w": text.count("?") * per100,
        "quotes_per_100w": (text.count('"') + text.count("“")) * per100,
        "digits_ratio": sum(c.isdigit() for c in text) / n_chars,
        "avg_word_len": float(np.mean([len(w) for w in xw])) if xw else 0.0,
        "avg_sentence_len": avg_sent_len,
        "sensational_per_100w": sum(w in SENSATIONAL for w in lower) * per100,
        "attribution_per_100w": sum(w in ATTRIBUTION for w in lower) * per100,
        "person_pron_per_100w": sum(w in FIRST_SECOND_PERSON for w in lower) * per100,
        "log_text_len": math.log1p(len(text)),
        "title_body_overlap": float(overlap),
        "hedge_per_100w": sum(w in HEDGES for w in lower) * per100,
        "vague_attr_per_100w": len(_VAGUE_ATTR.findall(text)) * per100,
        "proper_noun_proxy_per_100w": _proper_noun_proxy(text) * per100,
        "type_token_ratio": float(ttr),
        "flesch_reading_ease": float(flesch),
    }


class StylometryFeatures(BaseEstimator, TransformerMixin):
    """sklearn transformer: DataFrame with (title, text) columns -> dense feature matrix."""

    def __init__(self, feature_names=None):
        self.feature_names = feature_names

    def fit(self, X, y=None):
        return self

    def _active_names(self):
        # Preserve backward compatibility with older pickled models that lacked `feature_names`.
        if not hasattr(self, "feature_names"):
            return BASE_FEATURE_NAMES
        return self.feature_names or FEATURE_NAMES

    def transform(self, X):
        names = self._active_names()
        rows = [extract(t, x) for t, x in zip(X.iloc[:, 0], X.iloc[:, 1])]
        return np.array([[r[k] for k in names] for r in rows], dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.array(self._active_names())
