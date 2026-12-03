"""Text cleaning for news articles.

Two separate steps, on purpose:

* ``scrub_artifacts`` removes *publisher fingerprints* (datelines such as
  "WASHINGTON (Agency) -", photo credits, "featured image" captions). Many fake-news
  corpora are built by scraping real news from one outlet and fake news from others, so
  a model can reach high accuracy just by spotting these tags. Scrubbing them forces the
  model to learn from the writing itself.
* ``clean`` normalizes what is left (unicode, URLs, handles, numbers, case).
"""
import re
import unicodedata

_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff]")
_URL = re.compile(r"(https?://\S+|www\.\S+)", re.I)
_HANDLE = re.compile(r"(?<!\w)@\w{2,}")
_NUM = re.compile(r"\b\d[\d,.]*\b")
_WS = re.compile(r"\s+")

# "WASHINGTON (Agency) - ", "LONDON (Reuters) -", "NEW DELHI (PTI): " at the start of the text.
_DATELINE = re.compile(r"^\s*[A-Z][A-Za-z.\-/ ]{1,30}\s\([^)\n]{2,30}\)\s*[-–—:]+\s*")
# Leading bylines such as "By Jane Doe | Ledger Wire - " or "By Staff Reporter:"
_BYLINE = re.compile(
    r"^\s*by\s+[A-Z][A-Za-z.\-']+(?:\s+[A-Z][A-Za-z.\-']+){0,3}\s*(?:\|[^-\n:]{2,40})?\s*[-–—:]\s*",
    re.I,
)
# Photo credits, captions, wire tags and share boilerplate that identify an outlet.
_BOILERPLATE = re.compile(
    r"(featured image|image via|photo by|getty images|screenshot via|"
    r"read more:|share this|click here to|follow us on|subscribe to our|"
    r"all rights reserved\.?|©\s*\d{4}[^.\n]*|"
    r"\((?:reuters|ap|afp|upi|pti|bloomberg|cnn|bbc|tass)\))",
    re.I,
)


def scrub_artifacts(text: str, extra_patterns=None) -> str:
    """Remove outlet fingerprints while keeping case and punctuation intact."""
    text = unicodedata.normalize("NFKC", text or "")
    text = _INVISIBLE.sub("", text)
    text = _DATELINE.sub("", text)
    text = _BYLINE.sub("", text)
    text = _BOILERPLATE.sub(" ", text)
    if extra_patterns:
        for pat in extra_patterns:
            rx = re.compile(pat, re.I) if isinstance(pat, str) else pat
            text = rx.sub(" ", text)
    return _WS.sub(" ", text).strip()


def clean(text: str) -> str:
    """Lowercase and mask volatile tokens. Keeps ``!`` and ``?`` (tone carriers)."""
    text = unicodedata.normalize("NFKC", text or "")
    text = _INVISIBLE.sub("", text)
    text = _URL.sub(" urltoken ", text)
    text = _HANDLE.sub(" handletoken ", text)
    text = text.lower()
    text = _NUM.sub(" numtoken ", text)
    text = re.sub(r"[^\w\s!?']", " ", text)
    return _WS.sub(" ", text).strip()


if __name__ == "__main__":
    demo = "WASHINGTON (Ledger Wire) - Officials said 12,000 jobs were added. Photo by Getty Images"
    print(scrub_artifacts(demo))
    print(clean(scrub_artifacts(demo)))
