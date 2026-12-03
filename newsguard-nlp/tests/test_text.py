from newsguard.text.cleaning import clean, scrub_artifacts
from newsguard.text.stylometry import FEATURE_NAMES, extract


def test_scrub_removes_dateline_and_credits():
    out = scrub_artifacts("WASHINGTON (Ledger Wire) - Officials said it. Photo by Getty Images")
    assert "Ledger Wire" not in out and "Getty" not in out
    assert out.startswith("Officials said it.")


def test_scrub_removes_byline_and_copyright():
    out = scrub_artifacts("By Jane Doe | Daily Wire - Markets rose today. © 2026 Daily Wire. All rights reserved.")
    assert "Jane Doe" not in out and "All rights reserved" not in out
    assert out.startswith("Markets rose today.")


def test_scrub_removes_zero_width_and_keeps_case():
    assert scrub_artifacts("Sh​ocking NEWS") == "Shocking NEWS"


def test_scrub_leaves_clean_text_alone():
    assert scrub_artifacts("The ministry published figures.") == "The ministry published figures."


def test_clean_masks_tokens_and_keeps_exclaim():
    out = clean("Visit https://x.com @bob now: 1,200 people!!!")
    assert "urltoken" in out and "handletoken" in out and "numtoken" in out
    assert "!!!" in out and out == out.lower()


def test_stylometry_separates_styles():
    shout = extract("SHOCKING TRUTH EXPOSED!!!", "THEY are LYING to you!!! Wake up, we know the truth!")
    calm = extract("Ministry reviews fares", 'Officials said the agency confirmed a 4 percent change.')
    assert shout["title_caps_ratio"] > calm["title_caps_ratio"]
    assert shout["exclaim_per_100w"] > calm["exclaim_per_100w"]
    assert shout["sensational_per_100w"] > calm["sensational_per_100w"]
    assert calm["attribution_per_100w"] > shout["attribution_per_100w"]


def test_stylometry_new_features_and_unicode():
    clickbait = extract("Unbelievable moon discovery", "Sources say the central bank allegedly hid tax records.")
    aligned = extract("Central bank tax review", "The central bank reviewed tax records in Geneva on Tuesday.")
    assert aligned["title_body_overlap"] > clickbait["title_body_overlap"]
    assert clickbait["hedge_per_100w"] > 0 and clickbait["vague_attr_per_100w"] > 0
    assert aligned["proper_noun_proxy_per_100w"] > 0
    hindi = extract("ताजा खबर", "सरकार ने आज नई रिपोर्ट जारी की।")
    assert hindi["title_len_words"] >= 2 and hindi["avg_word_len"] > 0


def test_stylometry_handles_empty():
    feats = extract("", "")
    assert set(feats) == set(FEATURE_NAMES)
    assert all(v == v for v in feats.values())  # no NaN
