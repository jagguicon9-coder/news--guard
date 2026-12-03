"""Synthetic demo corpus so the whole pipeline runs offline.

THIS IS NOT REAL NEWS. It is generated from templates with a fixed seed so tests and the
quick-start work without downloads. Any metric computed on it only proves the code runs; it
says nothing about real-world fake-news detection. Use a real dataset (see README).

Four fictional outlets give the cross-source test something to hold out, and one of them
prefixes a dateline tag so the artifact-scrubbing ablation has something to remove.
"""
import random

import pandas as pd

TOPICS = [
    ("the central bank", "interest rates", "economy"),
    ("the health ministry", "vaccination coverage", "health"),
    ("the transport department", "rail fares", "transport"),
    ("the energy agency", "solar capacity", "energy"),
    ("the education board", "exam schedules", "education"),
    ("city council", "water supply", "local"),
]
CITIES = ["WASHINGTON", "LONDON", "NEW DELHI", "NAIROBI", "SYDNEY", "TORONTO"]
SPEAKERS = ["an official", "a spokesperson", "analysts", "researchers", "the minister"]

REAL_TEMPLATES = [
    "{who} said {org} would review {topic} after a {n} percent change reported in {year}.",
    'According to a statement, "{topic} will be assessed again next quarter," {who} told reporters.',
    "A study of {n} households found {topic} had shifted modestly, researchers said on {day}.",
    "{org} confirmed on {day} that {topic} figures were revised, officials announced.",
    "Analysts expect the review of {topic} to conclude by {month}, the agency said in a report.",
]
FAKE_TEMPLATES = [
    "THEY don't want you to know the TRUTH about {topic}!!! Share before it gets BANNED!",
    "SHOCKING bombshell: {org} caught in a massive cover-up over {topic}. Wake up!",
    "You won't believe what leaked about {topic}... the media is LYING to you!!!",
    "Insiders EXPOSED the secret plan behind {topic}. This is an outrage and we all know it!",
    "Doctors HATE this: the real story on {topic} was censored. Our readers deserve the truth!",
]
REAL_TITLES = [
    "{org} reviews {topic}",
    "{topic} figures revised, officials say",
    "Report: {topic} to be assessed next quarter",
]
FAKE_TITLES = [
    "SHOCKING truth about {topic} they are hiding!!!",
    "EXPOSED: the {topic} cover-up",
    "You won't BELIEVE what happened to {topic}",
]
OUTLETS = {  # name -> probability an article is fake
    "ledger_wire": 0.15,
    "civic_post": 0.30,
    "daily_buzz": 0.85,
    "truthfeed": 0.70,
}


def _fill(tpl, rng, org, topic):
    return tpl.format(
        who=rng.choice(SPEAKERS), org=org, topic=topic, n=rng.randint(2, 40),
        year=rng.randint(2019, 2026), day=rng.choice(["Monday", "Tuesday", "Friday"]),
        month=rng.choice(["March", "June", "October"]),
    )


def make_sample(n: int = 800, seed: int = 7) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        source = rng.choice(list(OUTLETS))
        fake = rng.random() < OUTLETS[source]
        org, topic, _ = rng.choice(TOPICS)
        # 15% of articles are written against type: calm fakes, sensational real pieces.
        sensational = fake if rng.random() > 0.15 else not fake
        titles, bodies = (FAKE_TITLES, FAKE_TEMPLATES) if sensational else (REAL_TITLES, REAL_TEMPLATES)
        title = _fill(rng.choice(titles), rng, org, topic)
        title = title[0].upper() + title[1:]  # not .capitalize(): that would erase ALL-CAPS words
        body = " ".join(_fill(rng.choice(bodies), rng, org, topic) for _ in range(rng.randint(3, 6)))
        if source == "ledger_wire" and not fake and rng.random() < 0.9:
            body = f"{rng.choice(CITIES)} (Ledger Wire) - {body}"  # outlet fingerprint
        rows.append({"title": title, "text": body, "label": int(fake), "source": source})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = make_sample()
    print(df.groupby("source")["label"].agg(["mean", "size"]))
    print(df.iloc[0].to_dict())
