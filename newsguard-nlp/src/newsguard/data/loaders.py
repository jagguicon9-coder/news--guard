"""Load news datasets into one schema: title, text, label (1 = fake, 0 = real), source."""
from pathlib import Path

import pandas as pd

from .sample import make_sample

COLUMNS = ["title", "text", "label", "source"]


def _finish(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ("title", "text"):
        df[col] = df[col].fillna("").astype(str)
    if "source" not in df:
        df["source"] = "unknown"
    df["source"] = df["source"].fillna("unknown").astype(str)
    df["label"] = df["label"].astype(int)
    df = df[(df["title"].str.strip() + df["text"].str.strip()).str.len() > 0]
    cols = list(COLUMNS) + (["date"] if "date" in df.columns else [])
    return df[cols].reset_index(drop=True)


def _require(raw: pd.DataFrame, *cols):
    """Fail with a readable message when a requested column is missing."""
    missing = [c for c in cols if c and c not in raw.columns]
    if missing:
        raise SystemExit(
            f"Column(s) {missing} not found in the file. Available columns: {list(raw.columns)}.\n"
            "Fix the --title-col / --text-col / --label-col / --source-col / --date-col flags, or drop "
            "--source-col if your data has no outlet column."
        )


def from_csv(path, title_col="title", text_col="text", label_col="label",
             source_col=None, fake_values=("1", "fake", "false"), date_col=None) -> pd.DataFrame:
    """One CSV with a label column. Labels matching ``fake_values`` (case-insensitive) = fake."""
    raw = pd.read_csv(path)
    _require(raw, text_col, label_col, source_col, date_col)
    out = pd.DataFrame({
        "title": raw[title_col] if title_col in raw else "",
        "text": raw[text_col],
        "label": raw[label_col].astype(str).str.lower().isin({v.lower() for v in fake_values}).astype(int),
        "source": raw[source_col] if source_col else "unknown",
    })
    if date_col:
        out["date"] = raw[date_col]
    return _finish(out)


def from_fake_real_csvs(fake_path, real_path, title_col="title", text_col="text") -> pd.DataFrame:
    """Two files, one per class (the layout of the common 'Fake.csv' / 'True.csv' datasets)."""
    parts = []
    for path, label in ((fake_path, 1), (real_path, 0)):
        raw = pd.read_csv(path)
        _require(raw, text_col)
        parts.append(pd.DataFrame({
            "title": raw[title_col] if title_col in raw else "",
            "text": raw[text_col],
            "label": label,
            "source": "unknown",
        }))
    return _finish(pd.concat(parts, ignore_index=True))


def from_hf(name, text_col="text", title_col="title", label_col="label", fake_label=1,
            source_col=None) -> pd.DataFrame:
    """Hugging Face dataset (all splits concatenated). Check which label value means 'fake'."""
    from datasets import load_dataset  # lazy: optional dependency

    ds = load_dataset(name)
    raw = pd.concat([ds[s].to_pandas() for s in ds], ignore_index=True)
    _require(raw, text_col, label_col, source_col)
    out = pd.DataFrame({
        "title": raw[title_col] if title_col in raw else "",
        "text": raw[text_col],
        "label": (raw[label_col] == fake_label).astype(int),
        "source": raw[source_col] if source_col else "unknown",
    })
    return _finish(out)


def load(spec: str = "sample", **kwargs) -> pd.DataFrame:
    """``spec`` is 'sample' or a path to a CSV."""
    if spec == "sample":
        return _finish(make_sample())
    if not Path(spec).exists():
        raise FileNotFoundError(f"{spec} not found. Use 'sample', a CSV path, or see the README.")
    return from_csv(spec, **kwargs)
