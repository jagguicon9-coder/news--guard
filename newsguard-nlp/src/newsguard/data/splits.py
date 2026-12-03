"""Leak-safe train / validation / test splits (random stratified, group/source, or temporal)."""
import re

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def _key(row) -> str:
    # Near-duplicate key: the first 300 alphanumeric characters of title + text.
    return _NON_ALNUM.sub("", f"{row['title']}{row['text']}".lower())[:300]


def dedupe(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact and near-duplicate articles so copies cannot straddle train and test."""
    keys = df.apply(_key, axis=1)
    return df.loc[~keys.duplicated()].reset_index(drop=True)


def split(df: pd.DataFrame, seed: int = 42):
    """Dedupe, then stratified 70 / 15 / 15 split on the label."""
    df = dedupe(df)
    train, rest = train_test_split(df, test_size=0.30, stratify=df["label"], random_state=seed)
    val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def group_split(df: pd.DataFrame, group_col: str = "source", seed: int = 42):
    """Dedupe, then split so no outlet/group appears in more than one split."""
    df = dedupe(df)
    if group_col not in df or df[group_col].nunique() < 3:
        raise ValueError(f"Need at least 3 distinct groups in '{group_col}' for train/val/test group split.")
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=seed)
    tr_idx, rest_idx = next(gss1.split(df, df["label"], groups=df[group_col]))
    train, rest = df.iloc[tr_idx].reset_index(drop=True), df.iloc[rest_idx].reset_index(drop=True)
    if rest[group_col].nunique() >= 2:
        gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=seed)
        v_idx, te_idx = next(gss2.split(rest, rest["label"], groups=rest[group_col]))
        val, test = rest.iloc[v_idx].reset_index(drop=True), rest.iloc[te_idx].reset_index(drop=True)
    else:
        val, test = train_test_split(rest, test_size=0.50, stratify=rest["label"], random_state=seed)
        val, test = val.reset_index(drop=True), test.reset_index(drop=True)
    return train, val, test


def temporal_split(df: pd.DataFrame, date_col: str = "date"):
    """Dedupe, sort chronologically by ``date_col``, and split 70 / 15 / 15."""
    df = dedupe(df)
    if date_col not in df:
        raise ValueError(f"Date column '{date_col}' not found in dataframe.")
    ordered = df.assign(_dt=pd.to_datetime(df[date_col], errors="coerce")).sort_values("_dt").drop(columns="_dt")
    ordered = ordered.reset_index(drop=True)
    n = len(ordered)
    i1, i2 = int(0.70 * n), int(0.85 * n)
    return ordered.iloc[:i1].reset_index(drop=True), ordered.iloc[i1:i2].reset_index(drop=True), ordered.iloc[i2:].reset_index(drop=True)
