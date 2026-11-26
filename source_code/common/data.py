"""Loads the Phishing Email Dataset once and gives every model the same split.

All three models (Naive Bayes, Transformer, Logistic Regression) must be trained
on the same `train` rows; the fusion model is then fitted on their predictions
for `val` (emails none of them has seen) and everything is scored on `test`.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from .paths import CACHE_DIR, EMAIL_CORPORA, EMAIL_DIR

HEADER_COLUMNS = ["sender", "receiver", "date"]
SEED = 42


def _load_raw(max_body_chars):
    frames = []
    for name in EMAIL_CORPORA:
        df = pd.read_csv(EMAIL_DIR / f"{name}.csv")
        for col in HEADER_COLUMNS:
            if col not in df.columns:
                df[col] = None
        df["corpus"] = name
        frames.append(df[["sender", "receiver", "date", "subject", "body", "label", "corpus"]])
    df = pd.concat(frames, ignore_index=True)
    df["subject"] = df["subject"].fillna("").astype(str)
    df["body"] = df["body"].fillna("").astype(str).str.slice(0, max_body_chars)
    df = df.drop_duplicates(["subject", "body"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    df["has_headers"] = df["sender"].notna()
    return df


def _assign_split(df):
    # 70 / 15 / 15, stratified on corpus+label so every source is in every split.
    strat = df["corpus"] + "_" + df["label"].astype(str)
    train, rest = train_test_split(df.index, test_size=0.30, stratify=strat, random_state=SEED)
    val, test = train_test_split(rest, test_size=0.50, stratify=strat.loc[rest], random_state=SEED)
    df["split"] = "train"
    df.loc[val, "split"] = "val"
    df.loc[test, "split"] = "test"
    return df


def load_emails(max_body_chars=20_000):
    """DataFrame with columns sender, receiver, date, subject, body, label, corpus,
    has_headers, split ('train' / 'val' / 'test') and a stable integer `email_id`."""
    cache = CACHE_DIR / f"emails_{max_body_chars}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    df = _assign_split(_load_raw(max_body_chars))
    df.index.name = "email_id"
    df = df.reset_index()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    return df
