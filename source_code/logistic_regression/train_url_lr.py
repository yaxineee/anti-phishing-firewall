"""Train the URL risk model: logistic regression on lexical URL features.

Data: Kaggle "Malicious and Benign Webpages" (train / test CSVs, ~1.5M rows).
Only the `url` column is used, because at e-mail time we only have the link
text, not the page content, WHOIS or JavaScript stats.

Run from the project root:
    .venv/bin/python -m logistic_regression.train_url_lr
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .features import url_feature_matrix
from .paths import MODELS_DIR, REPORTS_DIR, WEB_TEST, WEB_TRAIN
from .transformers import as_list


def load_urls(path, n_good, seed):
    """Stream the (huge) CSV, keep every malicious URL and a random sample of benign ones."""
    bad, good = [], []
    for chunk in pd.read_csv(path, usecols=["url", "label"], chunksize=200_000):
        bad.append(chunk[chunk.label == "bad"])
        good.append(chunk[chunk.label == "good"])
    bad = pd.concat(bad)
    good = pd.concat(good)
    good = good.sample(min(n_good, len(good)), random_state=seed)
    df = pd.concat([bad, good]).drop_duplicates("url").sample(frac=1, random_state=seed)
    df["y"] = (df.label == "bad").astype(int)
    return df[["url", "y"]].reset_index(drop=True)


def build_pipeline():
    features = FeatureUnion([
        # Character n-grams capture things like "-secure-", "paypa1", "login." etc.
        ("chars", Pipeline([
            ("flatten", FunctionTransformer(as_list)),
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                      min_df=5, max_features=100_000,
                                      sublinear_tf=True, lowercase=True)),
        ])),
        ("lexical", Pipeline([
            ("extract", FunctionTransformer(url_feature_matrix)),
            ("scale", StandardScaler()),
        ])),
    ])
    clf = LogisticRegression(C=4.0, class_weight="balanced", max_iter=2000, solver="liblinear")
    return Pipeline([("features", features), ("clf", clf)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-good", type=int, default=250_000,
                    help="benign URLs sampled from each CSV (all malicious ones are kept)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("Loading webpage URLs ...")
    train = load_urls(WEB_TRAIN, args.n_good, args.seed)
    test = load_urls(WEB_TEST, args.n_good // 3, args.seed)
    test = test[~test.url.isin(set(train.url))]
    print(f"train={len(train)} (bad={train.y.sum()})  test={len(test)} (bad={test.y.sum()})")

    model = build_pipeline()
    model.fit(train.url.values, train.y.values)

    proba = model.predict_proba(test.url.values)[:, 1]
    pred = (proba >= 0.5).astype(int)
    auc = roc_auc_score(test.y, proba)
    report = classification_report(test.y, pred, target_names=["benign", "malicious"], digits=4)
    print(report)
    print(f"ROC-AUC: {auc:.4f}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "url_lr.joblib")
    (REPORTS_DIR / "url_lr_metrics.json").write_text(json.dumps({
        "n_train": int(len(train)), "n_test": int(len(test)),
        "roc_auc": float(auc),
        "report": classification_report(test.y, pred, output_dict=True),
    }, indent=2))
    print(f"Saved {MODELS_DIR / 'url_lr.joblib'}")


if __name__ == "__main__":
    np.random.seed(0)
    main()
