"""Train the email phishing model used for automatic quarantine.

Logistic regression over three feature groups:
  1. TF-IDF of subject + body (word uni/bi-grams)
  2. hand-crafted structural / social-engineering features (features.email_features)
  3. link risk from the URL logistic regression (train_url_lr.py must be run first)

The decision thresholds for QUARANTINE / REVIEW / DELIVER are tuned on a
validation split and saved next to the model.

Run from the project root:
    .venv/bin/python -m logistic_regression.train_email_lr
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report,
                             confusion_matrix, roc_auc_score)
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from common.data import load_emails
from common.policy import decide, tune_thresholds

from .features import EMAIL_FEATURE_NAMES
from .paths import MODELS_DIR, REPORTS_DIR
from .transformers import UrlRiskTransformer, combined_text, structural_features

URL_RISK_NAMES = ["url_risk_max", "url_risk_mean", "n_risky_urls"]


def build_pipeline(url_model):
    features = FeatureUnion([
        ("text", Pipeline([
            ("join", FunctionTransformer(combined_text)),
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9,
                                      max_features=150_000, sublinear_tf=True,
                                      strip_accents="unicode")),
        ])),
        ("structure", Pipeline([
            ("extract", FunctionTransformer(structural_features)),
            ("scale", StandardScaler()),
        ])),
        ("url_risk", Pipeline([
            ("score", UrlRiskTransformer(url_model)),
            ("scale", StandardScaler()),
        ])),
    ])
    clf = LogisticRegression(C=8.0, class_weight="balanced", max_iter=3000, solver="liblinear")
    return Pipeline([("features", features), ("clf", clf)])


def top_coefficients(model, k=25):
    union = model.named_steps["features"]
    vocab = union.transformer_list[0][1].named_steps["tfidf"].get_feature_names_out()
    names = list(vocab) + EMAIL_FEATURE_NAMES + URL_RISK_NAMES
    coef = model.named_steps["clf"].coef_[0]
    order = np.argsort(coef)
    hand = {n: float(c) for n, c in zip(names[len(vocab):], coef[len(vocab):])}
    return {
        "phishing_terms": [(names[i], float(coef[i])) for i in order[::-1][:k]],
        "legit_terms": [(names[i], float(coef[i])) for i in order[:k]],
        "handcrafted": dict(sorted(hand.items(), key=lambda kv: -abs(kv[1]))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-body-chars", type=int, default=20_000)
    ap.add_argument("--quarantine-precision", type=float, default=0.998)
    ap.add_argument("--review-recall", type=float, default=0.997)
    args = ap.parse_args()

    url_model = joblib.load(MODELS_DIR / "url_lr.joblib")
    df = load_emails(args.max_body_chars)
    print(f"{len(df)} unique emails, phishing={df.label.sum()} legit={(df.label == 0).sum()}")

    # Shared 70 / 15 / 15 split (common/data.py), identical for the three models.
    train, val, test = (df[df.split == s] for s in ("train", "val", "test"))

    model = build_pipeline(url_model)
    print("Fitting email logistic regression ...")
    model.fit(train, train.label)

    val_p = model.predict_proba(val)[:, 1]
    t_q, t_r = tune_thresholds(val.label.values, val_p,
                               args.quarantine_precision, args.review_recall)
    print(f"Thresholds: QUARANTINE >= {t_q:.3f}, REVIEW >= {t_r:.3f}")

    test_p = model.predict_proba(test)[:, 1]
    pred = (test_p >= 0.5).astype(int)
    actions = decide(test_p, t_q, t_r)
    print(classification_report(test.label, pred, target_names=["legit", "phishing"], digits=4))
    auc, ap_score = roc_auc_score(test.label, test_p), average_precision_score(test.label, test_p)
    print(f"ROC-AUC={auc:.4f}  PR-AUC={ap_score:.4f}")

    action_table = pd.crosstab(test.label.map({0: "legit", 1: "phishing"}), actions)
    print("\nQuarantine policy on test set:\n", action_table)
    per_corpus = (test.assign(correct=(pred == test.label.values))
                  .groupby("corpus")["correct"].mean().round(4).to_dict())
    print("\nAccuracy per corpus:", per_corpus)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "email_lr.joblib")
    (MODELS_DIR / "thresholds.json").write_text(json.dumps(
        {"quarantine": t_q, "review": t_r,
         "quarantine_precision_target": args.quarantine_precision,
         "review_recall_target": args.review_recall}, indent=2))
    (REPORTS_DIR / "email_lr_metrics.json").write_text(json.dumps({
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "roc_auc": auc, "pr_auc": ap_score,
        "report": classification_report(test.label, pred, output_dict=True),
        "confusion_matrix@0.5": confusion_matrix(test.label, pred).tolist(),
        "policy": {"thresholds": {"quarantine": t_q, "review": t_r},
                   "table": action_table.to_dict()},
        "accuracy_per_corpus": per_corpus,
        "top_coefficients": top_coefficients(model),
    }, indent=2))
    # Scores on val (used to fit the fusion model) and test (final evaluation).
    pd.concat([val.assign(lr_score=val_p), test.assign(lr_score=test_p)]) \
        [["email_id", "split", "corpus", "label", "lr_score"]] \
        .to_csv(REPORTS_DIR / "predictions.csv", index=False)
    print(f"Saved {MODELS_DIR / 'email_lr.joblib'}")


if __name__ == "__main__":
    main()
