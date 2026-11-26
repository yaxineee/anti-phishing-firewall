"""Train the Naive Bayes model on email headers and metadata.

Only the emails that kept their headers are used (CEAS_08, Nazario, Nigerian_Fraud,
SpamAssassin); Enron and Ling were published without them.

Run from the project root:
    .venv/bin/python -m naive_bayes.train_nb
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (classification_report, confusion_matrix, log_loss,
                             roc_auc_score)
from sklearn.naive_bayes import BernoulliNB, ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from common.data import load_emails
from common.paths import NB_DIR

from .features import metadata_documents

MODELS_DIR = NB_DIR / "models"
REPORTS_DIR = NB_DIR / "reports"


def build_pipeline(nb):
    return Pipeline([
        ("doc", FunctionTransformer(metadata_documents)),
        ("bag", CountVectorizer(token_pattern=r"\S+", lowercase=False, binary=True, min_df=2)),
        ("nb", nb),
    ])


def top_tokens(model, k=25):
    """Tokens with the largest log P(token|phishing) - log P(token|legit)."""
    vocab = model.named_steps["bag"].get_feature_names_out()
    logp = model.named_steps["nb"].feature_log_prob_
    ratio = logp[1] - logp[0]
    order = np.argsort(ratio)
    return {
        "phishing": [(vocab[i], round(float(ratio[i]), 3)) for i in order[::-1][:k]],
        "legit": [(vocab[i], round(float(ratio[i]), 3)) for i in order[:k]],
    }


def main():
    df = load_emails()
    df = df[df.has_headers]
    train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
    print(f"emails with headers: train={len(train)} val={len(val)} test={len(test)}")

    # Pick the NB variant and the smoothing alpha on the validation split.
    candidates = {}
    for name, cls in [("multinomial", MultinomialNB), ("bernoulli", BernoulliNB),
                      ("complement", ComplementNB)]:
        for alpha in (0.1, 0.3, 1.0, 3.0):
            m = build_pipeline(cls(alpha=alpha)).fit(train, train.label)
            p = m.predict_proba(val)[:, 1]
            candidates[(name, alpha)] = (roc_auc_score(val.label, p), log_loss(val.label, p), m)
            print(f"  {name:11s} alpha={alpha:<4} val AUC={candidates[(name, alpha)][0]:.4f}")
    best = max(candidates, key=lambda k: candidates[k][0])
    model = candidates[best][2]
    print(f"Selected {best[0]} NB, alpha={best[1]}")

    val_p = model.predict_proba(val)[:, 1]
    test_p = model.predict_proba(test)[:, 1]
    pred = (test_p >= 0.5).astype(int)
    report = classification_report(test.label, pred, target_names=["legit", "phishing"], digits=4)
    auc = roc_auc_score(test.label, test_p)
    print(report)
    print(f"ROC-AUC={auc:.4f}")
    per_corpus = (test.assign(correct=(pred == test.label.values))
                  .groupby("corpus")["correct"].mean().round(4).to_dict())
    print("Accuracy per corpus:", per_corpus)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "nb.joblib")
    (REPORTS_DIR / "nb_metrics.json").write_text(json.dumps({
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "model": best[0], "alpha": best[1], "roc_auc": auc,
        "vocabulary_size": len(model.named_steps["bag"].vocabulary_),
        "validation_search": {f"{k[0]}@{k[1]}": round(v[0], 4) for k, v in candidates.items()},
        "report": classification_report(test.label, pred, output_dict=True),
        "confusion_matrix@0.5": confusion_matrix(test.label, pred).tolist(),
        "accuracy_per_corpus": per_corpus,
        "top_tokens": top_tokens(model),
    }, indent=2))
    pd.concat([val.assign(nb_score=val_p), test.assign(nb_score=test_p)]) \
        [["email_id", "split", "corpus", "label", "nb_score"]] \
        .to_csv(REPORTS_DIR / "predictions.csv", index=False)
    print(f"Saved {MODELS_DIR / 'nb.joblib'}")


if __name__ == "__main__":
    main()
