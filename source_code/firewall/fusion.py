"""Stacking: a logistic regression that combines the three detectors into one decision.

Inputs are the logits of the three probabilities:
    z = b + w_lr * logit(LR) + w_nb * logit(NB) + w_tr * logit(Transformer)

It is fitted on the validation split (emails none of the base models was trained on),
and evaluated on the test split. Two variants are kept:
    - "full":       LR + NB + Transformer (the email has headers; always the case in production)
    - "no_headers": LR + Transformer (Enron / Ling rows in the dataset, or a pasted body)

Run from the project root, after the three base models:
    .venv/bin/python -m firewall.fusion
"""

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import cross_val_predict

from common.paths import FIREWALL_DIR, LR_DIR, NB_DIR, TRANSFORMER_DIR
from common.policy import decide, tune_thresholds

MODELS_DIR = FIREWALL_DIR / "models"
REPORTS_DIR = FIREWALL_DIR / "reports"
VARIANTS = {
    "full": ["lr_score", "nb_score", "transformer_score"],
    "no_headers": ["lr_score", "transformer_score"],
}
QUARANTINE_PRECISION = 0.998
REVIEW_RECALL = 0.997


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def load_predictions():
    keys = ["email_id", "split", "corpus", "label"]
    lr = pd.read_csv(LR_DIR / "reports" / "predictions.csv")
    tr = pd.read_csv(TRANSFORMER_DIR / "reports" / "predictions.csv")
    nb = pd.read_csv(NB_DIR / "reports" / "predictions.csv")
    df = lr.merge(tr, on=keys).merge(nb, on=keys, how="left")
    df["has_headers"] = df["nb_score"].notna()
    return df


def fit_variant(val, cols):
    X, y = logit(val[cols].values), val["label"].values
    meta = LogisticRegression(C=1.0, max_iter=1000)
    # Out-of-fold scores, so the thresholds are not tuned on data the model was fitted on.
    oof = cross_val_predict(meta, X, y, cv=5, method="predict_proba")[:, 1]
    t_q, t_r = tune_thresholds(y, oof, QUARANTINE_PRECISION, REVIEW_RECALL)
    meta.fit(X, y)
    return {"model": meta, "inputs": cols, "quarantine": t_q, "review": t_r}


def predict(variant, frame):
    return variant["model"].predict_proba(logit(frame[variant["inputs"]].values))[:, 1]


def scores(y, p, thr=0.5):
    pred = (p >= thr).astype(int)
    return {
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred), 4),
        "recall": round(recall_score(y, pred), 4),
        "f1": round(f1_score(y, pred), 4),
        "roc_auc": round(roc_auc_score(y, p), 5),
        "false_positives": int(((pred == 1) & (y == 0)).sum()),
        "false_negatives": int(((pred == 0) & (y == 1)).sum()),
    }


def policy_table(y, actions):
    t = pd.crosstab(pd.Series(y).map({0: "legit", 1: "phishing"}), actions)
    return {row: {a: int(t.loc[row].get(a, 0)) for a in ("DELIVER", "REVIEW", "QUARANTINE")}
            for row in t.index}


def main():
    df = load_predictions()
    val, test = df[df.split == "val"], df[df.split == "test"]
    fusion = {
        "full": fit_variant(val[val.has_headers], VARIANTS["full"]),
        "no_headers": fit_variant(val, VARIANTS["no_headers"]),
    }
    for name, v in fusion.items():
        w = dict(zip(v["inputs"], v["model"].coef_[0].round(3).tolist()))
        print(f"[{name}] weights={w} bias={v['model'].intercept_[0]:.3f} "
              f"QUARANTINE>={v['quarantine']:.3f} REVIEW>={v['review']:.3f}")

    # Evaluate: rows with headers use the full fusion, the others the no_headers one.
    th = test[test.has_headers]
    nh = test[~test.has_headers]
    final = pd.Series(index=test.index, dtype=float)
    final[th.index] = predict(fusion["full"], th)
    final[nh.index] = predict(fusion["no_headers"], nh)
    actions = pd.Series(index=test.index, dtype=object)
    for name, part in (("full", th), ("no_headers", nh)):
        v = fusion[name]
        actions[part.index] = decide(final[part.index].values, v["quarantine"], v["review"])

    y = test.label.values
    comparison = {
        "all_test": {
            "logistic_regression": scores(y, test.lr_score.values),
            "transformer": scores(y, test.transformer_score.values),
            "fusion": scores(y, final.values),
        },
        "test_with_headers": {
            "naive_bayes": scores(th.label.values, th.nb_score.values),
            "logistic_regression": scores(th.label.values, th.lr_score.values),
            "transformer": scores(th.label.values, th.transformer_score.values),
            "fusion": scores(th.label.values, final[th.index].values),
        },
    }
    lr_thr = json.loads((LR_DIR / "models" / "thresholds.json").read_text())
    lr_actions = decide(test.lr_score.values, lr_thr["quarantine"], lr_thr["review"])
    result = {
        "n_val": len(val), "n_test": len(test), "n_test_with_headers": len(th),
        "weights": {name: dict(zip(v["inputs"], v["model"].coef_[0].round(4).tolist()))
                    | {"bias": round(float(v["model"].intercept_[0]), 4)}
                    for name, v in fusion.items()},
        "thresholds": {name: {"quarantine": v["quarantine"], "review": v["review"]}
                       for name, v in fusion.items()},
        "comparison": comparison,
        "policy": {"fusion": policy_table(y, actions.values),
                   "logistic_regression_alone": policy_table(y, lr_actions)},
        "fusion_accuracy_per_corpus": (test.assign(ok=((final.values >= 0.5) == y))
                                       .groupby("corpus")["ok"].mean().round(4).to_dict()),
    }
    for scope, models in comparison.items():
        print(f"\n{scope}")
        for name, s in models.items():
            print(f"  {name:20s} acc={s['accuracy']:.4f} f1={s['f1']:.4f} auc={s['roc_auc']:.5f} "
                  f"FP={s['false_positives']} FN={s['false_negatives']}")
    print("\nPolicy (fusion):", result["policy"]["fusion"])
    print("Policy (LR alone):", result["policy"]["logistic_regression_alone"])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(fusion, MODELS_DIR / "fusion.joblib")
    (REPORTS_DIR / "fusion_metrics.json").write_text(json.dumps(result, indent=2))
    test.assign(fusion_score=final.values, action=actions.values) \
        .to_csv(REPORTS_DIR / "test_predictions.csv", index=False)
    print(f"Saved {MODELS_DIR / 'fusion.joblib'}")


if __name__ == "__main__":
    main()
