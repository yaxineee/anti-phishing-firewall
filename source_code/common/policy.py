"""Turns a phishing probability into an action, with thresholds tuned on validation data."""

import numpy as np
from sklearn.metrics import precision_recall_curve

ACTIONS = ("DELIVER", "REVIEW", "QUARANTINE")


def tune_thresholds(y_true, proba, quarantine_precision, review_recall):
    """QUARANTINE threshold: lowest score whose precision >= target (few legit mails
    quarantined). REVIEW threshold: highest score that still keeps recall >= target
    (few phishing mails delivered straight to the inbox)."""
    precision, recall, thr = precision_recall_curve(y_true, proba)
    precision, recall = precision[:-1], recall[:-1]
    ok = np.where(precision >= quarantine_precision)[0]
    t_quarantine = float(thr[ok[0]]) if len(ok) else 0.99
    ok = np.where(recall >= review_recall)[0]
    t_review = float(thr[ok[-1]]) if len(ok) else 0.5
    t_review = min(t_review, t_quarantine)
    return t_quarantine, t_review


def decide(proba, t_quarantine, t_review):
    return np.where(proba >= t_quarantine, "QUARANTINE",
                    np.where(proba >= t_review, "REVIEW", "DELIVER"))
