"""Logistic regression quarantine engine, usable on its own.

The complete firewall (firewall/engine.py) combines this model with Naive Bayes and
the Transformer; this module is the LR part alone.

Usage as a library:
    from logistic_regression.quarantine import QuarantineEngine
    engine = QuarantineEngine.load()
    verdict = engine.check(subject, body)

Usage from the command line:
    .venv/bin/python -m logistic_regression.quarantine message.eml [more.eml ...]
    .venv/bin/python -m logistic_regression.quarantine --subject "..." --body "..."
"""

import argparse
import email
import json
from email import policy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import EMAIL_FEATURE_NAMES
from .paths import MODELS_DIR
from .train_email_lr import URL_RISK_NAMES


def parse_eml(raw):
    """Return (headers dict, subject, body) from a raw RFC 822 message (bytes or str)."""
    msg = (email.message_from_bytes(raw, policy=policy.default) if isinstance(raw, bytes)
           else email.message_from_string(raw, policy=policy.default))
    headers = {k: (str(msg.get(h)) if msg.get(h) is not None else None)
               for k, h in (("sender", "from"), ("receiver", "to"), ("date", "date"))}
    subject = str(msg.get("subject", "") or "")
    parts = []
    for part in msg.walk() if msg.is_multipart() else [msg]:
        if part.get_content_type() in ("text/plain", "text/html"):
            try:
                parts.append(part.get_content())
            except (LookupError, UnicodeDecodeError):
                parts.append(part.get_payload(decode=True).decode("latin-1", "replace"))
    return headers, subject, "\n".join(parts)


class QuarantineEngine:
    def __init__(self, model, thresholds):
        self.model = model
        self.t_quarantine = thresholds["quarantine"]
        self.t_review = thresholds["review"]
        union = model.named_steps["features"]
        vocab = union.transformer_list[0][1].named_steps["tfidf"].get_feature_names_out()
        self._names = np.array(list(vocab) + EMAIL_FEATURE_NAMES + URL_RISK_NAMES)
        self._coef = model.named_steps["clf"].coef_[0]

    @classmethod
    def load(cls, models_dir=MODELS_DIR):
        models_dir = Path(models_dir)
        model = joblib.load(models_dir / "email_lr.joblib")
        thresholds = json.loads((models_dir / "thresholds.json").read_text())
        return cls(model, thresholds)

    @staticmethod
    def _frame(subject, body):
        return pd.DataFrame({"subject": [subject or ""], "body": [body or ""]})

    def score(self, subject, body):
        return float(self.model.predict_proba(self._frame(subject, body))[0, 1])

    def explain(self, subject, body, towards_phishing=True, k=5):
        """Features that pushed the logit (coef * value) the most towards the verdict:
        positive contributions for a suspicious mail, negative ones for a delivered mail."""
        x = self.model.named_steps["features"].transform(self._frame(subject, body)).tocsr()[0]
        contrib = x.multiply(self._coef).toarray()[0]
        sign = 1 if towards_phishing else -1
        idx = np.argsort(sign * contrib)[::-1]
        return [(str(self._names[i]), round(float(contrib[i]), 3))
                for i in idx[:k] if sign * contrib[i] > 0]

    def check(self, subject, body, explain=5):
        score = self.score(subject, body)
        action = ("QUARANTINE" if score >= self.t_quarantine
                  else "REVIEW" if score >= self.t_review else "DELIVER")
        return {
            "action": action,
            "score": round(score, 4),
            "thresholds": {"quarantine": round(self.t_quarantine, 4),
                           "review": round(self.t_review, 4)},
            "top_reasons": (self.explain(subject, body, action != "DELIVER", explain)
                            if explain else []),
        }


def main():
    ap = argparse.ArgumentParser(description="Anti-phishing quarantine (logistic regression)")
    ap.add_argument("eml", nargs="*", help=".eml files to check")
    ap.add_argument("--subject")
    ap.add_argument("--body")
    args = ap.parse_args()

    engine = QuarantineEngine.load()
    items = [(p, *parse_eml(Path(p).read_bytes())[1:]) for p in args.eml]
    if args.subject is not None or args.body is not None:
        items.append(("<cli>", args.subject or "", args.body or ""))
    if not items:
        ap.error("give .eml files or --subject/--body")
    for name, subject, body in items:
        verdict = engine.check(subject, body)
        print(json.dumps({"email": name, "subject": subject[:80], **verdict}, ensure_ascii=False))


if __name__ == "__main__":
    main()
