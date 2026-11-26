"""The multi-vector anti-phishing firewall: one call analyses one incoming email.

    raw email ─┬─ headers + subject ──► Naive Bayes        ─► nb_score ─────────┐
               ├─ subject + body    ──► DistilBERT          ─► transformer_score ├─► fusion LR ─► action
               └─ body + links      ──► Logistic Regression ─► lr_score ─────────┘

Usage:
    from firewall.engine import Firewall
    fw = Firewall.load()
    verdict = fw.analyze_raw(open("mail.eml", "rb").read())

    .venv/bin/python -m firewall.engine firewall/samples/*.eml
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from common.paths import NB_DIR
from logistic_regression.quarantine import QuarantineEngine, parse_eml
from naive_bayes.features import metadata_document
from transformer_model.scorer import TransformerScorer

from .fusion import MODELS_DIR, logit


class Firewall:
    def __init__(self, lr, nb, transformer, fusion):
        self.lr = lr
        self.nb = nb
        self.transformer = transformer
        self.fusion = fusion
        vocab = nb.named_steps["bag"].get_feature_names_out()
        logp = nb.named_steps["nb"].feature_log_prob_
        self._nb_ratio = dict(zip(vocab, logp[1] - logp[0]))

    @classmethod
    def load(cls):
        return cls(
            lr=QuarantineEngine.load(),
            nb=joblib.load(NB_DIR / "models" / "nb.joblib"),
            transformer=TransformerScorer(),
            fusion=joblib.load(MODELS_DIR / "fusion.joblib"),
        )

    def _nb_reasons(self, doc, towards_phishing, k=5):
        sign = 1 if towards_phishing else -1
        toks = {t: self._nb_ratio[t] for t in set(doc.split()) if t in self._nb_ratio}
        ranked = sorted(toks.items(), key=lambda kv: -sign * kv[1])
        return [(t, round(float(r), 2)) for t, r in ranked[:k] if sign * r > 0]

    def analyze(self, subject, body, sender=None, receiver=None, date=None):
        t0 = time.perf_counter()
        timings = {}

        has_headers = bool(sender)
        nb_score = None
        if has_headers:
            frame = pd.DataFrame([{"sender": sender, "receiver": receiver, "date": date,
                                   "subject": subject}])
            nb_score = float(self.nb.predict_proba(frame)[0, 1])
        timings["naive_bayes"] = time.perf_counter() - t0

        t1 = time.perf_counter()
        tr_score = self.transformer.score(subject, body)
        timings["transformer"] = time.perf_counter() - t1

        t1 = time.perf_counter()
        lr_score = self.lr.score(subject, body)
        timings["logistic_regression"] = time.perf_counter() - t1

        variant = self.fusion["full" if has_headers else "no_headers"]
        inputs = {"lr_score": lr_score, "nb_score": nb_score, "transformer_score": tr_score}
        x = logit([[inputs[c] for c in variant["inputs"]]])
        final = float(variant["model"].predict_proba(x)[0, 1])
        contributions = dict(zip(variant["inputs"],
                                 np.round(variant["model"].coef_[0] * x[0], 3).tolist()))
        action = ("QUARANTINE" if final >= variant["quarantine"]
                  else "REVIEW" if final >= variant["review"] else "DELIVER")
        suspicious = action != "DELIVER"

        t1 = time.perf_counter()
        reasons = {
            "logistic_regression": self.lr.explain(subject, body, suspicious),
            "naive_bayes": (self._nb_reasons(metadata_document(sender, receiver, date, subject),
                                             suspicious) if has_headers else []),
            "transformer": self.transformer.suspicious_sentences(subject, body) if suspicious else [],
        }
        timings["explanations"] = time.perf_counter() - t1
        return {
            "action": action,
            "score": round(final, 4),
            "scores": {k: (None if v is None else round(v, 4)) for k, v in inputs.items()},
            "fusion": {"variant": "full" if has_headers else "no_headers",
                       "contributions": contributions,
                       "thresholds": {"quarantine": round(variant["quarantine"], 4),
                                      "review": round(variant["review"], 4)}},
            "reasons": reasons,
            "latency_ms": {k: round(v * 1000, 1) for k, v in timings.items()}
                          | {"total": round((time.perf_counter() - t0) * 1000, 1)},
        }

    def analyze_raw(self, raw):
        headers, subject, body = parse_eml(raw)
        return {"from": headers["sender"], "subject": subject,
                **self.analyze(subject, body, **headers)}


def main():
    ap = argparse.ArgumentParser(description="Multi-vector anti-phishing firewall")
    ap.add_argument("eml", nargs="+")
    args = ap.parse_args()
    fw = Firewall.load()
    for path in args.eml:
        v = fw.analyze_raw(Path(path).read_bytes())
        print(json.dumps({"email": path, **v}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
