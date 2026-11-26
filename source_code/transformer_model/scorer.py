"""Inference wrapper around the fine-tuned DistilBERT phishing classifier.

Besides the probability for the whole email, `suspicious_sentences` scores every
sentence on its own, which surfaces the urgent / manipulative lines that drove
the decision ("Your account will be suspended within 24 hours").
"""

import re

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common.paths import TRANSFORMER_DIR

MODEL_DIR = TRANSFORMER_DIR / "models" / "distilbert-phishing"
MAX_LEN = 192
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def email_text(subject, body):
    # Collapse whitespace so the 192-token window is spent on words, not on layout.
    return re.sub(r"\s+", " ", f"{subject or ''} . {body or ''}").strip()


class TransformerScorer:
    def __init__(self, model_dir=MODEL_DIR, device="cpu"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device).eval()
        self.device = device

    @torch.inference_mode()
    def predict_proba(self, texts, batch_size=64, max_len=MAX_LEN):
        out = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(texts[i:i + batch_size], truncation=True, max_length=max_len,
                                 padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits
            out.append(torch.softmax(logits, -1)[:, 1].cpu().numpy())
        return np.concatenate(out) if out else np.array([])

    def score(self, subject, body):
        return float(self.predict_proba([email_text(subject, body)])[0])

    def suspicious_sentences(self, subject, body, k=3, min_chars=20):
        sentences = [s.strip() for s in SENTENCE_RE.split(f"{subject or ''}\n{body or ''}")]
        sentences = list(dict.fromkeys(s for s in sentences if len(s) >= min_chars))[:40]
        if not sentences:
            return []
        scores = self.predict_proba(sentences, max_len=64)
        order = np.argsort(scores)[::-1][:k]
        return [(sentences[i][:200], round(float(scores[i]), 3)) for i in order if scores[i] >= 0.5]
