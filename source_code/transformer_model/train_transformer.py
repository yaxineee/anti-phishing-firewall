"""Fine-tune DistilBERT to detect urgency and manipulative semantics in the email text.

The model reads the subject and the start of the body (192 WordPiece tokens) and
outputs P(phishing). Training runs on CPU, so it uses a stratified sample of the
shared train split; evaluation uses the full val and test splits.

Run from the project root:
    .venv/bin/python -m transformer_model.train_transformer [--n-train 12000]
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from common.data import load_emails
from common.paths import TRANSFORMER_DIR

from .scorer import MAX_LEN, MODEL_DIR, TransformerScorer, email_text

BASE_MODEL = "distilbert-base-uncased"
REPORTS_DIR = TRANSFORMER_DIR / "reports"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=12_000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    args = ap.parse_args()
    torch.manual_seed(0)

    df = load_emails()
    train = df[df.split == "train"]
    # Stratified on corpus + label, like the shared split.
    frac = min(1.0, args.n_train / len(train))
    train = train.groupby(["corpus", "label"]).sample(frac=frac, random_state=0)
    val, test = df[df.split == "val"], df[df.split == "test"]
    print(f"train sample={len(train)}  val={len(val)}  test={len(test)}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(BASE_MODEL, num_labels=2)
    texts = [email_text(s, b) for s, b in zip(train.subject, train.body)]
    enc = tokenizer(texts, truncation=True, max_length=MAX_LEN)
    items = [{"input_ids": ids, "attention_mask": am, "labels": int(y)}
             for ids, am, y in zip(enc["input_ids"], enc["attention_mask"], train.label)]
    loader = DataLoader(items, batch_size=args.batch_size, shuffle=True,
                        collate_fn=lambda b: tokenizer.pad(b, return_tensors="pt"))

    steps = len(loader) * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    model.train()
    t0, losses = time.time(), []
    for epoch in range(args.epochs):
        for step, batch in enumerate(loader, 1):
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            losses.append(loss.item())
            if step % 50 == 0:
                print(f"epoch {epoch + 1} step {step}/{len(loader)} "
                      f"loss={np.mean(losses[-50:]):.4f} ({time.time() - t0:.0f}s)", flush=True)
    train_seconds = time.time() - t0

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(MODEL_DIR)
    tokenizer.save_pretrained(MODEL_DIR)
    del model

    scorer = TransformerScorer()
    t0 = time.time()
    val_p = scorer.predict_proba([email_text(s, b) for s, b in zip(val.subject, val.body)])
    test_p = scorer.predict_proba([email_text(s, b) for s, b in zip(test.subject, test.body)])
    per_email_ms = (time.time() - t0) / (len(val) + len(test)) * 1000

    pred = (test_p >= 0.5).astype(int)
    auc = roc_auc_score(test.label, test_p)
    print(classification_report(test.label, pred, target_names=["legit", "phishing"], digits=4))
    print(f"ROC-AUC={auc:.4f}  inference={per_email_ms:.1f} ms/email (batched, CPU)")
    per_corpus = (test.assign(correct=(pred == test.label.values))
                  .groupby("corpus")["correct"].mean().round(4).to_dict())
    print("Accuracy per corpus:", per_corpus)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "transformer_metrics.json").write_text(json.dumps({
        "base_model": BASE_MODEL, "max_len": MAX_LEN, "n_train": len(train),
        "epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
        "train_seconds": round(train_seconds), "loss_curve": losses[::10],
        "n_val": len(val), "n_test": len(test), "roc_auc": auc,
        "inference_ms_per_email": round(per_email_ms, 1),
        "report": classification_report(test.label, pred, output_dict=True),
        "confusion_matrix@0.5": confusion_matrix(test.label, pred).tolist(),
        "accuracy_per_corpus": per_corpus,
    }, indent=2))
    pd.concat([val.assign(transformer_score=val_p), test.assign(transformer_score=test_p)]) \
        [["email_id", "split", "corpus", "label", "transformer_score"]] \
        .to_csv(REPORTS_DIR / "predictions.csv", index=False)
    print(f"Saved {MODEL_DIR}")


if __name__ == "__main__":
    main()
