# Logistic regression — automatic quarantine

The "Logistic Regression" part of Project 18 (Multi-vector anti-phishing firewall).
The module takes an incoming email and decides in real time: **DELIVER**, **REVIEW** or **QUARANTINE**.

## Architecture

```
incoming email ──► extracted links ──► URL LR (url_lr.joblib) ──► link risk ─────┐
      │                                                                          │
      ├──► TF-IDF of subject + body (words, 1-2 grams) ──────────────────────────┤
      │                                                                          ▼
      └──► 19 structural features (urgency, credentials, money,        ──► email LR (email_lr.joblib)
           threats, capitals, IP in a link, suspicious TLD, ...)                  │
                                                                                  ▼
                                                                    P(phishing) + thresholds
```

In the full firewall, this score is combined with the Naive Bayes and Transformer scores by a second
logistic regression (`firewall/fusion.py`).

| File | Role |
|---|---|
| `features.py` | URL features (20) and email features (19), no network access |
| `transformers.py` | scikit-learn transformers (combined text, link risk score) |
| `train_url_lr.py` | Trains the URL LR on *Malicious and Benign Webpages* |
| `train_email_lr.py` | Trains the email LR on the *Phishing Email Dataset* and tunes the thresholds |
| `quarantine.py` | Decision engine for the LR alone + CLI (the full firewall is in `firewall/`) |
| `demo/*.eml` | Sample emails |
| `reports/` | JSON metrics, coefficients, validation + test predictions |

## Usage

```bash
.venv/bin/python -m logistic_regression.train_url_lr      # ~13 min (reads the 2 GB CSV)
.venv/bin/python -m logistic_regression.train_email_lr    # ~7 min
.venv/bin/python -m logistic_regression.quarantine logistic_regression/demo/*.eml
.venv/bin/python -m logistic_regression.quarantine --subject "..." --body "..."
```

From another module:

```python
from logistic_regression.quarantine import QuarantineEngine
engine = QuarantineEngine.load()
verdict = engine.check(subject, body)
# {"action": "QUARANTINE", "score": 0.9995, "top_reasons": [["has_ip_url", 3.42], ...], ...}
```

`top_reasons` lists the features that pushed the decision the most (coefficient × value).
That is the strength of logistic regression: every decision can be explained.

## Design choices

- **Why LR for quarantine**: calibrated probability (thresholds can be set as precision / recall targets),
  fast (< 50 ms per email), interpretable.
- **Three zones instead of a 0.5 threshold**, tuned on a separate validation set:
  - QUARANTINE if score ≥ 0.772 → 99.8% precision target (very few legitimate emails quarantined)
  - REVIEW if score ≥ 0.252 → 99.7% recall target (very little phishing delivered straight away)
  - DELIVER otherwise
- **`class_weight="balanced"`** to handle class imbalance.
- **Headers ignored** by the LR: Enron and Ling have none, so the model would learn "which corpus" instead of
  "phishing or not". Headers are the Naive Bayes model's job.
- **URL: lexical features only** (character n-grams + 20 features), because an email only gives us the link,
  not the page content or WHOIS.
- `phishing_email.csv` is not used: it is a pre-cleaned merge of the other 6 corpora (duplicates).
- 70 / 15 / 15 split shared with the other models (`common/data.py`), stratified by corpus and label,
  duplicates removed first.

## Results (test set, 12,373 unseen emails)

| Model | Accuracy | Phishing F1 | ROC-AUC |
|---|---|---|---|
| Email LR (0.5 threshold) | 99.09% | 0.9913 | 0.9995 |
| URL LR (90,280 URLs) | 93.70% | 0.6958 (recall 0.816) | 0.9560 |

Quarantine policy on the test set (LR alone):

| | DELIVER | REVIEW | QUARANTINE |
|---|---|---|---|
| legitimate (5,938) | 5,786 | 128 | **24** |
| phishing (6,435) | **14** | 114 | 6,307 |

Accuracy per corpus: CEAS_08 99.46%, Enron 98.84%, Ling 97.90%, Nazario 97.45%,
Nigerian_Fraud 100%, SpamAssassin 98.51%. Details in `reports/email_lr_metrics.json`.

## Limitations

- The URL model is trained on a dataset where "malicious" mostly means content sites (adult, spam),
  not phishing pages, so on its own it misses some obvious phishing links. In the email model it is still
  useful through `has_ip_url`, `has_suspicious_tld` and the mean link risk.
- Some TF-IDF coefficients reflect the corpora ("enron", "vince", "2004") rather than phishing, so real
  scores on recent emails will be lower than on the test set.
