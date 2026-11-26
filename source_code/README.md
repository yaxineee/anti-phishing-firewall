# Project 18 — Multi-vector anti-phishing firewall

Analyses every incoming email in real time and decides: **DELIVERED**, **REVIEW** or **QUARANTINE**.
Three models look at three attack vectors, then a logistic regression fusion makes the decision.

```
email ─┬─ headers (From/To/Date/Subject) ─► Naive Bayes              ─┐
       ├─ subject + body                 ─► DistilBERT (Transformer)  ├─► fusion (logistic regression) ─► action
       └─ body + links                   ─► Logistic regression      ─┘
```

## Deliverables

| Deliverable | Where |
|---|---|
| Technical report | `../report/Technical_Report_Project18.pdf`, LaTeX source in `../report/latex/` |
| Documented source code | `common/`, `naive_bayes/`, `transformer_model/`, `logistic_regression/`, `firewall/` |
| Demo | `.venv/bin/python -m firewall.app`, then open http://127.0.0.1:5000 |

## Results (test set the models never saw)

| Model | Accuracy | ROC-AUC | Scope |
|---|---|---|---|
| Naive Bayes (headers) | 97.37% | 0.9967 | 7,426 emails with headers |
| DistilBERT (text) | 98.22% | 0.9988 | 12,373 emails |
| Logistic regression (content + links) | 99.09% | 0.9995 | 12,373 emails |
| **Fusion** | **99.45%** | **0.9998** | 7,426 emails with headers |
| **Fusion** | **99.21%** | **0.9997** | 12,373 emails |

Quarantine policy (fusion, 12,373 emails): 25 legitimate emails quarantined out of 5,938, 22 phishing emails
delivered out of 6,435, 136 emails sent to manual review. About 50 ms per email on CPU.

## Setup

```bash
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

The Kaggle data is in `../data/` (`archive/` = Phishing Email Dataset, `Malicious and Benign Webpages/`). The code finds it automatically. All commands below run from this `source_code/` folder.

## Usage

```bash
./run_all.sh                                                  # retrain everything (≈ 2 h 30 on CPU)
.venv/bin/python -m firewall.app                              # web demo
.venv/bin/python -m firewall.realtime                         # real time: watches mailbox/incoming/
cp firewall/samples/*.eml mailbox/incoming/                   # (in another terminal)
.venv/bin/python -m firewall.engine firewall/samples/*.eml    # command-line analysis
```

## Layout

```
common/               paths, email loading, shared 70/15/15 split, threshold policy
naive_bayes/          features.py (header clues), train_nb.py
transformer_model/    scorer.py (inference + suspicious sentences), train_transformer.py
logistic_regression/  features.py, train_url_lr.py, train_email_lr.py, quarantine.py (own README)
firewall/             fusion.py, engine.py, realtime.py, app.py, templates/, samples/
```

Each script writes its metrics to its module's `reports/` folder (`*_metrics.json`).

## Limitations

The corpora are old (2000–2008 for most legitimate emails) and each comes from a single source, so part of
the score comes from these biases. A modern legitimate business email can be quarantined
(see `firewall/samples/08_invoice_reminder.eml`). Details in section 9 of the report.
