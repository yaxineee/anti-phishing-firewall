<div align="center">

**Université M'Hamed Bougara de Boumerdès (UMBB)**<br>
Faculté des Sciences · Département d'Informatique

**Module: Data Mining** · Semester S7 · Academic year 2026/2027

Melouka Otmane Yassine · Djemmal Salsabil · Miloudi Sarah<br>
Supervised by: S. Boudaoud

</div>

---

# Project 18 — Multi-vector anti-phishing firewall

```
final/
├── data/          Kaggle datasets
│   ├── archive/                          Phishing Email Dataset (7 CSV files)
│   └── Malicious and Benign Webpages/    URL dataset (train + test CSV)
├── source_code/   Documented Python code + trained models (see source_code/README.md)
├── report/        Technical report: Technical_Report_Project18.pdf + its LaTeX source in latex/
└── presentation/  10-minute defence deck (12 slides, speaker notes split between the three authors)
```

## Run the demo

```bash
cd source_code
uv venv .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m firewall.app          # then open http://127.0.0.1:5000
```

The trained models are included, so the demo works without retraining.
To retrain everything from the data: `./run_all.sh` (about 2 h 30 on a CPU).

## Code and reproduction

The code is written in Python 3.12 (scikit-learn, PyTorch, Transformers, Flask). Each module is documented at the
top of the file and runs from the `source_code/` folder.

| Folder | Contents |
|---|---|
| `common/` | paths, email loading, shared split, thresholds |
| `naive_bayes/` | `features.py` (header clues), `train_nb.py` |
| `transformer_model/` | `scorer.py` (inference + suspicious sentences), `train_transformer.py` |
| `logistic_regression/` | `features.py`, `train_url_lr.py`, `train_email_lr.py`, `quarantine.py` |
| `firewall/` | `fusion.py`, `engine.py`, `realtime.py`, `app.py`, `samples/*.eml` |
| `run_all.sh` | retrains everything in order (about 2 h 30 on CPU) |

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
./run_all.sh                                   # train all models
.venv/bin/python -m firewall.app               # demo at http://127.0.0.1:5000
.venv/bin/python -m firewall.realtime          # real-time mode in the console
.venv/bin/python -m firewall.engine mail.eml   # analyse one file
```

Every metric quoted in the report is written by the training scripts to each module's `reports/` folder
(`*_metrics.json`), so it can be checked.

## Rebuild the report

The report is written in LaTeX (`report/latex/main.tex`, figures in `report/latex/figures/`).
Compile it with `pdflatex main.tex` (run it twice for the table of contents), with `tectonic main.tex`,
or upload the `latex/` folder to Overleaf. The authors' names go in `\reportauthors` near the top of `main.tex`.
