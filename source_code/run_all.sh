#!/usr/bin/env bash
# Rebuilds every model from the raw Kaggle CSVs, in dependency order.
# Total time on a 12-core CPU without GPU: about 2 h 30 (most of it is DistilBERT).
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

$PY -m logistic_regression.train_url_lr        # URL model, needed by the email LR
$PY -m logistic_regression.train_email_lr      # email LR + its thresholds
$PY -m naive_bayes.train_nb                    # headers / metadata
$PY -m transformer_model.train_transformer     # DistilBERT fine-tuning
$PY -m firewall.fusion                         # stacking of the three models
$PY -m firewall.engine firewall/samples/*.eml  # sanity check on the demo emails
