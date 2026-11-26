"""Every path used by the project, in one place."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _find_data_dir():
    """The Kaggle folders sit either next to the code (development layout) or in a
    sibling `data/` folder (final/ delivery layout: final/source_code + final/data)."""
    for candidate in (ROOT, ROOT / "data", ROOT.parent / "data"):
        if (candidate / "archive").is_dir():
            return candidate
    return ROOT


DATA_DIR = _find_data_dir()

WEB_DIR = DATA_DIR / "Malicious and Benign Webpages"
WEB_TRAIN = WEB_DIR / "Webpages_Classification_train_data.csv" / "Webpages_Classification_train_data.csv"
WEB_TEST = WEB_DIR / "Webpages_Classification_test_data.csv" / "Webpages_Classification_test_data.csv"

EMAIL_DIR = DATA_DIR / "archive"
# phishing_email.csv is a pre-merged, pre-cleaned copy of the others, so it is skipped
# to avoid counting the same message twice.
EMAIL_CORPORA = ["CEAS_08", "Enron", "Ling", "Nazario", "Nigerian_Fraud", "SpamAssasin"]
# Corpora that keep the original headers (sender, receiver, date).
HEADER_CORPORA = ["CEAS_08", "Nazario", "Nigerian_Fraud", "SpamAssasin"]

CACHE_DIR = ROOT / "common" / "cache"
LR_DIR = ROOT / "logistic_regression"
NB_DIR = ROOT / "naive_bayes"
TRANSFORMER_DIR = ROOT / "transformer_model"
FIREWALL_DIR = ROOT / "firewall"
