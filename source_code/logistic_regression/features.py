"""Hand-crafted feature extraction shared by the URL and email logistic regression models.

Everything here works on raw strings so the same code runs at training time
(on the Kaggle CSVs) and at inference time (on a live incoming email).
"""

import math
import re
from collections import Counter
from urllib.parse import urlparse

import numpy as np

URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>\"')\]]+", re.IGNORECASE)
IP_HOST_RE = re.compile(r"^\d{1,3}(?:\.\d{1,3}){3}$")
HTML_TAG_RE = re.compile(r"<\s*(a|html|body|div|table|img|form|script|iframe)\b", re.IGNORECASE)
EMAIL_ADDR_RE = re.compile(r"[\w.+-]+@([\w-]+\.)+[\w-]+")

SUSPICIOUS_TLDS = {
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "click", "link", "info",
    "biz", "ru", "cn", "su", "pw", "cc", "ws", "loan", "online", "site",
}
SHORTENERS = {
    "bit.ly", "goo.gl", "tinyurl.com", "ow.ly", "t.co", "is.gd", "buff.ly",
    "adf.ly", "bitly.com", "cutt.ly", "rebrand.ly", "shorturl.at", "tiny.cc",
}
URL_KEYWORDS = (
    "login", "signin", "verify", "account", "update", "secure", "bank", "confirm",
    "password", "webscr", "paypal", "ebay", "free", "bonus", "lucky", "admin",
)

# Social-engineering vocabulary (English, the language of both datasets).
URGENCY_TERMS = (
    "urgent", "immediately", "act now", "within 24 hours", "within 48 hours",
    "expire", "expires", "suspended", "suspend", "deadline", "final notice",
    "last chance", "limited time", "as soon as possible", "asap", "right away",
)
CREDENTIAL_TERMS = (
    "verify your account", "confirm your", "update your", "password", "login",
    "log in", "sign in", "username", "social security", "credit card",
    "bank account", "pin number", "security question", "click here", "click below",
)
MONEY_TERMS = (
    "$", "usd", "million", "lottery", "winner", "won", "prize", "inheritance",
    "beneficiary", "transfer", "wire", "western union", "investment", "cash",
)
THREAT_TERMS = (
    "unauthorized", "unusual activity", "locked", "restricted", "fraud",
    "compromised", "terminated", "legal action", "penalty",
)


def _entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    n = len(s)
    return -sum(c / n * math.log2(c / n) for c in counts.values())


# --------------------------------------------------------------------------- URL

URL_FEATURE_NAMES = [
    "url_len", "host_len", "path_len", "n_dots", "n_hyphens", "n_digits",
    "n_special", "n_subdomains", "has_ip", "is_https", "has_at", "has_port",
    "has_double_slash_redirect", "suspicious_tld", "is_shortener",
    "n_keywords", "host_entropy", "digit_ratio", "query_len", "n_params",
]


def url_features(url):
    """Lexical features of a single URL (no network lookup, so it is safe in real time)."""
    raw = url.strip()
    try:
        parsed = urlparse(raw if "://" in raw else "http://" + raw)
    except ValueError:  # e.g. "http://[broken" found in spam bodies
        parsed = urlparse("http://" + re.sub(r"[\[\]]", "", raw.split("://")[-1]))
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""
    low = raw.lower()
    tld = host.rsplit(".", 1)[-1] if "." in host else ""
    try:
        has_port = parsed.port is not None
    except ValueError:
        has_port = True
    n_digits = sum(ch.isdigit() for ch in raw)
    return [
        len(raw),
        len(host),
        len(path),
        raw.count("."),
        raw.count("-"),
        n_digits,
        sum(not ch.isalnum() and ch not in ".-/:" for ch in raw),
        max(host.count(".") - 1, 0),
        int(bool(IP_HOST_RE.match(host))),
        int(parsed.scheme == "https"),
        int("@" in raw),
        int(has_port),
        int("//" in raw[raw.find("://") + 3:] if "://" in raw else "//" in raw),
        int(tld in SUSPICIOUS_TLDS),
        int(host.removeprefix("www.") in SHORTENERS),
        sum(k in low for k in URL_KEYWORDS),
        _entropy(host),
        n_digits / max(len(raw), 1),
        len(parsed.query),
        parsed.query.count("&") + (1 if parsed.query else 0),
    ]


def url_feature_matrix(urls):
    return np.asarray([url_features(u) for u in urls], dtype=np.float64)


def extract_urls(text):
    return URL_RE.findall(text or "")


# ------------------------------------------------------------------------- Email

EMAIL_FEATURE_NAMES = [
    "n_urls", "n_unique_domains", "has_ip_url", "has_shortener", "has_suspicious_tld",
    "has_at_in_url", "body_len_log", "subject_len", "upper_ratio", "subject_upper_ratio",
    "n_exclaim", "subject_exclaim", "n_urgency", "n_credential", "n_money", "n_threat",
    "has_html", "n_emails_in_body", "has_reply_prefix",
]


def _count_terms(text, terms):
    return sum(text.count(t) for t in terms)


def email_features(subject, body):
    """Content/structure features of an email, independent of the header fields.

    Header fields (sender, date, receiver) are deliberately ignored: half of the
    training corpora (Enron, Ling) have none, so using them would let the model
    learn "which dataset is this" instead of "is this phishing".
    """
    subject = subject if isinstance(subject, str) else ""
    body = body if isinstance(body, str) else ""
    text = f"{subject}\n{body}"
    low = text.lower()
    urls = extract_urls(text)
    hosts = []
    for u in urls:
        try:
            hosts.append((urlparse(u if "://" in u else "http://" + u).hostname or "").lower())
        except ValueError:
            continue
    letters = [ch for ch in text if ch.isalpha()]
    subj_letters = [ch for ch in subject if ch.isalpha()]
    return [
        len(urls),
        len(set(hosts)),
        int(any(IP_HOST_RE.match(h) for h in hosts)),
        int(any(h.removeprefix("www.") in SHORTENERS for h in hosts)),
        int(any(h.rsplit(".", 1)[-1] in SUSPICIOUS_TLDS for h in hosts if "." in h)),
        int(any("@" in u for u in urls)),
        math.log1p(len(body)),
        len(subject),
        sum(ch.isupper() for ch in letters) / max(len(letters), 1),
        sum(ch.isupper() for ch in subj_letters) / max(len(subj_letters), 1),
        text.count("!"),
        subject.count("!"),
        _count_terms(low, URGENCY_TERMS),
        _count_terms(low, CREDENTIAL_TERMS),
        _count_terms(low, MONEY_TERMS),
        _count_terms(low, THREAT_TERMS),
        int(bool(HTML_TAG_RE.search(body))),
        len(EMAIL_ADDR_RE.findall(body)),
        int(subject.lower().startswith(("re:", "fw:", "fwd:"))),
    ]


def email_feature_matrix(subjects, bodies):
    return np.asarray(
        [email_features(s, b) for s, b in zip(subjects, bodies)], dtype=np.float64
    )
