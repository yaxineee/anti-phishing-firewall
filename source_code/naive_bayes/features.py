"""Turns the headers and metadata of an email into a bag of discrete tokens for Naive Bayes.

Each email becomes a "document" such as
    sender_tld=ru sender_freemail dn_brand_spoof date_hour=03 tz_invalid subj:urgent ...
and Multinomial Naive Bayes learns P(token | phishing) and P(token | legit).

What is deliberately NOT used: the exact sender/receiver domains and the year. In this
dataset each corpus comes from one mail server and one period (SpamAssassin 2002,
CEAS 2008, Nazario 2015-2022...), so those values identify the corpus, not the attack.
"""

import re
from email.utils import getaddresses, parseaddr, parsedate_tz

FREEMAIL = {
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "aol.com", "mail.ru",
    "yandex.ru", "live.com", "msn.com", "gmx.com", "gmx.de", "mail.com", "yahoo.co.uk",
    "yahoo.fr", "hotmail.fr", "rediffmail.com", "excite.com", "caramail.com",
    "protonmail.com", "icloud.com", "zoho.com", "web.de", "lycos.com", "netscape.net",
}
BRANDS = (
    "paypal", "amazon", "apple", "microsoft", "office", "outlook", "netflix", "ebay",
    "dhl", "fedex", "ups", "bank", "chase", "wells", "citi", "visa", "mastercard",
    "irs", "google", "facebook", "instagram", "linkedin", "dropbox", "docusign",
    "adobe", "wallet", "support", "security", "admin", "service", "helpdesk",
)
SUBJECT_WORD_RE = re.compile(r"[a-z]{3,}")


def _bucket(n, edges):
    for e in edges:
        if n <= e:
            return str(e)
    return f">{edges[-1]}"


def sender_tokens(sender):
    if not isinstance(sender, str) or not sender.strip():
        return ["sender_missing"]
    name, addr = parseaddr(sender)
    addr = addr.lower()
    local, _, domain = addr.partition("@")
    toks = []
    if not domain:
        return ["sender_unparsable"]
    tld = domain.rsplit(".", 1)[-1]
    toks.append(f"sender_tld={tld}")
    toks.append(f"sender_domain_depth={_bucket(domain.count('.'), [1, 2, 3])}")
    if domain in FREEMAIL:
        toks.append("sender_freemail")
    if any(ch.isdigit() for ch in domain):
        toks.append("sender_domain_digit")
    if "-" in domain:
        toks.append("sender_domain_hyphen")
    toks.append(f"local_len={_bucket(len(local), [4, 8, 12, 20])}")
    toks.append(f"local_digits={_bucket(sum(c.isdigit() for c in local), [0, 2, 4])}")
    if re.search(r"[._-]", local):
        toks.append("local_has_separator")
    if local in ("info", "noreply", "no-reply", "support", "service", "admin", "security",
                 "account", "update", "alert", "notification", "billing"):
        toks.append("local_role_account")
    name = name.strip().strip('"').strip()
    if not name:
        toks.append("dn_missing")
    else:
        low = name.lower()
        toks.append(f"dn_words={_bucket(len(name.split()), [1, 2, 3, 5])}")
        if name.isupper() and len(name) > 3:
            toks.append("dn_all_caps")
        if "@" in name:
            toks.append("dn_contains_address")
            if addr not in low:
                toks.append("dn_address_mismatch")
        for b in BRANDS:
            if b in low:
                toks.append(f"dn_brand={b}")
                if b not in domain:
                    toks.append("dn_brand_spoof")
        if local and local.split(".")[0] in low.replace(" ", ""):
            toks.append("dn_matches_local")
    return toks


def receiver_tokens(receiver, sender):
    if not isinstance(receiver, str) or not receiver.strip():
        return ["receiver_missing"]
    addrs = [a.lower() for _, a in getaddresses([receiver]) if "@" in a]
    toks = [f"n_recipients={_bucket(len(addrs), [0, 1, 2, 5])}"]
    if "undisclosed" in receiver.lower():
        toks.append("receiver_undisclosed")
    s_dom = parseaddr(sender)[1].lower().partition("@")[2] if isinstance(sender, str) else ""
    if s_dom and any(a.endswith("@" + s_dom) for a in addrs):
        toks.append("receiver_same_domain")
    if isinstance(sender, str) and addrs and parseaddr(sender)[1].lower() in addrs:
        toks.append("sender_is_receiver")
    return toks


def date_tokens(date):
    if not isinstance(date, str) or not date.strip():
        return ["date_missing"]
    parsed = parsedate_tz(date)
    if not parsed:
        return ["date_unparsable"]
    toks = []
    hour, tz = parsed[3], parsed[9]
    toks.append(f"date_hour={hour // 3 * 3:02d}")  # 3-hour slots in the sender's local time
    if not re.match(r"^\s*[A-Za-z]{3},", date):
        toks.append("date_no_weekday")
    if tz is None:
        toks.append("tz_missing")
    else:
        if abs(tz) > 14 * 3600 or tz % 900:
            toks.append("tz_invalid")  # e.g. "-1700": forged by spam software
        toks.append(f"tz={tz // 3600:+d}")
    return toks


def subject_tokens(subject):
    subject = subject if isinstance(subject, str) else ""
    low = subject.lower()
    toks = []
    if not subject.strip():
        return ["subj_empty"]
    if low.startswith(("re:", "fw:", "fwd:")):
        toks.append("subj_reply")
    letters = [c for c in subject if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.7:
        toks.append("subj_mostly_caps")
    if "!" in subject:
        toks.append("subj_exclaim")
    if "$" in subject or "€" in subject:
        toks.append("subj_money")
    if re.search(r"\d", subject):
        toks.append("subj_digit")
    if re.search(r"[^\x00-\x7f]", subject):
        toks.append("subj_non_ascii")
    toks.append(f"subj_len={_bucket(len(subject), [10, 25, 50, 80])}")
    toks.extend("subj:" + w for w in SUBJECT_WORD_RE.findall(low))
    return toks


def metadata_document(sender, receiver, date, subject):
    toks = (sender_tokens(sender) + receiver_tokens(receiver, sender)
            + date_tokens(date) + subject_tokens(subject))
    return " ".join(toks)


def metadata_documents(df):
    return [metadata_document(s, r, d, j) for s, r, d, j in
            zip(df["sender"], df["receiver"], df["date"], df["subject"])]
