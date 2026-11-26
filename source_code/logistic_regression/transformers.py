"""scikit-learn transformers used inside the email pipeline (kept in their own module
so the saved .joblib files can be reloaded from anywhere)."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

from .features import email_feature_matrix, extract_urls


def as_list(x):
    return list(x)


def combined_text(X):
    return (X["subject"].fillna("") + " \n " + X["body"].fillna("")).tolist()


def structural_features(X):
    return email_feature_matrix(X["subject"].tolist(), X["body"].tolist())


class UrlRiskTransformer(BaseEstimator, TransformerMixin):
    """Scores every link in an email with the URL logistic regression and returns
    [max risk, mean risk, number of links scored >= 0.5]."""

    def __init__(self, url_model=None, max_urls=20):
        self.url_model = url_model
        self.max_urls = max_urls

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        texts = combined_text(X)
        per_email = [extract_urls(t)[: self.max_urls] for t in texts]
        flat = [u for urls in per_email for u in urls]
        scores = self.url_model.predict_proba(flat)[:, 1] if flat else np.array([])
        out = np.zeros((len(texts), 3))
        i = 0
        for row, urls in enumerate(per_email):
            if urls:
                s = scores[i:i + len(urls)]
                out[row] = [s.max(), s.mean(), (s >= 0.5).sum()]
                i += len(urls)
        return out
