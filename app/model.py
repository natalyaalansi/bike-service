from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

FEATURES = {
    "baseline": ("word", (1, 1)),
    "short": ("char_wb", (2, 4)),
    "long": ("char_wb", (3, 5)),
}
SEED = 317
LIMIT = 300


def valid(text):
    return len(text) <= LIMIT and any(c.isalpha() for c in text)


def train(rows, version):
    analyzer, sizes = FEATURES[version]
    model = make_pipeline(
        TfidfVectorizer(analyzer=analyzer, ngram_range=sizes),
        LogisticRegression(C=4, random_state=SEED, max_iter=500),
    )
    return model.fit([r["text"] for r in rows], [r["label"] for r in rows])
