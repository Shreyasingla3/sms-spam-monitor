"""Load data, split, train TF-IDF + Logistic Regression, evaluate.

Run alone to save the model:  python -m backend.train
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from backend.textprep import clean

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "SMSSpamCollection"
DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"


def load_data():
    """Use data/SMSSpamCollection if present, otherwise download it from UCI."""
    if not DATA_FILE.exists():
        DATA_FILE.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=60) as r:
            archive = zipfile.ZipFile(io.BytesIO(r.read()))
        DATA_FILE.write_bytes(archive.read("SMSSpamCollection"))
    with open(DATA_FILE, encoding="utf-8") as f:
        rows = [line.rstrip("\n").split("\t", 1) for line in f]
    return pd.DataFrame(rows, columns=["label", "text"])


def split(df):
    """De-duplicate on cleaned text, then stratified 70/15/15."""
    df = df.assign(clean=df.text.map(clean))
    d = df[df.clean != ""].drop_duplicates("clean").reset_index(drop=True)
    d["y"] = (d.label == "spam").astype(int)
    tr, rest = train_test_split(d, test_size=.30, stratify=d.y, random_state=42)
    va, te = train_test_split(rest, test_size=.50, stratify=rest.y, random_state=42)
    return tr, va, te


def train_model():
    """Return (model, test set, test scores)."""
    tr, _, te = split(load_data())
    model = make_pipeline(
        TfidfVectorizer(preprocessor=clean, ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(C=100, class_weight="balanced", max_iter=2000),
    ).fit(tr.text, tr.y)
    p = model.predict(te.text)
    scores = {"Accuracy": accuracy_score(te.y, p), "Precision": precision_score(te.y, p),
              "Recall": recall_score(te.y, p), "F1": f1_score(te.y, p)}
    return model, te[["text", "y"]].reset_index(drop=True), scores


if __name__ == "__main__":
    model, _, scores = train_model()
    (ROOT / "results").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "results" / "model.joblib")
    print(scores)
