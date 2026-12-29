"""Text cleaning shared by training and the live pipeline, so both see identical input."""
import re
import string

PUNCT = str.maketrans(string.punctuation, " " * len(string.punctuation))


def clean(text):
    """Lowercase, replace links/money/numbers with marker words, drop punctuation."""
    t = text.lower()
    t = re.sub(r"(https?://\S+|www\.\S+)", " urltoken ", t)
    t = re.sub(r"[£$€₹]\s?\d[\d,.]*", " moneytoken ", t)
    t = re.sub(r"\d{5,}", " phonetoken ", t)
    t = re.sub(r"\d+", " numtoken ", t)
    return " ".join(t.translate(PUNCT).split())
