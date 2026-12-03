from pathlib import Path
import csv
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

DEPARTMENTS = {"billing": "Finance", "delivery": "Logistics",
               "technical": "Technical support", "refund": "Customer service",
               "general": "Sales"}
DATA = Path(__file__).parent / "data" / "messages.csv"

def load_data():
    with DATA.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    return [r["text"] for r in rows], [r["label"] for r in rows]

def build_model():
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                         LogisticRegression(max_iter=1000, random_state=42))

def train():
    x, y = load_data()
    return build_model().fit(x, y)

def route(model, message, threshold=0.40):
    if not isinstance(message, str) or not message.strip() or len(message) > 2000:
        return "manual_review", "Human review", 0.0
    probabilities = model.predict_proba([message])[0]
    index = probabilities.argmax()
    score = float(probabilities[index])
    label = str(model.classes_[index])
    if score < threshold:
        return "manual_review", "Human review", score
    return label, DEPARTMENTS[label], score
