"""Train and compare spam classifiers on the SMS Spam Collection.

Run:  python train.py
Saves the best model to model.joblib and metrics to metrics.json.
"""
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

df = pd.read_csv("data/sms.tsv", sep="\t", header=None, names=["label", "text"])
df = df.drop_duplicates()
df["y"] = (df["label"] == "spam").astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["y"], test_size=0.2, random_state=42, stratify=df["y"]
)

models = {
    "Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Linear SVM": LinearSVC(class_weight="balanced"),
}

results, best_name, best_f1, best_pipe = {}, None, -1, None
for name, clf in models.items():
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english",
                                  ngram_range=(1, 2), min_df=2)),
        ("clf", clf),
    ])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    results[name] = {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    print(name, results[name])
    if results[name]["f1"] > best_f1:
        best_name, best_f1, best_pipe = name, results[name]["f1"], pipe

# Fit best model's vectorizer/classifier is already trained; save it.
joblib.dump(best_pipe, "model.joblib")
results["_meta"] = {"best_model": best_name, "n_samples": int(len(df)),
                    "spam_share": round(float(df["y"].mean()), 4)}
with open("metrics.json", "w") as f:
    json.dump(results, f, indent=2)
print("Best model:", best_name)
