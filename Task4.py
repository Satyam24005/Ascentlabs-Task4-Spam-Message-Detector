
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "scam_messages.csv"

data = pd.read_csv(DATA_PATH)

data = data[["text", "label"]].copy()
data.columns = ["message", "label"]

print("\n========== DATASET ==========")
print(data.head())
print("\nTotal Messages:", len(data))

print("\n========== LABEL DISTRIBUTION ==========")
print(data["label"].value_counts())

data.dropna(subset=["message", "label"], inplace=True)
data.drop_duplicates(subset=["message"], inplace=True)

data["label"] = data["label"].astype(str).str.lower().str.strip()

data = data[data["label"].isin(["safe", "scam"])].copy()

data["label"] = data["label"].map({
    "safe": 0,
    "scam": 1
}).astype(int)

print("\n========== CLEANED DATA ==========")
print(data.head())
print("\nRemaining Messages:", len(data))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

data["message"] = data["message"].apply(clean_text)

data = data[data["message"].str.len() > 0].copy()

print("\n========== PREPROCESSED MESSAGES ==========")
print(data["message"].head())

X = data["message"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Messages:", len(X_train))
print("Testing Messages:", len(X_test))

vectorizer = TfidfVectorizer(
    stop_words="english",
    max_features=5000,
    ngram_range=(1, 2)
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\n========== TF-IDF COMPLETED ==========")
print("Training Data Shape:", X_train_tfidf.shape)
print("Testing Data Shape:", X_test_tfidf.shape)

model = MultinomialNB(alpha=0.5)
model.fit(X_train_tfidf, y_train)

print("\nMODEL TRAINED SUCCESSFULLY!")

y_pred = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, y_pred)

print("\n========== MODEL EVALUATION ==========")
print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Safe", "Scam"],
    zero_division=0
))

cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Safe", "Scam"],
    yticklabels=["Safe", "Scam"]
)

plt.title("Scam Message Detector - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()

plt.savefig(BASE_DIR / "confusion_matrix.png", dpi=300)
plt.show()

joblib.dump(model, BASE_DIR / "scam_model.pkl")
joblib.dump(vectorizer, BASE_DIR / "vectorizer.pkl")

print("\nMODEL AND VECTORIZER SAVED SUCCESSFULLY!")

def predict_message(message):

    cleaned_message = clean_text(message)

    if not cleaned_message:
        print("\nPlease enter a valid message.")
        return

    message_vector = vectorizer.transform([cleaned_message])

    prediction = model.predict(message_vector)[0]

    probabilities = model.predict_proba(message_vector)[0]
    scam_probability = probabilities[1]

    print("\n======================================")
    print("Entered Message:", message)

    if prediction == 1:
        print("Prediction: SCAM MESSAGE")
    else:
        print("Prediction: SAFE MESSAGE")

    print("Scam Probability:", round(scam_probability * 100, 2), "%")
    print("======================================")

print("\n======================================")
print("       SCAM MESSAGE DETECTOR")
print("======================================")

while True:

    user_message = input("\nEnter SMS Message (or type exit): ")

    if user_message.lower().strip() == "exit":
        print("\nThank you for using Scam Message Detector!")
        break

    predict_message(user_message)
