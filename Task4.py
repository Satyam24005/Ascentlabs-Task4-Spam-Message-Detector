
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

data = pd.read_csv("spam.csv", encoding="latin-1")

data = data.iloc[:, :2]
data.columns = ["label", "message"]

print("\n========== DATASET ==========")
print(data.head())
print("\nTotal Messages:", len(data))

data.dropna(inplace=True)
data.drop_duplicates(inplace=True)

data["label"] = data["label"].map({
    "ham": 0,
    "spam": 1
})

data.dropna(subset=["label"], inplace=True)
data["label"] = data["label"].astype(int)

print("\n========== CLEANED DATA ==========")
print(data.head())
print("\nRemaining Messages:", len(data))


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


data["message"] = data["message"].apply(clean_text)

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
    max_features=5000
)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

print("\n========== TF-IDF COMPLETED ==========")
print("Training Data Shape:", X_train_tfidf.shape)
print("Testing Data Shape:", X_test_tfidf.shape)

model = MultinomialNB()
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
    target_names=["Legitimate", "Scam"]
))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legitimate", "Scam"],
    yticklabels=["Legitimate", "Scam"]
)

plt.title("Scam Message Detector - Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.tight_layout()
plt.show()

joblib.dump(model, "scam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("\nMODEL AND VECTORIZER SAVED SUCCESSFULLY!")


def predict_message(message):

    cleaned_message = clean_text(message)

    message_vector = vectorizer.transform([cleaned_message])

    prediction = model.predict(message_vector)[0]

    probability = model.predict_proba(message_vector)[0][1]

    print("\nEntered Message:", message)

    if prediction == 1:
        print("Prediction: SCAM MESSAGE")
    else:
        print("Prediction: LEGITIMATE MESSAGE")

    print("Scam Probability:", round(probability * 100, 2), "%")


print("\n======================================")
print("       SCAM MESSAGE DETECTOR")
print("======================================")

while True:

    user_message = input("\nEnter SMS Message (or type exit): ")

    if user_message.lower() == "exit":
        print("\nThank you for using Scam Message Detector!")
        break

    predict_message(user_message)
