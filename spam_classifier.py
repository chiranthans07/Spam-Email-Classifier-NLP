# ================================
# SPAM EMAIL CLASSIFIER PROJECT
# ================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -------------------------------
# 1. Load Dataset
# -------------------------------

data = pd.read_csv("spam.csv", encoding='latin-1')

# Keep only required columns
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Convert labels to binary
# ham = 0 (Not Spam)
# spam = 1 (Spam)
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

print("Dataset Loaded Successfully ✅")
print("Total Messages:", len(data))
print(data.head())


# -------------------------------
# 2. Split Data
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    data['message'],
    data['label'],
    test_size=0.2,
    random_state=42
)

print("\nData Split Completed ✅")


# -------------------------------
# 3. Convert Text to Numerical Features
# -------------------------------

vectorizer = CountVectorizer()

X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

print("Text Vectorization Completed ✅")


# -------------------------------
# 4. Train Model (Naive Bayes)
# -------------------------------

model = MultinomialNB()
model.fit(X_train_vec, y_train)

print("Model Training Completed ✅")


# -------------------------------
# 5. Evaluate Model
# -------------------------------

y_pred = model.predict(X_test_vec)

accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("MODEL EVALUATION")
print("==============================")
print("Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))


# -------------------------------
# 6. Custom Prediction
# -------------------------------

print("\n==============================")
print("TEST YOUR OWN MESSAGE")
print("==============================")

while True:
    user_input = input("\nEnter a message (or type 'exit' to quit): ")

    if user_input.lower() == 'exit':
        print("Program Ended ✅")
        break

    user_vec = vectorizer.transform([user_input])
    prediction = model.predict(user_vec)

    if prediction[0] == 1:
        print("🚨 This message is SPAM")
    else:
        print("✅ This message is NOT SPAM")
