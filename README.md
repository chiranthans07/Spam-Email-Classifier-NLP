# Spam Email Classifier

## 📌 Project Overview
This project is a Machine Learning model that classifies SMS messages as Spam or Not Spam using Natural Language Processing techniques.

## 🛠 Technologies Used
- Python
- Pandas
- Scikit-learn
- CountVectorizer
- Multinomial Naive Bayes

## 📊 Dataset
SMS Spam Collection Dataset (UCI Machine Learning Repository)

## ⚙️ Model Workflow
1. Load dataset
2. Preprocess labels (spam=1, ham=0)
3. Convert text into numerical format using CountVectorizer
4. Train model using Multinomial Naive Bayes
5. Evaluate model using accuracy and classification report


## 🚀 How to Run
1. Install dependencies using:
   pip install -r requirements.txt
2. Run:
   python spam_classifier.py
## 📌 Sample Output

Accuracy: ~97%

Example:
Input: "Congratulations! You won 10k"
Output: SPAM

Input: "Hey, are we meeting tomorrow?"
Output: NOT SPAM
