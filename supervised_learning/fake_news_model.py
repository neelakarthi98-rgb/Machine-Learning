# ==============================
# FAKE NEWS DETECTION SYSTEM
# ==============================

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1️⃣ Load Dataset
df = pd.read_csv("fake_news.csv")

print("Dataset Loaded Successfully")
print(df.head())

# 2️⃣ Split Data
X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3️⃣ Convert Text to Numerical Features
vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# 4️⃣ Train Model
model = LogisticRegression()
model.fit(X_train_tfidf, y_train)

# 5️⃣ Prediction
y_pred = model.predict(X_test_tfidf)

# 6️⃣ Evaluation
print("\n✅ Accuracy:", accuracy_score(y_test, y_pred))
print("\n📊 Classification Report:\n")
print(classification_report(y_test, y_pred))

# 7️⃣ Test Custom News
def predict_news(news_text):
    news_tfidf = vectorizer.transform([news_text])
    prediction = model.predict(news_tfidf)
    return prediction[0]

# Example
sample_news = "NASA discovers water on Mars"
print("\n📰 News:", sample_news)
print("Prediction:", predict_news(sample_news))