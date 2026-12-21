# ==============================
# INCREMENT 1 – Combine Dataset
# ==============================

import pandas as pd

fake = pd.read_csv("fake.csv")
real = pd.read_csv("real.csv")

fake["label"] = 0
real["label"] = 1

data = pd.concat([fake, real], axis=0)
data.to_csv("news.csv", index=False)

print("Dataset combined successfully!")

# ==============================
# INCREMENT 2 – Text Cleaning
# ==============================

import nltk
import re
from nltk.corpus import stopwords

# Run this only first time
# nltk.download('stopwords')
# nltk.download('punkt')

stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

data["text"] = data["text"].apply(clean_text)

print("Text cleaned successfully!")

# ==============================
# INCREMENT 3 – TF-IDF
# ==============================

from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(data["text"])
y = data["label"]

print("Text converted to numerical features!")

# ==============================
# INCREMENT 4 – Model Training
# ==============================

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LogisticRegression()
model.fit(X_train, y_train)

print("Model trained successfully!")

# (Include everything from Increment 4 above)
# Copy full code from Increment 4 until model.fit()

# After model training, add this:

from sklearn.metrics import accuracy_score, classification_report

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy*100:.2f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))