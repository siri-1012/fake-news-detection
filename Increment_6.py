# ==========================================
# FAKE NEWS DETECTION – FINAL CORRECT VERSION
# ==========================================

# 1️⃣ Import Libraries
import pandas as pd
import re
import nltk

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Download NLTK stopwords (Run only first time)
# nltk.download('stopwords')

print("Loading datasets...")

# 2️⃣ Load Dataset
fake = pd.read_csv("fake.csv")
real = pd.read_csv("real.csv")

# Assign labels correctly
fake["label"] = 0   # Fake
real["label"] = 1   # Real

# Combine datasets
data = pd.concat([fake, real], axis=0)

# Shuffle dataset (VERY IMPORTANT)
data = data.sample(frac=1, random_state=42).reset_index(drop=True)

print("Dataset combined and shuffled successfully!")

# 3️⃣ Text Cleaning Function
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

print("Cleaning text...")

data["cleaned_text"] = data["text"].apply(clean_text)

print("Text cleaning completed!")

# 4️⃣ Train-Test Split (Use cleaned_text directly)
X_train, X_test, y_train, y_test = train_test_split(
    data["cleaned_text"],
    data["label"],
    test_size=0.2,
    random_state=42
)

# 5️⃣ Build Complete Pipeline (Vectorizer + Model Together)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=25000,
        ngram_range=(1,2),
        stop_words="english",
        min_df=5
    )),
    ("model", MultinomialNB())
])

print("Training model...")

pipeline.fit(X_train, y_train)

print("Model training completed!")

# 6️⃣ Evaluate Model

print("\nEvaluating model...")

y_pred = pipeline.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:\n")
print(confusion_matrix(y_test, y_pred))

# 7️⃣ Real-Time Prediction System

while True:
    print("\nEnter a news article (type 'exit' to stop):")
    user_input = input()

    if user_input.lower() == "exit":
        print("Exiting program...")
        break

    cleaned_input = clean_text(user_input)

    prediction = pipeline.predict([cleaned_input])[0]
    probability = pipeline.predict_proba([cleaned_input])[0]

    if prediction == 0:
        print("\nPrediction: FAKE News")
        print("Confidence:", round(probability[0] * 100, 2), "%")
    else:
        print("\nPrediction: REAL News")
        print("Confidence:", round(probability[1] * 100, 2), "%")