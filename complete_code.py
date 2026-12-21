# ==========================================
# FAKE NEWS DETECTION - STREAMLIT WEB APP
# ==========================================

import streamlit as st
import pandas as pd
import re
import nltk
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Download stopwords (first time only)
# nltk.download('stopwords')

# ----------------------------
# PAGE CONFIG
# ----------------------------
st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

st.title("📰 Fake News Detection using AI")
st.markdown("### Detect whether a news article is REAL or FAKE")

# ----------------------------
# LOAD DATA
# ----------------------------
@st.cache_data
def load_data():
    fake = pd.read_csv("fake.csv")
    real = pd.read_csv("real.csv")

    fake["label"] = 0
    real["label"] = 1

    data = pd.concat([fake, real], axis=0)
    data = data.sample(frac=1, random_state=42).reset_index(drop=True)

    return data

data = load_data()

# ----------------------------
# TEXT CLEANING
# ----------------------------
stop_words = set(stopwords.words("english"))

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [word for word in words if word not in stop_words]
    return " ".join(words)

# ----------------------------
# TRAIN MODEL (Pipeline)
# ----------------------------
@st.cache_resource
def train_model(data):
    data["cleaned_text"] = data["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        data["cleaned_text"],
        data["label"],
        test_size=0.2,
        random_state=42
    )

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=15000,
            ngram_range=(1,2),
            stop_words="english",
            min_df=5
        )),
        ("model", MultinomialNB())
    ])

    pipeline.fit(X_train, y_train)

    return pipeline

model = train_model(data)

st.success("✅ Model Loaded Successfully!")

# ----------------------------
# USER INPUT
# ----------------------------
user_input = st.text_area("Enter News Article Below:")

if st.button("Predict"):

    if user_input.strip() == "":
        st.warning("Please enter some news text.")
    else:
        cleaned_input = clean_text(user_input)

        prediction = model.predict([cleaned_input])[0]
        probability = model.predict_proba([cleaned_input])[0]

        st.markdown("---")

        if prediction == 0:
            st.error("🚨 Prediction: FAKE News")
            confidence = probability[0] * 100
        else:
            st.success("✅ Prediction: REAL News")
            confidence = probability[1] * 100

        st.write(f"### Confidence: {confidence:.2f}%")

        # ----------------------------
        # Probability Visualization
        # ----------------------------
        labels = ["Fake", "Real"]
        values = probability

        fig, ax = plt.subplots()
        ax.bar(labels, values, color=["red", "green"])
        ax.set_ylabel("Probability")
        ax.set_title("Prediction Confidence")

        st.pyplot(fig)

st.markdown("---")
st.markdown("Developed using Machine Learning (TF-IDF + Naive Bayes)")