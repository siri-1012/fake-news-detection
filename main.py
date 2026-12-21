import pandas as pd
import nltk
import string
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer

print("Loading datasets...")

# Use EXACT file names from folder
fake = pd.read_csv("fake.csv")
real = pd.read_csv("real.csv")

print("Files loaded successfully!")

# Add labels
fake["label"] = 0
real["label"] = 1

# Combine
data = pd.concat([fake, real], axis=0)

print("Files combined successfully!")
print("Total rows:",data.shape[0])

# Save new file
data.to_csv("news.csv", index=False)

print("news.csv created successfully!")
#increment-2
stop_words = set(stopwords.words("english"))

def clean_text(text):
    # Convert to lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Remove stopwords
    words = text.split()
    words = [word for word in words if word not in stop_words]
    
    return " ".join(words)

print("\nCleaning text data...")

# Apply cleaning to 'text' column
data["cleaned_text"] = data["text"].apply(clean_text)

print("Text cleaning completed!")

# Show sample before and after cleaning
print("\nSample BEFORE cleaning:")
print(data["text"].iloc[0])

print("\nSample AFTER cleaning:")
print("\n",data["cleaned_text"].iloc[0])

#increment-3
print("\nConverting text into numerical features using TF-IDF...")

# Initialize TF-IDF
vectorizer = TfidfVectorizer(max_features=5000)

# Convert cleaned text to numerical form
X = vectorizer.fit_transform(data["cleaned_text"])

# Labels
y = data["label"]

print("Feature extraction completed!")
print("Shape of feature matrix:", X.shape)