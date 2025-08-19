import re
import string
import pandas as pd
import nltk

# Download stopwords if not available
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    """Lowercase, remove punctuation, numbers, stopwords, and lemmatize"""
    text = text.lower()
    text = re.sub(f"[{string.punctuation}]", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return " ".join(tokens)

if __name__ == "__main__":
    data = pd.read_csv('UpdatedResumeDataSet.csv')
    data['Cleaned_Resume'] = data['Resume'].apply(clean_text)
    data.to_csv('Cleaned_ResumeDataSet.csv', index=False)
    print("✅ Preprocessing completed and saved!")
