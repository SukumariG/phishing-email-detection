import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

def preprocess_data():
    # Load dataset
    data = pd.read_csv(r"S:\PROJECT\phishing-email-detection\data\phishing_emails.csv")

    # Remove duplicates and missing values
    data.drop_duplicates(inplace=True)
    data.dropna(inplace=True)

    # Use 'body' column as email text and 'label' as target
    texts = data['body'].values
    labels = data['label'].values

    # Convert text to TF-IDF features
    vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
    features = vectorizer.fit_transform(texts)

    # Ensure models folder exists
    os.makedirs("../models", exist_ok=True)

    # Save the vectorizer for later use
    joblib.dump(vectorizer, '../models/vectorizer.joblib')

    return features, labels

if __name__ == "__main__":
    X, y = preprocess_data()
    print(f"Processed {X.shape[0]} emails with {X.shape[1]} features.")
