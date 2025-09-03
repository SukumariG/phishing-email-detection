📧 Phishing Email Detection

Detect phishing emails using **Machine Learning** (TF-IDF + Random Forest).  
This project shows how to preprocess email data, train a model, and predict whether an email is **Phishing** or **Legitimate**


## 📂 Project Structure

phishing-email-detection/
│
├── data/
│ └── phishing_emails.csv # Dataset (sender, receiver, subject, body, label, urls)
│
├── models/
│ ├── phishing_model.joblib # Trained model
│ └── vectorizer.joblib # TF-IDF vectorizer
│
├── src/
│ ├── data_preprocessing.py # Data cleaning + feature extraction
│ ├── train_model.py # Train and save model
│ └── predict.py # Predict phishing/legit emails
│
├── images/ # Screenshots for README
├── requirements.txt # Project dependencies
└── README.md



