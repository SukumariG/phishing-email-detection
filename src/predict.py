import joblib
import sys

def predict_email(email_text):
    # Load vectorizer and model
    vectorizer = joblib.load('../models/vectorizer.joblib')
    model = joblib.load('../models/phishing_model.joblib')
    
    # Convert email text to features
    features = vectorizer.transform([email_text])
    
    # Predict label
    prediction = model.predict(features)[0]
    
    return "Phishing" if prediction == 1 else "Legitimate"

if __name__ == "__main__":
    if len(sys.argv) > 1:
        email_text = " ".join(sys.argv[1:])  # Take text from command line
    else:
        email_text = "Your account has been compromised. Click here to reset your password."
    
    result = predict_email(email_text)
    print(f"Prediction: {result}")
