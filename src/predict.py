import joblib
import os

# Load model and vectorizer
model_path = r'./model/spam_model.pkl'
vectorizer_path = r'./model/vectorizer.pkl'

if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
    raise FileNotFoundError("Model or vectorizer not found. Please run train_model.py first.")

model = joblib.load(model_path)
vectorizer = joblib.load(vectorizer_path)

def predict_email(text):
    vec = vectorizer.transform([text])
    pred = model.predict(vec)
    return "Spam" if pred[0] == 1 else "Not Spam"

if __name__ == "__main__":
    while True:
        email = input("Enter email text (or type 'exit' to quit): ")
        if email.lower() == 'exit':
            break
        print("Prediction:", predict_email(email))
