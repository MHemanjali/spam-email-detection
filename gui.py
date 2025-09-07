import tkinter as tk
from tkinter import scrolledtext
import joblib
import os

# Paths for model and vectorizer
MODEL_PATH = r'./model/spam_model.pkl'
VECTORIZER_PATH = r'./model/vectorizer.pkl'

# Check if model files exist
if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
    raise FileNotFoundError("Model or vectorizer not found. Please run train_model.py first.")

# Load model and vectorizer
model = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VECTORIZER_PATH)

# Function to predict email
def predict_email():
    text = text_box.get("1.0", tk.END).strip()
    if not text:
        result_label.config(text="Enter a message to predict", fg="black")
        return
    
    # Transform input text
    vec = vectorizer.transform([text])
    
    # Prediction
    pred = model.predict(vec)[0]
    
    # Probability/confidence
    probs = model.predict_proba(vec)[0]  # get probability array for this sample
    pred_class = int(pred)               # convert NumPy type to Python int
    prob = probs[pred_class] * 100       # get probability of predicted class
    
    # Set label text and color
    if pred_class == 1:
        label_text = "Spam"
        color = "red"
    else:
        label_text = "Not Spam"
        color = "green"
    
    # Display result
    result_label.config(text=f"Prediction: {label_text} ({prob:.2f}% confidence)", fg=color)

# GUI setup
root = tk.Tk()
root.title("Spam Email Detection")

# Text box for input
text_box = scrolledtext.ScrolledText(root, width=60, height=10)
text_box.pack(padx=10, pady=10)

# Predict button
predict_btn = tk.Button(root, text="Predict", command=predict_email)
predict_btn.pack(pady=5)

# Result label
result_label = tk.Label(root, text="", font=("Arial", 14))
result_label.pack(pady=10)

# Run GUI
root.mainloop()
