import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

# Paths
DATA_PATH = r'./data/spam.csv'              # Your 5575-row CSV
MODEL_PATH = r'./model/spam_model.pkl'
VECTORIZER_PATH = r'./model/vectorizer.pkl'

# Ensure model folder exists
os.makedirs('./model', exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH, encoding='latin-1')  # For older CSVs

# Check columns in case extra columns exist
df = df[['v1', 'v2']]  # Keep only label and message
df.columns = ['label', 'message']  # Rename for consistency

# Convert label to numeric (Spam=1, Not Spam=0)
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Drop missing values just in case
df = df.dropna(subset=['message', 'label'])

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    df['message'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

# TF-IDF vectorizer with unigrams, bigrams, trigrams
vectorizer = TfidfVectorizer(ngram_range=(1,3), stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Train Logistic Regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# Evaluate
y_pred = model.predict(X_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save model and vectorizer
joblib.dump(model, MODEL_PATH)
joblib.dump(vectorizer, VECTORIZER_PATH)
print("Model and vectorizer saved in 'model' folder.")
