# Spam Email Detection

## Description
This project classifies emails as "Spam" or "Not Spam" using machine learning.

## Setup
1. Create virtual environment:
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows

2. Install dependencies:
pip install -r requirements.txt

3. Place dataset `spam.csv` in `data/` folder.

## Run
1. Train model:
python src/train_model.py

2. Predict new emails:
python src/predict.py
