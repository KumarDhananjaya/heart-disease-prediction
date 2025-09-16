# app/model.py
import joblib
import os

# Path to the saved model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "heart_model.pkl")

# Try to load model
try:
    model = joblib.load(MODEL_PATH)
    print("✅ Model loaded successfully")
except FileNotFoundError:
    model = None
    print("⚠️ Model file not found. Please run train.py first to generate heart_model.pkl")
except Exception as e:
    model = None
    print(f"⚠️ Error loading model: {e}")
