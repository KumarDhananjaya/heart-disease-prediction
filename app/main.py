# app/main.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Load trained model
from .model import model

# Define request schema
class PatientData(BaseModel):
    age: int
    sex: int
    cp: int
    trestbps: int
    chol: int
    fbs: int
    restecg: int
    thalach: int
    exang: int
    oldpeak: float
    slope: int
    ca: int
    thal: int

app = FastAPI()

@app.get("/")
def home():
    return {"message": "Heart Disease Risk Prediction API"}

@app.post("/predict")
def predict(data: PatientData):
    features = np.array([[data.age, data.sex, data.cp, data.trestbps, data.chol,
                          data.fbs, data.restecg, data.thalach, data.exang,
                          data.oldpeak, data.slope, data.ca, data.thal]])
    
    pred = model.predict_proba(features)[0][1]  # probability of heart disease
    
    if pred < 0.33:
        risk = "Low"
    elif pred < 0.66:
        risk = "Medium"
    else:
        risk = "High"
    
    return {"risk_level": risk, "probability": float(pred)}
