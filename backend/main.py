from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

# Load the trained model
model = joblib.load('../model/loan_model.pkl')

app = FastAPI(title="Loan Eligibility Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

class LoanData(BaseModel):
    Gender: int
    Married: int
    Dependents: int
    Education: int
    Self_Employed: int
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float
    Credit_History: int
    Property_Area: int

@app.get("/")
def home():
    return {"message": "Loan Eligibility API is running ✅"}

@app.post("/predict")
def predict(data: LoanData):
    features = np.array([[
        data.Gender, data.Married, data.Dependents,
        data.Education, data.Self_Employed,
        data.ApplicantIncome, data.CoapplicantIncome,
        data.LoanAmount, data.Loan_Amount_Term,
        data.Credit_History, data.Property_Area
    ]])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    return {
        "eligible": bool(prediction),
        "confidence": round(float(probability) * 100, 2),
        "result": "✅ Loan APPROVED" if prediction == 1 else "❌ Loan REJECTED"
    }