import pandas as pd
import numpy as np
import os

np.random.seed(42)
n = 2000

data = {
    "customerID": [f"C{i:05d}" for i in range(n)],
    "gender": np.random.choice(["Male", "Female"], n),
    "SeniorCitizen": np.random.choice([0, 1], n, p=[0.85, 0.15]),
    "Partner": np.random.choice(["Yes", "No"], n),
    "Dependents": np.random.choice(["Yes", "No"], n),
    "tenure": np.random.randint(0, 73, n),
    "PhoneService": np.random.choice(["Yes", "No"], n, p=[0.9, 0.1]),
    "MultipleLines": np.random.choice(["Yes", "No", "No phone service"], n, p=[0.4, 0.4, 0.2]),
    "InternetService": np.random.choice(["DSL", "Fiber optic", "No"], n, p=[0.4, 0.4, 0.2]),
    "OnlineSecurity": np.random.choice(["Yes", "No", "No internet service"], n, p=[0.3, 0.4, 0.3]),
    "OnlineBackup": np.random.choice(["Yes", "No", "No internet service"], n, p=[0.3, 0.4, 0.3]),
    "DeviceProtection": np.random.choice(["Yes", "No", "No internet service"], n, p=[0.3, 0.4, 0.3]),
    "TechSupport": np.random.choice(["Yes", "No", "No internet service"], n, p=[0.3, 0.4, 0.3]),
    "StreamingTV": np.random.choice(["Yes", "No", "No internet service"], n, p=[0.35, 0.35, 0.3]),
    "StreamingMovies": np.random.choice(["Yes", "No", "No internet service"], n, p=[0.35, 0.35, 0.3]),
    "Contract": np.random.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.25, 0.2]),
    "PaperlessBilling": np.random.choice(["Yes", "No"], n),
    "PaymentMethod": np.random.choice([
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ], n),
    "MonthlyCharges": np.round(np.random.uniform(20, 120, n), 2),
}

df = pd.DataFrame(data)

# TotalCharges = tenure * MonthlyCharges + noise, kosongkan beberapa baris sengaja
df["TotalCharges"] = (df["tenure"] * df["MonthlyCharges"] + np.random.normal(0, 5, n)).round(2)
df.loc[df.sample(frac=0.02, random_state=1).index, "TotalCharges"] = np.nan

# Buat target Churn dengan aturan sederhana agar ada pola yang bisa dipelajari model
prob_churn = 0.1
prob_churn += (df["Contract"] == "Month-to-month") * 0.25
prob_churn += (df["tenure"] < 12) * 0.15
prob_churn += (df["MonthlyCharges"] > 80) * 0.12
prob_churn += (df["InternetService"] == "Fiber optic") * 0.1
prob_churn += (df["TechSupport"] == "No") * 0.08
prob_churn += (df["PaymentMethod"] == "Electronic check") * 0.07
prob_churn = np.clip(prob_churn, 0, 1)

df["Churn"] = (np.random.rand(n) < prob_churn).astype(int)
df["Churn"] = df["Churn"].map({0: "No", 1: "Yes"})

os.makedirs("data", exist_ok=True)
df.to_csv("data/telco_churn.csv", index=False)
print(f"Dataset disimpan: data/telco_churn.csv ({df.shape[0]} baris, {df.shape[1]} kolom)")
