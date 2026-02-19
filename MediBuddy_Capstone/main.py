import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib

print("\n--- MediBuddy Insurance Capstone Project ---\n")

# Load datasets
personal_df = pd.read_excel("Medibuddy insurance data personal details (1) (2).xlsx")
price_df = pd.read_excel("Medibuddy Insurance Data Price (1) (2).xlsx")

print("Datasets Loaded Successfully!")

# Merge datasets using correct column
df = pd.merge(personal_df, price_df, on="Policy no.")

# Rename charges column
df.rename(columns={"charges in INR": "charges"}, inplace=True)

# Clean data
df = df.dropna().drop_duplicates()

print("\nFirst 5 rows of merged dataset:")
print(df.head())

# ================= Business Analysis =================

print("\nAverage claim by gender:")
print(df.groupby("sex")["charges"].mean())

print("\nAverage claim by region:")
print(df.groupby("region")["charges"].mean())

print("\nAverage claim by smoker:")
print(df.groupby("smoker")["charges"].mean())

print("\nAverage claim by number of children:")
print(df.groupby("children")["charges"].mean())

print("\nOverall average insurance claim:")
print(df["charges"].mean())

# ================= Machine Learning =================

# Encode categorical variables
le = LabelEncoder()
df["sex_encoded"] = le.fit_transform(df["sex"])
df["smoker_encoded"] = le.fit_transform(df["smoker"])
df["region_encoded"] = le.fit_transform(df["region"])

# Features and target
X = df[["age", "bmi", "children", "sex_encoded", "smoker_encoded", "region_encoded"]]
y = df["charges"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Evaluation
print("\n--- Model Performance ---")
print("R2 Score :", r2_score(y_test, y_pred))
print("MAE      :", mean_absolute_error(y_test, y_pred))
print("RMSE     :", np.sqrt(mean_squared_error(y_test, y_pred)))

# Save model
joblib.dump(model, "medibuddy_model.pkl")
print("\nModel saved as medibuddy_model.pkl")

print("\n--- Project Completed Successfully ---")
