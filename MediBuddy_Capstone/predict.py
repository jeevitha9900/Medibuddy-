import joblib
import numpy as np

# Load the saved model
model = joblib.load("medibuddy_model.pkl")

print("Model loaded successfully!")

# Example input (change values as per your dataset)
# Example: age, bmi, children, smoker, region etc.
sample_input = np.array([[25, 30.5, 2, 1, 0, 1]])  

prediction = model.predict(sample_input)

print("Predicted Insurance Cost:", prediction[0])
