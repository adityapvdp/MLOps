import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download
import joblib

# Download the model from the Model Hub
model_path = hf_hub_download(repo_id="adityapvdp/tourism-package-prediction-model", filename="best_prediction_model_v1.joblib")

# Load the model
model = joblib.load(model_path)

# Streamlit UI for Travel Package Purchase Prediction
st.title("Travel Package Purchase Prediction App")
st.write("The Travel Package Purchase Prediction App is an internal tool for travel staff that predicts whether a customer is likely to purchase a package based on their details and interaction history.")
st.write("Kindly enter the customer details to check whether they are likely to purchase the package.")

# Collect user input
Age = st.number_input("Age (age of the customer)", min_value=18, max_value=100, value=30)
TypeofContact = st.selectbox("Type of Contact (method of contact)", ["Company Invited", "Self Inquiry"])
CityTier = st.number_input("City Tier (Tier 1 > Tier 2 > Tier 3)", min_value=1, max_value=3, value=1)
Occupation = st.selectbox("Occupation (customer's occupation)", ["Salaried", "Freelancer", "Small Business", "Large Business", "Government", "Other"])
Gender = st.selectbox("Gender", ["Male", "Female"])
NumberOfPersonVisiting = st.number_input("Number of Persons Visiting (total people accompanying customer)", min_value=1, value=2)
PreferredPropertyStar = st.number_input("Preferred Property Star (preferred hotel rating)", min_value=1, max_value=5, value=3)
MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
NumberOfTrips = st.number_input("Number of Trips (average annual trips)", min_value=0, value=1)
Passport = st.selectbox("Passport (valid passport?)", ["Yes", "No"])
OwnCar = st.selectbox("Own Car (owns a car?)", ["Yes", "No"])
NumberOfChildrenVisiting = st.number_input("Number of Children Visiting (below age 5)", min_value=0, value=0)
Designation = st.selectbox("Designation (customer's designation)", ["Executive", "Manager", "Senior Manager", "VP", "Other"])
MonthlyIncome = st.number_input("Monthly Income (gross monthly income)", min_value=0.0, value=50000.0)

# Customer Interaction Data
PitchSatisfactionScore = st.number_input("Pitch Satisfaction Score (satisfaction with the sales pitch)", min_value=1, max_value=5, value=3)
ProductPitched = st.selectbox("Product Pitched (type of product pitched)", ["Basic", "Standard", "Deluxe", "Super Deluxe", "Other"])
NumberOfFollowups = st.number_input("Number of Followups (total follow-ups after pitch)", min_value=0, value=1)
DurationOfPitch = st.number_input("Duration of Pitch (pitch duration in minutes)", min_value=0, value=10)

# Convert categorical inputs to match model training
input_data = pd.DataFrame([{
    'Age': Age,
    'TypeofContact': TypeofContact,
    'CityTier': CityTier,
    'Occupation': Occupation,
    'Gender': Gender,
    'NumberOfPersonVisiting': NumberOfPersonVisiting,
    'PreferredPropertyStar': PreferredPropertyStar,
    'MaritalStatus': MaritalStatus,
    'NumberOfTrips': NumberOfTrips,
    'Passport': 1 if Passport == "Yes" else 0,
    'OwnCar': 1 if OwnCar == "Yes" else 0,
    'NumberOfChildrenVisiting': NumberOfChildrenVisiting,
    'Designation': Designation,
    'MonthlyIncome': MonthlyIncome,
    'PitchSatisfactionScore': PitchSatisfactionScore,
    'ProductPitched': ProductPitched,
    'NumberOfFollowups': NumberOfFollowups,
    'DurationOfPitch': DurationOfPitch
}])

# Set the classification threshold
classification_threshold = 0.45

# Predict button
if st.button("Predict"):
    prediction_proba = model.predict_proba(input_data)[0, 1]
    prediction = (prediction_proba >= classification_threshold).astype(int)
    result = "purchase the travel package" if prediction == 1 else "not purchase the travel package"
    st.write(f"Based on the information provided, the customer is likely to {result}.")
