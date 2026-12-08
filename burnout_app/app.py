import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os

# Set page configuration
st.set_page_config(page_title="Employee Burnout Predictor", layout="centered")

# Load the saved scaler and model
@st.cache_resource
def load_artifacts():
    # Modify these paths if your files are stored elsewhere'
    base_dir = os.path.dirname(os.path.abspath(__file__))

    scaler_path = os.path.join(base_dir, "models", "scaler.pkl")
    model_path = os.path.join(base_dir, "models", "model.pkl")
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    return scaler, model

try:
    scaler, model = load_artifacts()
    artifacts_loaded = True
except Exception as e:
    st.error(f"Error loading model artifacts: {e}")
    artifacts_loaded = False

# App Header
st.title("🔥 Employee Burnout Rate Predictor")
st.write("Enter the employee's details below to estimate their Burn Rate (0.00 to 1.00).")

if artifacts_loaded:
    # Create Input Form
    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            company_type = st.selectbox("Company Type", ["Service", "Product"])
            wfh = st.selectbox("WFH Setup Available", ["No", "Yes"])
            
        with col2:
            designation = st.slider("Designation (0-5 Level)", min_value=0, max_value=5, value=2, step=1)
            resource_allocation = st.slider("Resource Allocation (1-10 hours/tasks)", min_value=1.0, max_value=10.0, value=4.0, step=0.5)
            mental_fatigue = st.slider("Mental Fatigue Score (0-10)", min_value=0.0, max_value=10.0, value=5.0, step=0.1)
            
        submit_button = st.form_submit_button("Predict Burn Rate")

    if submit_button:
        # Preprocess Input
        df_new = pd.DataFrame([{
            'Designation': designation,
            'Resource Allocation': resource_allocation,
            'Mental Fatigue Score': mental_fatigue
        }])
        
        # Match one-hot encoded features from training
        df_new['Company Type_Service'] = 1 if company_type == 'Service' else 0
        df_new['WFH Setup Available_Yes'] = 1 if wfh == 'Yes' else 0
        df_new['Gender_Male'] = 1 if gender == 'Male' else 0
        
        # Reorder columns to match exactly with training features
        features_order = ['Designation', 'Resource Allocation', 'Mental Fatigue Score', 
                          'Company Type_Service', 'WFH Setup Available_Yes', 'Gender_Male']
        df_features = df_new[features_order]
        
        # Transform using the loaded scaler
        scaled_features = pd.DataFrame(scaler.transform(df_features), columns=features_order)
        
        # Predict and bound result
        prediction = model.predict(scaled_features)[0]
        predicted_burn_rate = np.clip(prediction, 0.0, 1.0)
        
        # Display Results
        st.subheader("Prediction Result")
        percentage = predicted_burn_rate * 100
        
        if predicted_burn_rate < 0.3:
            st.success(f"Predicted Burn Rate: **{predicted_burn_rate:.2f} ({percentage:.1f}%)** - Low Risk of Burnout.")
        elif predicted_burn_rate < 0.6:
            st.warning(f"Predicted Burn Rate: **{predicted_burn_rate:.2f} ({percentage:.1f}%)** - Moderate Risk. Monitor workload.")
        else:
            st.error(f"Predicted Burn Rate: **{predicted_burn_rate:.2f} ({percentage:.1f}%)** - High Risk! Intervention recommended.")
