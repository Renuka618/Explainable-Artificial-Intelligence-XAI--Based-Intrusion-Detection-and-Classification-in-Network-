import streamlit as st
import pandas as pd
import numpy as np
import joblib
from xgboost import XGBClassifier
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="IDS System Dashboard", page_icon="🛡️", layout="wide")

# Custom CSS for Aesthetics
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
        font-family: 'Inter', sans-serif;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
    }
    .stButton>button:hover {
        background-color: #45a049;
    }
    h1 {
        color: #2b2b2b;
        font-weight: 800;
        text-align: center;
        padding-bottom: 20px;
    }
    h2, h3 {
        color: #4a4a4a;
    }
    .feature-card {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

st.title("🛡️ Intrusion Detection System (IDS) Analyzer")
st.markdown("<p style='text-align: center; color: #666; font-size: 1.1rem;'>Upload network traffic features or simulate a packet to detect potential cyber attacks using advanced Machine Learning.</p>", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    try:
        model = XGBClassifier()
        model.load_model("ids_model.xgb")
        encoders = joblib.load("categorical_encoders.joblib")
        target_encoder = joblib.load("target_encoder.joblib")
        scaler = joblib.load("scaler.joblib")
        feature_names = joblib.load("feature_names.joblib")
        return model, encoders, target_encoder, scaler, feature_names
    except Exception as e:
        return None, None, None, None, None

model, encoders, target_encoder, scaler, feature_names = load_artifacts()

if model is None:
    st.error("Model artifacts not found! Please train the model first by running `train_model.py`.")
    st.stop()

# Layout
col1, col2 = st.columns([1, 2])

with col1:
    st.markdown("<div class='feature-card'>", unsafe_allow_html=True)
    st.header("1. Input Data")
    input_method = st.radio("Choose input method:", ("Manual Entry", "Upload CSV"))
    
    input_data = {}
    if input_method == "Manual Entry":
        with st.expander("📝 Enter Network Packet Details", expanded=True):
            for feature in feature_names:
                if feature in encoders:
                    classes = encoders[feature].classes_
                    input_data[feature] = st.selectbox(f"{feature.replace('_', ' ').title()}", classes)
                else:
                    input_data[feature] = st.number_input(f"{feature.replace('_', ' ').title()}", value=0.0)
            
        predict_btn = st.button("🚀 Analyze Packet")
        df_input = pd.DataFrame([input_data])
    else:
        uploaded_file = st.file_uploader("📂 Upload clean CSV (Match feature names)", type=["csv"])
        if uploaded_file:
            df_input = pd.read_csv(uploaded_file)
            st.success("File uploaded successfully!")
        else:
            df_input = None
        predict_btn = st.button("🚀 Analyze Uploaded Data")
    st.markdown("</div>", unsafe_allow_html=True)

with col2:
    if predict_btn and df_input is not None:
        with st.spinner("Analyzing network traffic..."):
            # Preprocessing
            processed_df = df_input.copy()
            for col, le in encoders.items():
                if col in processed_df.columns:
                    # Handle unknown categories safely
                    processed_df[col] = processed_df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
                    processed_df[col] = le.transform(processed_df[col])
            
            # Ensure order
            processed_df = processed_df[feature_names]
            
            # Scale
            scaled_features = scaler.transform(processed_df)
            
            # Predict
            predictions = model.predict(scaled_features)
            predicted_labels = target_encoder.inverse_transform(predictions)
            
            st.markdown("<div class='feature-card'>", unsafe_allow_html=True)
            st.header("🎯 Prediction Results")
            for i, label in enumerate(predicted_labels):
                if label == 'Normal':
                    st.success(f"**Sample {i+1}:** ✅ {label} Traffic Detected. No malicious activity found.")
                else:
                    st.error(f"**Sample {i+1}:** ⚠️ FATAL! Potential **{label}** Attack Detected.")
                    
            st.markdown("</div>", unsafe_allow_html=True)
            
            # Explanations
            if len(df_input) == 1:
                st.markdown("<div class='feature-card'>", unsafe_allow_html=True)
                st.header("🧠 AI Decision Explanation (SHAP)")
                st.info("The chart below explains which network features influenced this decision.")
                
                explainer = shap.TreeExplainer(model)
                shap_explanation = explainer(scaled_features)
                
                # Get explanation object for the single sample and its predicted class
                exp = shap_explanation[0, :, predictions[0]]
                
                # Attach feature names if they are not present
                exp.feature_names = feature_names
                
                fig, ax = plt.subplots(figsize=(8, 4))
                shap.plots.waterfall(exp, max_display=10, show=False)
                st.pyplot(fig)
                st.markdown("</div>", unsafe_allow_html=True)
    elif predict_btn:
        st.warning("Please provide input data before analyzing.")

st.markdown("""
---
<div style='text-align: center; color: #a0a0a0;'>
Intrusion Detection System powered by XGBoost & SHAP | © 2026 Admin Dashboard
</div>
""", unsafe_allow_html=True)
