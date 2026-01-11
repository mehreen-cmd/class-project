import streamlit as st
import pandas as pd
import joblib

# 1️⃣ Load the saved model, scaler, and PCA
model = joblib.load("best_model_svm.pkl")
scaler = joblib.load("scaler.pkl")
pca = joblib.load("pca.pkl")

# 2️⃣ Streamlit App Title
st.title("🩺 Diabetes Prediction App")
st.write("Enter patient medical details below to predict whether they are Diabetic or Non-Diabetic.")

# 3️⃣ User Inputs
pregnancies = st.number_input("Pregnancies", min_value=0, max_value=20, value=0)
glucose = st.number_input("Glucose", min_value=0.0, max_value=300.0, value=120.0)
blood_pressure = st.number_input("Blood Pressure", min_value=0.0, max_value=200.0, value=70.0)
skin_thickness = st.number_input("Skin Thickness", min_value=0.0, max_value=100.0, value=20.0)
insulin = st.number_input("Insulin", min_value=0.0, max_value=900.0, value=79.0)
bmi = st.number_input("BMI", min_value=0.0, max_value=70.0, value=25.0)
dpf = st.number_input("Diabetes Pedigree Function", min_value=0.0, max_value=3.0, value=0.5)
age = st.number_input("Age", min_value=1, max_value=120, value=33)

# 4️⃣ Prepare Input DataFrame
input_data = pd.DataFrame(
    [[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]],
    columns=["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
             "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"]
)

# 5️⃣ Scale and Apply PCA
input_scaled = scaler.transform(input_data)
input_pca = pca.transform(input_scaled)

# 6️⃣ Prediction
if st.button("Predict"):
    prediction = model.predict(input_pca)[0]
    
    # Display result clearly
    if prediction == 1:
        st.error("❌ Prediction: The patient is **Diabetic**", icon="⚠️")
    else:
        st.success("✅ Prediction: The patient is **Non-Diabetic**", icon="✅")
    
    # Show raw predicted class for clarity
    st.markdown(f"**Predicted class (0 = Non-Diabetic, 1 = Diabetic): {prediction}**")
