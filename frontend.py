import joblib # Load the joblib library for saving and loading Python objects, such as machine learning models.
import pandas as pd # Load the pandas library for data manipulation and analysis.
import streamlit as st # Load the Streamlit library for building interactive web applications.
from pathlib import Path # Load the Path class from the pathlib library for handling file system paths.

# BASE is a constant that holds the absolute path of the current file (frontend.py) and its parent directory. This is useful for constructing file paths relative to the location of this script, ensuring that file operations work correctly regardless of where the script is executed from.
BASE = Path(__file__).resolve().parent # Get the absolute path of the current file and its parent directory.
# download the model using joblib
model = joblib.load(BASE /"artifacts"/ "model.joblib") # Load the pre-trained machine learning model from a file named "model.joblib" located in the same directory as this script.
# Download the scaler_data = scaler and cols using joblib
scaler_data = joblib.load(BASE /"artifacts"/"scaler.joblib") # Load the pre-trained scaler from a file named "scaler.joblib" located in the same directory as this script.

scaler = scaler_data["scaler"] # Extract the scaler object from the loaded scaler data.
scaler_cols = scaler_data["cols"] # Extract the column names used for scaling from the loaded scaler data.


# Converting categorical variable to numeric values
categories = {
    "Insurance_Plan" : {'Bronze':0, 'Silver':1, 'Gold':2},
    "Region" : {'Northwest':1, 'Southeast':2, 'Northeast':0, 'Southwest':3},
    "BMI_Category" : {'Normal':0, 'Obesity':1, 'Overweight':2, 'Underweight':3},
    "Medical History" : {
    "Diabetes" : 6,
    'High blood pressure' : 6,
    'Heart disease' : 8,
    'Thyroid' : 5,
    'No Disease' : 0,
    'Diabetes & High blood pressure' : 12,
    'High blood pressure & Heart disease': 14,
    'Diabetes & Thyroid' : 11,
    'Diabetes & Heart disease' : 14
    },
    "Gender" : {'Female':0, 'Male':1},
    "Smoking_Status" : {'No Smoking':(0,0), 'Regular':(0,1), 'Occasional':(1,0)},
    "Employment_Status" : {'Salaried':(1,0), 'Self-Employed':(0,1), 'Freelancer':(0,0)},
    
    
}

# Input: Convert category to numeric value ->scale the values -> Output: Numeric value

st.title("Premium prediction for Life Insurance")
# recieve the user data
with st.form("input"):
    age = st.number_input("Age", min_value=18, max_value=100, value=20)
    region = st.selectbox("Region", options=list(categories["Region"].keys()))
    dependets = st.number_input("Number of Dependents", min_value=0, max_value=5, value=0)
    bmi = st.selectbox("BMI Category", options=list(categories["BMI_Category"].keys()))
    income = st.number_input("Income (Lakhs)", min_value=0, value=10)
    history = st.selectbox("Medical History", options=list(categories["Medical History"].keys()))
    plan = st.selectbox("Insurance Plan", options=list(categories["Insurance_Plan"].keys()))
    gender = st.selectbox("Gender", options=list(categories["Gender"].keys()))
    smoking = st.selectbox("Smoking Status", options=list(categories["Smoking_Status"].keys()))
    employment = st.selectbox("Employment Status", options=list(categories["Employment_Status"].keys()))
    submitted = st.form_submit_button("Predict Premium")


# convert the user input into dataframe format such a way that Ml model understand it.
if submitted:
    
    # Convert categorical variables to numeric values using the predefined mapping
    region_num = categories["Region"][region]
    bmi_num = categories["BMI_Category"][bmi]
    history_num = categories["Medical History"][history]
    plan_num = categories["Insurance_Plan"][plan]
    gender_num = categories["Gender"][gender]
    smoking_num = categories["Smoking_Status"][smoking]
    employment_num = categories["Employment_Status"][employment]

    # Create a DataFrame with the user input data
    data_df = pd.DataFrame({
        "Age": [age],
        "Region": [region_num],
        "Number Of Dependants": [dependets],
        "BMI_Category": [bmi_num],
        "Income_Lakhs": [income],
        "Medical History": [history_num],
        "Insurance_Plan": [plan_num],
        "Gender_Male": [gender_num],
        "Smoking_Status_Occasional": [smoking_num[0]],
        "Smoking_Status_Regular": [smoking_num[1]],
        "Employment_Status_Salaried": [employment_num[0]],
        "Employment_Status_Self-Employed": [employment_num[1]]
    })

    # Scale the user input data using the pre-trained scaler
    data_df_scaled = scaler.transform(data_df[scaler_cols])

    # Make a prediction using the pre-trained model
    prediction = model.predict(data_df_scaled)

    # Display the predicted premium to the user
    st.success(f"The predicted annual premium amount is: {prediction[0]:,.2f}")