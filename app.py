from datetime import datetime
import sqlite3
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Telco Churn Predictor", layout="wide")


# --- 1. CACHE MODEL & ASSETS (Loads once into memory) ---
@st.cache_resource
def load_assets():
  model = joblib.load("optimized_logistic_regression_model.pkl")
  scaler = joblib.load("scaler.pkl")
  feature_columns = joblib.load("feature_columns.pkl")
  median_total_charges = joblib.load("median_total_charges_train.pkl")
  return model, scaler, feature_columns, median_total_charges


try:
  model, scaler, feature_columns, median_total_charges_train = load_assets()
except FileNotFoundError as e:
  st.error(
      f"Missing file: {e}. Ensure all .pkl files are in your GitHub repository"
      " root."
  )
  st.stop()
except Exception as e:
  st.error(f"Error loading model assets: {e}")
  st.stop()


# --- 2. SQLITE RELATIONAL DATABASE SETUP ---
@st.cache_resource
def init_db():
  conn = sqlite3.connect("churn_predictions.db", check_same_thread=False)
  c = conn.cursor()
  c.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            gender TEXT,
            tenure INTEGER,
            contract TEXT,
            monthly_charges REAL,
            churn_probability REAL,
            prediction TEXT
        )
    """)
  conn.commit()
  return conn


conn = init_db()


def save_prediction(
    gender, tenure, contract, monthly_charges, proba, prediction
):
  c = conn.cursor()
  c.execute(
      """
        INSERT INTO predictions (timestamp, gender, tenure, contract, monthly_charges, churn_probability, prediction)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """,
      (
          datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
          gender,
          tenure,
          contract,
          monthly_charges,
          round(proba * 100, 2),
          prediction,
      ),
  )
  conn.commit()


def get_recent_predictions():
  return pd.read_sql_query(
      "SELECT * FROM predictions ORDER BY id DESC LIMIT 10", conn
  )


# --- 3. UI LAYOUT WITH ST.FORM (Prevents lag on every dropdown click) ---
st.title("Customer Churn Prediction")
st.caption(
    "End-to-End ML Classification Pipeline with SQLite Database Logging"
)
st.markdown("---")

categorical_cols_for_api = [
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaymentMethod",
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

with st.form("churn_prediction_form"):
  col1, col2, col3 = st.columns(3)

  with col1:
    st.subheader("Customer Demographics")
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox(
        "Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No"
    )
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (Months)", 0, 72, 12)

  with col2:
    st.subheader("Service Information")
    phone_service = st.selectbox("Phone Service", ["Yes", "No"])
    multiple_lines = st.selectbox(
        "Multiple Lines", ["No phone service", "No", "Yes"]
    )
    internet_service = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )
    online_security = st.selectbox(
        "Online Security", ["No", "Yes", "No internet service"]
    )
    online_backup = st.selectbox(
        "Online Backup", ["No", "Yes", "No internet service"]
    )
    device_protection = st.selectbox(
        "Device Protection", ["No", "Yes", "No internet service"]
    )

  with col3:
    st.subheader("Billing & Contract")
    tech_support = st.selectbox(
        "Tech Support", ["No", "Yes", "No internet service"]
    )
    streaming_tv = st.selectbox(
        "Streaming TV", ["No", "Yes", "No internet service"]
    )
    streaming_movies = st.selectbox(
        "Streaming Movies", ["No", "Yes", "No internet service"]
    )
    contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )
    monthly_charges = st.number_input(
        "Monthly Charges ($)", min_value=0.0, max_value=200.0, value=50.0, step=0.1
    )
    total_charges = st.number_input(
        "Total Charges ($)", min_value=0.0, max_value=9000.0, value=600.0, step=0.1
    )

  st.markdown("---")
  submitted = st.form_submit_button("Predict Churn", type="primary")

# --- 4. PREDICTION & PREPROCESSING ---
if submitted:
  input_data = {
      "gender": gender,
      "SeniorCitizen": senior_citizen,
      "Partner": partner,
      "Dependents": dependents,
      "tenure": tenure,
      "PhoneService": phone_service,
      "MultipleLines": multiple_lines,
      "InternetService": internet_service,
      "OnlineSecurity": online_security,
      "OnlineBackup": online_backup,
      "DeviceProtection": device_protection,
      "TechSupport": tech_support,
      "StreamingTV": streaming_tv,
      "StreamingMovies": streaming_movies,
      "Contract": contract,
      "PaperlessBilling": paperless_billing,
      "PaymentMethod": payment_method,
      "MonthlyCharges": monthly_charges,
      "TotalCharges": total_charges,
  }
  input_df = pd.DataFrame([input_data])

  # Clean numeric field safely
  input_df["TotalCharges"] = pd.to_numeric(
      input_df["TotalCharges"], errors="coerce"
  ).fillna(median_total_charges_train)

  # Map binary columns
  binary_cols_map = [
      "gender",
      "Partner",
      "Dependents",
      "PhoneService",
      "PaperlessBilling",
  ]
  for col in binary_cols_map:
    input_df[col] = input_df[col].map(
        {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    )

  # Normalize service values
  service_cols = [
      "OnlineSecurity",
      "OnlineBackup",
      "DeviceProtection",
      "TechSupport",
      "StreamingTV",
      "StreamingMovies",
  ]
  for col in service_cols:
    input_df[col] = input_df[col].replace("No internet service", "No")
  input_df["MultipleLines"] = input_df["MultipleLines"].replace(
      "No phone service", "No"
  )

  # One-hot encode and align exact columns
  cols_to_encode = [
      col for col in categorical_cols_for_api if col in input_df.columns
  ]
  input_df_processed = pd.get_dummies(
      input_df, columns=cols_to_encode, drop_first=True
  )
  final_input = input_df_processed.reindex(
      columns=feature_columns, fill_value=0
  )

  # Scale and predict
  final_input_scaled = scaler.transform(final_input)
  churn_proba = float(model.predict_proba(final_input_scaled)[:, 1][0])
  churn_prediction = "Yes" if churn_proba >= 0.5 else "No"

  # Save to SQLite database
  save_prediction(
      gender, tenure, contract, monthly_charges, churn_proba, churn_prediction
  )

  # Display Result
  st.subheader("Prediction Result")
  if churn_prediction == "Yes":
    st.error(
        f"**Customer is predicted to CHURN!** (Probability: {churn_proba:.2%})"
    )
    st.warning(
        "Recommended Action: Offer targeted retention promotions or"
        " personalized support."
    )
  else:
    st.success(
        "**Customer is predicted to NOT CHURN.** (Probability:"
        f" {churn_proba:.2%})"
    )
    st.info("Recommended Action: Maintain current service quality.")

# --- 5. DISPLAY LIVE SQL LOGS ---
st.markdown("---")
st.subheader("Recent Predictions Log (SQLite Database)")
recent_df = get_recent_predictions()
if not recent_df.empty:
  st.dataframe(recent_df, use_container_width=True)
else:
  st.write("No predictions logged yet. Click **Predict Churn** above to test.")
