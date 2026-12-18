from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st


# =============================================================================
# 1. APP CONFIGURATION AND PROJECT PATHS
# =============================================================================
st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide",
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

CHURN_BUNDLE_PATH = MODELS_DIR / "churn_model_bundle.pkl"
SEGMENT_BUNDLE_PATH = MODELS_DIR / "customer_segmentation_bundle.pkl"
SCORED_DATA_PATH = REPORTS_DIR / "customer_churn_scored.csv"
SEGMENT_REPORT_PATH = REPORTS_DIR / "customer_segment_report.csv"

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
OLLAMA_MODEL = "qwen2.5:1.5b-instruct"
OLLAMA_TIMEOUT_SECONDS = 180

FEATURE_COLUMNS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

DEFAULT_SEGMENT_NAMES = {
    0: "New_Low_Charge",
    1: "Established_High_Charge",
    2: "Short_Tenure_High_Charge",
    3: "Established_Low_Charge",
}


# =============================================================================
# 2. LOAD MODEL BUNDLES AND REPORT DATA
# =============================================================================
@st.cache_resource
def load_model_bundles():
    missing = [
        str(path)
        for path in (CHURN_BUNDLE_PATH, SEGMENT_BUNDLE_PATH)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s):\n" + "\n".join(missing)
        )

    churn_bundle = joblib.load(CHURN_BUNDLE_PATH)
    segment_bundle = joblib.load(SEGMENT_BUNDLE_PATH)

    if not isinstance(churn_bundle, dict) or "model" not in churn_bundle:
        raise ValueError(
            "churn_model_bundle.pkl must be a dictionary containing a 'model' entry."
        )
    if not isinstance(segment_bundle, dict):
        raise ValueError("customer_segmentation_bundle.pkl must contain a dictionary.")

    required_segment_items = {"scaler", "kmeans_model"}
    missing_segment_items = required_segment_items.difference(segment_bundle)
    if missing_segment_items:
        raise ValueError(
            "Segmentation bundle is missing: "
            + ", ".join(sorted(missing_segment_items))
        )

    return churn_bundle, segment_bundle


@st.cache_data

def load_customer_report():
    if not SCORED_DATA_PATH.is_file():
        raise FileNotFoundError(f"Missing customer report: {SCORED_DATA_PATH}")

    data = pd.read_csv(SCORED_DATA_PATH)
    if data.empty:
        raise ValueError("customer_churn_scored.csv contains no customer records.")
    return data


@st.cache_data

def load_segment_report():
    if not SEGMENT_REPORT_PATH.is_file():
        return pd.DataFrame()
    return pd.read_csv(SEGMENT_REPORT_PATH)


# =============================================================================
# 3. DATA PREPARATION AND SAFE FALLBACKS
# =============================================================================
def get_risk_details(probability: float, threshold: float, segment_name: str):
    """Create transparent rule-based risk bands and recommendations."""
    if probability >= 0.65:
        risk_level = "High"
        priority = "Critical" if segment_name == "Short_Tenure_High_Charge" else "High"
        recommendation = (
            "Prioritise customer outreach. Review service experience, support history, "
            "contract options and whether a suitable plan better meets the customer's needs."
        )
    elif probability >= threshold:
        risk_level = "Medium"
        priority = "Medium"
        recommendation = (
            "Monitor customer engagement and review service satisfaction. "
            "Consider a relevant service improvement or a support-team check-in."
        )
    else:
        risk_level = "Low"
        priority = "Low"
        recommendation = (
            "Continue normal customer engagement and maintain service quality."
        )

    if segment_name == "New_Low_Charge" and risk_level != "Low":
        recommendation += " Provide clear onboarding guidance and help the customer use key services."
    elif segment_name == "Established_High_Charge" and risk_level != "Low":
        recommendation += " Reinforce the value of the services included in the customer's plan."
    elif segment_name == "Established_Low_Charge" and risk_level != "Low":
        recommendation += " Focus on consistent service quality and customer satisfaction."
    elif segment_name == "Short_Tenure_High_Charge" and risk_level != "Low":
        recommendation += " Review plan affordability and whether the included services match customer needs."

    return risk_level, priority, recommendation


def enrich_customer_data(data, churn_bundle, segment_bundle):
    """Ensure all columns used by dashboard pages exist.

    Older CSV exports may not contain the prediction/segment columns. In that
    case, regenerate them from the saved models instead of failing with KeyError.
    """
    data = data.copy()
    churn_model = churn_bundle["model"]
    threshold = float(churn_bundle.get("threshold", 0.35))
    positive_class = churn_bundle.get("positive_class", "Yes")

    # Check the source columns needed for prediction and segmentation.
    missing_features = [column for column in FEATURE_COLUMNS if column not in data.columns]
    if missing_features:
        raise ValueError(
            "Customer report is missing model input columns: "
            + ", ".join(missing_features)
        )

    if "customerID" not in data.columns:
        data["customerID"] = [f"CUSTOMER_{i + 1:05d}" for i in range(len(data))]
    if "Churn" not in data.columns:
        data["Churn"] = "Unknown"

    # Convert numeric model inputs to numeric types.
    numeric_inputs = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    for column in numeric_inputs:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data[numeric_inputs].isna().any().any():
        bad_columns = data[numeric_inputs].columns[data[numeric_inputs].isna().any()].tolist()
        raise ValueError(
            "Numeric customer fields contain missing or invalid values: "
            + ", ".join(bad_columns)
        )

    # Recalculate probabilities if the report has no probability column.
    if "Churn_Probability" not in data.columns:
        probabilities = churn_model.predict_proba(data[FEATURE_COLUMNS])
        class_labels = list(churn_model.classes_)
        if positive_class not in class_labels:
            raise ValueError(f"Positive class '{positive_class}' is not in model classes {class_labels}.")
        positive_index = class_labels.index(positive_class)
        data["Churn_Probability"] = probabilities[:, positive_index]

    data["Churn_Probability"] = pd.to_numeric(
        data["Churn_Probability"], errors="coerce"
    ).clip(0, 1)
    if data["Churn_Probability"].isna().any():
        raise ValueError("Churn_Probability contains missing or invalid values.")

    # Always derive prediction from the saved model probability and threshold.
    data["Predicted_Churn"] = np.where(
        data["Churn_Probability"] >= threshold, positive_class, "No"
    )

    # Recreate cluster assignments if older scored data does not contain them.
    segment_scaler = segment_bundle["scaler"]
    kmeans_model = segment_bundle["kmeans_model"]
    segment_names = segment_bundle.get("segment_names", DEFAULT_SEGMENT_NAMES)
    segment_names = {int(key): value for key, value in segment_names.items()}

    if "Customer_Segment" not in data.columns:
        segment_input = data[["tenure", "MonthlyCharges"]]
        scaled = segment_scaler.transform(segment_input)
        data["Customer_Segment"] = kmeans_model.predict(scaled)

    data["Customer_Segment"] = pd.to_numeric(
        data["Customer_Segment"], errors="coerce"
    ).astype("Int64")
    data["Segment_Name"] = data["Customer_Segment"].map(segment_names)
    data["Segment_Name"] = data["Segment_Name"].fillna(
        data["Customer_Segment"].apply(lambda value: f"Segment_{value}")
    )

    # Always derive risk, priority and recommendation consistently.
    risk_results = data.apply(
        lambda row: get_risk_details(
            float(row["Churn_Probability"]), threshold, str(row["Segment_Name"])
        ),
        axis=1,
    )
    data["Risk_Level"] = [result[0] for result in risk_results]
    data["Priority"] = [result[1] for result in risk_results]
    data["Business_Recommendation"] = [result[2] for result in risk_results]

    return data, threshold, positive_class, segment_scaler, kmeans_model, segment_names


def format_percent(value):
    return f"{value:.1f}%"


def show_model_driver_chart(churn_model):
    """Display logistic-regression coefficients when the pipeline supports them."""
    try:
        preprocessor = churn_model.named_steps["preprocessor"]
        classifier = churn_model.named_steps["model"]
        feature_names = preprocessor.get_feature_names_out()
        coefficients = classifier.coef_[0]

        drivers = pd.DataFrame(
            {"Feature": feature_names, "Coefficient": coefficients}
        )
        drivers["Absolute_Importance"] = drivers["Coefficient"].abs()
        drivers = drivers.nlargest(12, "Absolute_Importance")
        drivers = drivers.sort_values("Coefficient")

        fig = px.bar(
            drivers,
            x="Coefficient",
            y="Feature",
            orientation="h",
            title="Largest Logistic Regression Coefficients",
            labels={"Coefficient": "Model coefficient", "Feature": "Feature"},
        )
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Coefficients represent conditional associations in this fitted model; "
            "they do not establish that a feature causes churn."
        )
    except Exception as exc:
        st.info(f"Feature-coefficient chart is unavailable for this model: {exc}")


# =============================================================================
# 3A. LOCAL GENERATIVE AI HELPERS (OLLAMA)
# =============================================================================
def build_ai_business_context(data, churn_model, threshold):

    known_actual = data[
        data["Churn"].isin(["Yes", "No"])
    ].copy()

    total_customers = len(data)

    historical_churn_rate = (
        known_actual["Churn"].eq("Yes").mean() * 100
        if not known_actual.empty else 0
    )

    predicted_churn_rate = (
        data["Predicted_Churn"].eq("Yes").mean() * 100
    )

    # Calculate segment statistics from actual data
    segment_summary = (
        known_actual.groupby("Segment_Name", as_index=False)
        .agg(
            customers=("customerID", "count"),
            average_tenure=("tenure", "mean"),
            average_monthly_charges=("MonthlyCharges", "mean"),
            historical_churn_rate=(
                "Churn",
                lambda x: x.eq("Yes").mean() * 100
            )
        )
        .round(2)
        .sort_values(
            "historical_churn_rate",
            ascending=False
        )
    )

    # Calculate the highest historical churn segment
    if not segment_summary.empty:

        top_segment = segment_summary.iloc[0]

        highest_churn_fact = (
            f"{top_segment['Segment_Name']} has the "
            f"highest historical churn rate of "
            f"{top_segment['historical_churn_rate']:.2f}%."
        )

    else:
        highest_churn_fact = "Historical segment data unavailable."

    risk_counts = data["Risk_Level"].value_counts().to_dict()

    # Extract strongest model coefficients
    driver_text = "Model coefficients unavailable."

    try:
        preprocessor = churn_model.named_steps["preprocessor"]
        classifier = churn_model.named_steps["model"]

        names = preprocessor.get_feature_names_out()
        coefficients = classifier.coef_[0]

        drivers = pd.DataFrame({
            "Feature": names,
            "Coefficient": coefficients
        })

        drivers["Absolute_Importance"] = (
            drivers["Coefficient"].abs()
        )

        drivers = drivers.nlargest(
            8,
            "Absolute_Importance"
        )

        driver_text = drivers.round(3).to_string(index=False)

    except Exception:
        pass

    return f"""
CUSTOMER CHURN ANALYTICS PROJECT

Total customers: {total_customers}

Historical churn rate: {historical_churn_rate:.2f}%

Predicted churn rate: {predicted_churn_rate:.2f}%

Model threshold: {threshold:.2f}

VERIFIED HIGHEST HISTORICAL CHURN SEGMENT:
{highest_churn_fact}

IMPORTANT:
The above segment and percentage are calculated directly
using Pandas from the observed dataset.

Never replace this result with another segment.
Do not confuse historical churn with predicted churn.

COMPLETE SEGMENT STATISTICS:
{segment_summary.to_string(index=False)}

RISK COUNTS:
{risk_counts}

MODEL FEATURE COEFFICIENTS:
{driver_text}

BUSINESS RULES:
1. Use verified metrics when answering numerical questions.
2. Never invent customer statistics.
3. Distinguish historical data from predictions.
4. Model coefficients do not prove causation.
5. Give practical business recommendations.
6. Explain when information is unavailable.
""".strip()


def ask_local_ollama(question, business_context, history=None):
    """Call the local Ollama chat endpoint using the configured local model."""
    system_prompt = (
        "You are a careful Business Intelligence Assistant for a customer churn "
        "analytics portfolio project. Use only the supplied project context for "
        "project-specific facts. Do not invent numbers, customer records, or model "
        "results. Distinguish historical observations from model predictions. "
        "Explain that correlations and model coefficients do not prove causation. "
        "Give practical, ethical, non-discriminatory business recommendations. "
        "If the context does not contain an answer, say what information is missing. "
        "Keep the answer clear and structured."
    )

    messages = [{"role": "system", "content": system_prompt}]
    for item in (history or [])[-6:]:
        if item.get("role") in {"user", "assistant"}:
            messages.append({
                "role": item["role"],
                "content": str(item.get("content", ""))[:4000],
            })

    user_prompt = (
        "PROJECT CONTEXT (aggregated and anonymised):\n"
        + business_context
        + "\n\nUSER QUESTION:\n"
        + question.strip()
    )
    messages.append({"role": "user", "content": user_prompt})

    response = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": OLLAMA_MODEL,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.2},
        },
        timeout=(10, OLLAMA_TIMEOUT_SECONDS),
    )
    response.raise_for_status()
    payload = response.json()
    answer = payload.get("message", {}).get("content", "").strip()
    if not answer:
        raise ValueError("Ollama returned an empty response.")
    return answer


# =============================================================================
# 4. LOAD ALL REQUIRED FILES
# =============================================================================
try:
    churn_bundle, segment_bundle = load_model_bundles()
    raw_customer_data = load_customer_report()
    segment_report_file = load_segment_report()

    (
        customer_data,
        churn_threshold,
        positive_class,
        segment_scaler,
        kmeans_model,
        segment_names,
    ) = enrich_customer_data(raw_customer_data, churn_bundle, segment_bundle)

    churn_model = churn_bundle["model"]

except Exception as exc:
    st.error("The application could not load or prepare one or more project files.")
    st.exception(exc)
    st.markdown("""**Expected project structure**

    ```text
    Customer_Churn_AI_ML/
    ├── models/
    │   ├── churn_model_bundle.pkl
    │   └── customer_segmentation_bundle.pkl
    ├── reports/
    │   ├── customer_churn_scored.csv
    │   └── customer_segment_report.csv
    └── app/
        └── streamlit_app.py
    ```
    """)
    st.stop()


# =============================================================================
# 5. SIDEBAR NAVIGATION
# =============================================================================
st.sidebar.title("Customer Churn AI/ML")
st.sidebar.caption("Predictive analytics and customer intelligence")
page = st.sidebar.radio(
    "Navigate",
    [
        "Executive Overview",
        "Customer Explorer",
        "Churn Prediction",
        "Customer Segmentation",
        "Business Insights",
        "AI Business Assistant",
    ],
)
st.sidebar.divider()
st.sidebar.metric("Model decision threshold", f"{churn_threshold:.2f}")
st.sidebar.caption("Predictions are model estimates, not certainty about future behaviour.")
st.sidebar.caption(f"Customers loaded: {len(customer_data):,}")


# =============================================================================
# PAGE 1: EXECUTIVE OVERVIEW
# =============================================================================
if page == "Executive Overview":
    st.title("Customer Churn Intelligence Dashboard")
    st.write("Monitor historical churn, model predictions and customer segments.")

    total_customers = len(customer_data)
    known_actual = customer_data[customer_data["Churn"].isin(["Yes", "No"])]
    actual_churn_rate = (
        known_actual["Churn"].eq("Yes").mean() * 100 if not known_actual.empty else 0.0
    )
    predicted_churn_count = int(customer_data["Predicted_Churn"].eq("Yes").sum())
    high_risk_count = int(customer_data["Risk_Level"].eq("High").sum())
    average_monthly_charge = float(customer_data["MonthlyCharges"].mean())

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total customers", f"{total_customers:,}")
    m2.metric("Historical churn rate", format_percent(actual_churn_rate))
    m3.metric("Predicted churn", f"{predicted_churn_count:,}")
    m4.metric("High-risk customers", f"{high_risk_count:,}")
    m5.metric("Average monthly charge", f"{average_monthly_charge:,.2f}")

    left, right = st.columns(2)
    with left:
        churn_counts = (
            customer_data[customer_data["Churn"].isin(["Yes", "No"])]
            ["Churn"].value_counts()
            .rename_axis("Actual churn")
            .reset_index(name="Customers")
        )
        fig = px.pie(
            churn_counts,
            names="Actual churn",
            values="Customers",
            title="Historical Customer Churn",
            hole=0.45,
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        risk_counts = (
            customer_data["Risk_Level"]
            .value_counts()
            .reindex(["Low", "Medium", "High"], fill_value=0)
            .rename_axis("Risk level")
            .reset_index(name="Customers")
        )
        fig = px.bar(
            risk_counts,
            x="Risk level",
            y="Customers",
            color="Risk level",
            title="Model Risk-Level Distribution",
        )
        st.plotly_chart(fig, use_container_width=True)

    segment_churn = (
        customer_data[customer_data["Churn"].isin(["Yes", "No"])]
        .groupby("Segment_Name", as_index=False)
        .agg(Historical_Churn_Rate=("Churn", lambda values: values.eq("Yes").mean() * 100))
        .sort_values("Historical_Churn_Rate", ascending=False)
    )
    fig = px.bar(
        segment_churn,
        x="Segment_Name",
        y="Historical_Churn_Rate",
        title="Historical Churn Rate by Customer Segment",
        labels={"Segment_Name": "Customer segment", "Historical_Churn_Rate": "Churn rate (%)"},
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Historical churn uses the dataset's Churn column. Predicted churn and risk "
        "metrics are generated by the saved Logistic Regression model."
    )


# =============================================================================
# PAGE 2: CUSTOMER EXPLORER
# =============================================================================
elif page == "Customer Explorer":
    st.title("Customer Explorer")
    st.write("Search customer records and filter by predicted risk, churn and segment.")

    f1, f2, f3 = st.columns(3)
    with f1:
        risk_options = ["All"] + sorted(customer_data["Risk_Level"].dropna().unique().tolist())
        selected_risk = st.selectbox("Risk level", risk_options)
    with f2:
        prediction_options = ["All"] + sorted(customer_data["Predicted_Churn"].dropna().unique().tolist())
        selected_prediction = st.selectbox("Predicted churn", prediction_options)
    with f3:
        segment_options = ["All"] + sorted(customer_data["Segment_Name"].dropna().unique().tolist())
        selected_segment = st.selectbox("Customer segment", segment_options)

    search_id = st.text_input("Search customer ID", placeholder="Example: 7590-VHVEG")

    filtered = customer_data.copy()
    if selected_risk != "All":
        filtered = filtered[filtered["Risk_Level"] == selected_risk]
    if selected_prediction != "All":
        filtered = filtered[filtered["Predicted_Churn"] == selected_prediction]
    if selected_segment != "All":
        filtered = filtered[filtered["Segment_Name"] == selected_segment]
    if search_id.strip():
        filtered = filtered[
            filtered["customerID"].astype(str).str.contains(
                search_id.strip(), case=False, na=False
            )
        ]

    st.caption(f"Showing {len(filtered):,} of {len(customer_data):,} customers")
    display_columns = [
        "customerID", "tenure", "MonthlyCharges", "Churn",
        "Predicted_Churn", "Churn_Probability", "Risk_Level",
        "Segment_Name", "Priority",
    ]
    st.dataframe(
        filtered[display_columns].sort_values(
            "Churn_Probability", ascending=False
        ),
        use_container_width=True,
        hide_index=True,
    )

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered customer records (CSV)",
        data=csv_bytes,
        file_name="filtered_customer_churn_records.csv",
        mime="text/csv",
    )


# =============================================================================
# PAGE 3: INDIVIDUAL CHURN PREDICTION
# =============================================================================
elif page == "Churn Prediction":
    st.title("Individual Customer Churn Prediction")
    st.write("Enter customer information to receive a churn estimate and segment assignment.")

    with st.form("customer_prediction_form"):
        st.subheader("Customer profile")
        c1, c2, c3 = st.columns(3)

        with c1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior_citizen = st.selectbox(
                "Senior citizen", [0, 1],
                format_func=lambda value: "Yes" if value == 1 else "No",
            )
            partner = st.selectbox("Has partner?", ["Yes", "No"])
            dependents = st.selectbox("Has dependents?", ["Yes", "No"])
            tenure = st.number_input(
                "Tenure (months)", min_value=0, max_value=72, value=12, step=1
            )
            phone_service = st.selectbox("Phone service", ["Yes", "No"])
            multiple_lines = st.selectbox(
                "Multiple lines", ["No phone service", "No", "Yes"]
            )

        with c2:
            internet_service = st.selectbox("Internet service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox(
                "Online security", ["No internet service", "No", "Yes"]
            )
            online_backup = st.selectbox(
                "Online backup", ["No internet service", "No", "Yes"]
            )
            device_protection = st.selectbox(
                "Device protection", ["No internet service", "No", "Yes"]
            )
            tech_support = st.selectbox(
                "Tech support", ["No internet service", "No", "Yes"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["No internet service", "No", "Yes"]
            )
            streaming_movies = st.selectbox(
                "Streaming movies", ["No internet service", "No", "Yes"]
            )

        with c3:
            contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
            paperless_billing = st.selectbox("Paperless billing", ["Yes", "No"])
            payment_method = st.selectbox(
                "Payment method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly_charges = st.number_input(
                "Monthly charges", min_value=0.0, max_value=200.0,
                value=70.0, step=1.0,
            )
            total_charges = st.number_input(
                "Total charges", min_value=0.0, max_value=100000.0,
                value=840.0, step=10.0,
            )

        submitted = st.form_submit_button(
            "Predict customer churn", type="primary", use_container_width=True
        )

    if submitted:
        customer_input = {
            "gender": gender,
            "SeniorCitizen": int(senior_citizen),
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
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
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": float(total_charges),
        }
        input_frame = pd.DataFrame([customer_input], columns=FEATURE_COLUMNS)

        try:
            probabilities = churn_model.predict_proba(input_frame)[0]
            model_classes = list(churn_model.classes_)
            if positive_class not in model_classes:
                raise ValueError(f"Positive class '{positive_class}' not found in model classes.")
            yes_index = model_classes.index(positive_class)
            churn_probability = float(probabilities[yes_index])
            predicted_churn = "Yes" if churn_probability >= churn_threshold else "No"

            segment_input = pd.DataFrame(
                {"tenure": [int(tenure)], "MonthlyCharges": [float(monthly_charges)]}
            )
            scaled_segment_input = segment_scaler.transform(segment_input)
            segment_id = int(kmeans_model.predict(scaled_segment_input)[0])
            segment_name = segment_names.get(segment_id, f"Segment_{segment_id}")

            risk_level, priority, recommendation = get_risk_details(
                churn_probability, churn_threshold, segment_name
            )

            st.divider()
            st.subheader("Prediction result")
            r1, r2, r3, r4 = st.columns(4)
            r1.metric("Predicted churn", predicted_churn)
            r2.metric("Churn probability", format_percent(churn_probability * 100))
            r3.metric("Risk level", risk_level)
            r4.metric("Customer segment", segment_name.replace("_", " "))

            st.progress(
                min(max(churn_probability, 0.0), 1.0),
                text="Estimated churn probability",
            )
            st.info(f"**Business priority: {priority}.** {recommendation}")
            st.caption(
                f"The prediction uses a threshold of {churn_threshold:.2f}. "
                "It is a model estimate, not a guarantee of future behaviour."
            )
        except Exception as exc:
            st.error("Could not generate this customer prediction.")
            st.exception(exc)


# =============================================================================
# PAGE 4: CUSTOMER SEGMENTATION
# =============================================================================
elif page == "Customer Segmentation":
    st.title("Customer Segmentation")
    st.write("Explore the customer groups discovered by K-Means clustering.")

    known_actual = customer_data[customer_data["Churn"].isin(["Yes", "No"])]
    segment_summary = (
        known_actual.groupby("Segment_Name", as_index=False)
        .agg(
            Customers=("customerID", "count"),
            Average_Tenure=("tenure", "mean"),
            Average_Monthly_Charges=("MonthlyCharges", "mean"),
            Historical_Churn_Rate=("Churn", lambda values: values.eq("Yes").mean() * 100),
            Predicted_Churn_Rate=("Predicted_Churn", lambda values: values.eq("Yes").mean() * 100),
        )
        .round(2)
    )

    st.subheader("Segment summary")
    st.dataframe(segment_summary, use_container_width=True, hide_index=True)

    left, right = st.columns(2)
    with left:
        fig = px.scatter(
            customer_data,
            x="tenure",
            y="MonthlyCharges",
            color="Segment_Name",
            hover_data=["customerID", "Churn", "Risk_Level", "Churn_Probability"],
            title="Customer groups: tenure vs monthly charges",
            opacity=0.65,
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.bar(
            segment_summary,
            x="Segment_Name",
            y="Historical_Churn_Rate",
            color="Segment_Name",
            title="Historical churn rate by segment",
            labels={
                "Historical_Churn_Rate": "Churn rate (%)",
                "Segment_Name": "Customer segment",
            },
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Explore customers within a segment")
    available_segments = sorted(customer_data["Segment_Name"].dropna().unique().tolist())
    selected_segment = st.selectbox("Select a customer segment", available_segments)
    selected_rows = customer_data[
        customer_data["Segment_Name"] == selected_segment
    ].copy()

    st.write(f"**{len(selected_rows):,} customers** in {selected_segment.replace('_', ' ')}")
    segmentation_display_columns = [
        "customerID",
        "tenure",
        "MonthlyCharges",
        "Churn",
        "Predicted_Churn",
        "Churn_Probability",
        "Risk_Level",
    ]
    st.dataframe(
        selected_rows[segmentation_display_columns].sort_values(
            by="Churn_Probability", ascending=False
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.download_button(
        "Download selected segment (CSV)",
        data=selected_rows.to_csv(index=False).encode("utf-8"),
        file_name="selected_customer_segment.csv",
        mime="text/csv",
    )


# =============================================================================
# PAGE 5: BUSINESS INSIGHTS
# =============================================================================
elif page == "Business Insights":
    st.title("Business Insights and Retention Actions")
    st.write("Review historical churn patterns alongside model-based risk estimates.")

    known_actual = customer_data[customer_data["Churn"].isin(["Yes", "No"])]
    segment_summary = (
        known_actual.groupby("Segment_Name", as_index=False)
        .agg(
            Customers=("customerID", "count"),
            Historical_Churn_Rate=("Churn", lambda values: values.eq("Yes").mean() * 100),
            Predicted_Churn_Rate=("Predicted_Churn", lambda values: values.eq("Yes").mean() * 100),
            High_Risk_Customers=("Risk_Level", lambda values: values.eq("High").sum()),
            Average_Monthly_Charges=("MonthlyCharges", "mean"),
        )
        .round(2)
        .sort_values("Historical_Churn_Rate", ascending=False)
    )

    st.subheader("Segment-level business summary")
    st.dataframe(segment_summary, use_container_width=True, hide_index=True)

    if not segment_summary.empty:
        top_segment = segment_summary.iloc[0]
        st.warning(
            f"The highest historical churn rate is in "
            f"**{top_segment['Segment_Name'].replace('_', ' ')}** "
            f"({top_segment['Historical_Churn_Rate']:.1f}%). "
            "Review this group's service and contract patterns."
        )

    st.subheader("Customers requiring attention")
    high_priority = customer_data[
        customer_data["Risk_Level"].isin(["High", "Medium"])
    ].sort_values("Churn_Probability", ascending=False)

    attention_columns = [
        "customerID",
        "Segment_Name",
        "Churn_Probability",
        "Predicted_Churn",
        "Risk_Level",
        "Priority",
        "Business_Recommendation",
    ]
    st.dataframe(
        high_priority[attention_columns].head(25),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Model-associated churn factors")
    show_model_driver_chart(churn_model)

    st.caption(
        "Recommendations are generated by transparent business rules, not a connected "
        "Generative AI service. Model coefficients show conditional associations, "
        "not causal effects."
    )


# =============================================================================
# PAGE 6: LOCAL GENERATIVE AI BUSINESS ASSISTANT
# =============================================================================
elif page == "AI Business Assistant":
    st.title("Local AI Business Intelligence Assistant")
    st.write(
        "Ask questions about churn performance, customer segments and model results. "
        "The assistant runs locally through Ollama."
    )

    st.info(
        "Privacy note: only aggregate, anonymised project summaries and model "
        "coefficients are provided to the local language model. Customer IDs and "
        "individual customer rows are not sent to the assistant."
    )

    suggested_questions = [
        "Summarise the overall customer churn situation.",
        "Which customer segment should the business review first, and why?",
        "Explain the difference between historical churn and predicted churn.",
        "Explain the strongest model-associated churn predictors.",
        "Write a concise management summary with practical retention actions.",
    ]

    selected_question = st.selectbox(
        "Choose a suggested question (optional)",
        ["Type my own question"] + suggested_questions,
    )

    with st.form("local_ai_assistant_form", clear_on_submit=True):
        user_question = st.text_area(
            "Your question",
            placeholder="Example: Compare the four customer segments and recommend priorities.",
            height=110,
        )
        ask_button = st.form_submit_button(
            "Ask AI Assistant",
            type="primary",
            use_container_width=True,
        )

    if "ai_chat_history" not in st.session_state:
        st.session_state.ai_chat_history = []

    if ask_button:
        final_question = user_question.strip()
        if not final_question and selected_question != "Type my own question":
            final_question = selected_question

        if not final_question:
            st.warning("Enter a question or choose a suggested question.")
        else:
            try:
                ai_context = build_ai_business_context(customer_data, churn_model, churn_threshold)
                previous_history = st.session_state.ai_chat_history[-6:]

                with st.spinner(
                    "The local AI model is analysing the project summary..."
                ):
                    ai_answer = ask_local_ollama(
                        final_question,
                        ai_context,
                        previous_history,
                    )

                st.session_state.ai_chat_history.append(
                    {"role": "user", "content": final_question}
                )
                st.session_state.ai_chat_history.append(
                    {"role": "assistant", "content": ai_answer}
                )

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to Ollama. Make sure the Ollama application "
                    "is running and the local API is available at "
                    "http://localhost:11434."
                )
            except requests.exceptions.Timeout:
                st.error(
                    "The local AI model took too long to respond. Try a shorter "
                    "question or check that your computer has enough available memory."
                )
            except requests.exceptions.HTTPError as exc:
                st.error(
                    f"Ollama returned an HTTP error: {exc}. Confirm that the "
                    f"model '{OLLAMA_MODEL}' is installed using `ollama list`."
                )
            except Exception as exc:
                st.error("The AI assistant could not complete the request.")
                st.exception(exc)

    st.divider()
    st.subheader("Conversation")

    if st.session_state.ai_chat_history:
        for message in st.session_state.ai_chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    else:
        st.caption("Your questions and AI responses will appear here.")

    if st.button("Clear conversation"):
        st.session_state.ai_chat_history = []
        st.rerun()

    st.caption(
        f"Local model: {OLLAMA_MODEL}. Responses are generated by a local "
        "language model and should be checked against the dashboard's measured data."
    )


# =============================================================================
# FOOTER
# =============================================================================
st.sidebar.divider()
st.sidebar.caption("Customer Churn Prediction & Intelligence System | Portfolio Project")
