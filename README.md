# Customer Churn Prediction & AI-Powered Customer Intelligence System

An end-to-end Machine Learning and Generative AI project that predicts customer churn, segments customers using K-Means clustering, and generates business insights using a locally hosted LLM.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Losing customers can affect revenue, customer retention and long-term business growth.

This project uses historical customer data to identify churn patterns, predict customers who may leave, group customers into meaningful segments, and generate AI-assisted retention recommendations.

## Key Features

- **Customer Churn Prediction:** Predict customer churn using Logistic Regression and Random Forest.
- **Threshold Optimization:** Optimize the classification threshold using cross-validation.
- **Customer Segmentation:** Apply K-Means clustering to identify four customer groups.
- **Customer Risk Analysis:** Categorize customers into Low, Medium and High risk groups.
- **Business Recommendations:** Generate rule-based customer retention suggestions.
- **Generative AI Assistant:** Integrate Qwen2.5 locally through Ollama to explain analytical findings and answer business questions.
- **Interactive Dashboard:** Visualize predictions, customer segments and business metrics using Streamlit and Plotly.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn |
| Algorithms | Logistic Regression, Random Forest, K-Means |
| Model Evaluation | Accuracy, Precision, Recall, F1-score, ROC-AUC |
| Application | Streamlit |
| Generative AI | Qwen2.5, Ollama |
| Model Persistence | Joblib |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |

## Dataset

**IBM Telco Customer Churn Dataset**

- Total records: 7,043
- Total original columns: 21
- Target variable: `Churn`
- Target classes: Yes and No

The dataset contains customer demographics, services, contract information, monthly charges, total charges and historical churn status.

Dataset download:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

## Project Workflow

1. Data loading and understanding
2. Data cleaning and preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature engineering and train-test splitting
5. Machine Learning model training
6. Model evaluation and threshold optimization
7. Customer segmentation using K-Means
8. Customer risk categorization
9. Business recommendation generation
10. Generative AI integration using Ollama
11. Interactive Streamlit dashboard development

## Machine Learning Models

### 1. Logistic Regression

Used as the primary customer churn classification model.

Initial test-set performance at the default 0.50 threshold:

| Metric | Score |
|---|---:|
| Accuracy | 80.55% |
| Precision (Churn = Yes) | 65.72% |
| Recall (Churn = Yes) | 55.88% |
| F1-score (Churn = Yes) | 60.40% |
| ROC-AUC | 84.21% |

### 2. Random Forest

Used as a comparison classification model.

| Metric | Score |
|---|---:|
| Accuracy | 78.64% |
| Precision (Churn = Yes) | 62.63% |
| Recall (Churn = Yes) | 48.40% |
| F1-score (Churn = Yes) | 54.60% |
| ROC-AUC | 81.95% |

### Threshold Optimization

The Logistic Regression model's decision threshold was optimized using out-of-fold predictions generated through five-fold stratified cross-validation on the training set.

Selected threshold: **0.35**

Cross-validation results at this threshold:

| Metric | Score |
|---|---:|
| Precision | 57.02% |
| Recall | 71.71% |
| F1-score | 63.53% |

Held-out test-set results at the selected threshold:

| Metric | Score |
|---|---:|
| Accuracy | 76% |
| Precision (Churn = Yes) | 54% |
| Recall (Churn = Yes) | 71% |
| F1-score (Churn = Yes) | 61% |

The lower threshold improves churn detection recall at the expense of additional false positives.

## Customer Segmentation Using K-Means

K-Means clustering was implemented using:

- Customer tenure
- Monthly charges

The model identified four customer segments.

| Segment | Customers | Avg. Tenure | Avg. Monthly Charges | Historical Churn |
|---|---:|---:|---:|---:|
| New Low Charge | 1,732 | 10.49 | 32.47 | 24.54% |
| Established High Charge | 1,952 | 58.75 | 93.02 | 15.62% |
| Short Tenure High Charge | 2,204 | 14.81 | 81.22 | 49.18% |
| Established Low Charge | 1,155 | 54.12 | 34.03 | 4.76% |

Selected cluster count: 4

Silhouette Score: 0.4762

The segment with the highest observed historical churn rate was Short Tenure High Charge.

## Generative AI Integration

The project integrates a locally hosted Qwen2.5 language model through Ollama.

The AI Business Intelligence Assistant can:

- Explain customer churn performance.
- Summarize customer segment characteristics.
- Generate customer retention suggestions.
- Answer natural-language questions about aggregated analytics.
- Produce business-oriented explanations of model results.

The application provides aggregated, anonymized project statistics and model information to the local language model.

The language model provides explanations and recommendations; the trained Machine Learning model remains responsible for churn predictions.

## Streamlit Dashboard

The interactive application contains six sections:

1. Executive Overview
2. Customer Explorer
3. Churn Prediction
4. Customer Segmentation
5. Business Insights
6. AI Business Assistant

## Project Structure

```text
Customer_Churn_AI_ML/
│
├── app/
│   └── streamlit_app.py
│
├── dataset/
│   └── Telco-Customer-Churn.csv
│
├── models/
│   ├── churn_model_bundle.pkl
│   ├── logistic_regression_pipeline.pkl
│   └── customer_segmentation_bundle.pkl
│
├── notebooks/
│   └── 01_data_understanding.ipynb
│
├── reports/
│   ├── customer_churn_scored.csv
│   └── customer_segment_report.csv
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the Repository

```bash
git clone https://github.com/AffanCR7/customer-churn-prediction-ai-ml.git

cd customer-churn-prediction-ai-ml
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Configure Ollama

Download Ollama:

https://ollama.com/download/windows

Download the language model:

```bash
ollama pull qwen2.5:1.5b-instruct
```

Ensure the Ollama service is running locally.

### 5. Run the Streamlit Application

```bash
python -m streamlit run app/streamlit_app.py
```

Open the local application:

```text
http://localhost:8501
```

**Note:** The application requires the saved model and report files in the project folders. Ollama and the specified Qwen model must also be installed locally to use the AI Assistant.

## Business Applications

- Identify customer groups with higher historical churn.
- Prioritize customers with elevated predicted churn probabilities.
- Understand relationships between customer tenure, charges and churn.
- Support data-driven customer retention planning.
- Generate accessible business summaries from analytical results.

## Project Limitations

- Predictions are based on a historical public telecom dataset.
- Model performance may differ on new business data.
- The selected decision threshold represents a model evaluation choice, not an established business-optimal threshold.
- K-Means clusters describe patterns in the selected features and do not establish causal relationships.
- Generative AI responses may contain inaccuracies and should be checked against measured data.
- Retention recommendations require business validation before implementation.

## Future Improvements

- Add SHAP-based model explanations.
- Evaluate additional classification algorithms and calibration.
- Expand customer segmentation with additional features.
- Add automated model monitoring.
- Improve AI response grounding and factual verification.
- Deploy the dashboard to a suitable hosting environment.

## Author

**Affan Faroqui**

Data Analyst | Machine Learning | Business Intelligence

GitHub: https://github.com/AffanCR7

---

This project was developed as a hands-on portfolio project to demonstrate practical skills in Data Analytics, Machine Learning, Predictive Analytics, Generative AI and Business Intelligence.