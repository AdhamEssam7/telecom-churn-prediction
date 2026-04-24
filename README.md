# 📡 Telecom Customer Churn Prediction

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.4+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white"/>
  <img src="https://img.shields.io/badge/SHAP-Explainability-FF6B6B?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/ROC--AUC-0.884-2ECC71?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge"/>
</p>

<p align="center">
  <b>A production-ready, end-to-end ML pipeline that predicts telecom customer churn,<br>
  quantifies the financial impact of retention campaigns, and explains every prediction.</b>
</p>

---

## 🏆 Results at a Glance

| Metric | Value | Meaning |
|--------|-------|---------|
| **ROC-AUC** | **0.884** | Excellent discrimination — ranks churners above loyals 88.4% of the time |
| **Average Precision** | **0.788** | 5× better than the 15% no-skill baseline |
| **Validation AUC** | **~0.925** | Model generalizes well to unseen data |
| **Optimal Threshold** | **0.15** | Business-profit-maximizing decision cutoff |
| **Net Profit / Cycle** | **$5,940** | Expected return per retention campaign run |
| **Churn Recall** | **84.5%** | 5 out of 6 actual churners are caught |
| **False Positive Rate** | **4.9%** | Only ~1-in-20 loyal customers wrongly flagged |

> 💡 **Bottom line:** Deploy at threshold = **0.15**, focus on `Day_Mins`, `Avg_Call_Duration`, and customers with **Low Customer Service Level**.

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Dataset](#-dataset)
- [Pipeline Architecture](#-pipeline-architecture)
- [Project Structure](#-project-structure)
- [Key Findings](#-key-findings)
- [Business Impact](#-business-impact)
- [Installation](#-installation)
- [Usage](#-usage)
- [Model Explainability](#-model-explainability)
- [Threshold Strategy](#-threshold-strategy)
- [License](#-license)

---

## 🎯 Problem Statement

Customer churn — when a subscriber cancels their service — is one of the costliest problems in the telecom industry.

> **Acquiring a new customer costs 5–7× more than retaining an existing one.**

This project answers three questions:
1. **Who** is at risk of churning — and with what probability?
2. **Why** are they at risk — which features drive their score?
3. **What should we do** — what threshold and intervention maximizes profit?

---

## 📦 Dataset

| Attribute | Value |
|-----------|-------|
| **Source** | Telecom operator customer records |
| **Rows** | 3,333 customers |
| **Features** | 20 (usage metrics, plan info, support history) |
| **Target** | `Churn` — binary (yes / no) |
| **Class balance** | ~85% retained · ~15% churned |

> ⚠️ The raw data file is **not included** in this repository (proprietary).  
> Place your `churn.csv` in the `data/` directory before running the notebook.

---

## ⚙️ Pipeline Architecture

```
Raw Data ──► EDA ──► Cleaning ──► Feature Engineering ──► Preprocessing
                                                                │
                    ┌───────────────────────────────────────────┘
                    ▼
         Model Training (4 classifiers)
         ├── Logistic Regression
         ├── Support Vector Machine
         ├── Random Forest
         └── Gradient Boosting ✅ (winner)
                    │
         ┌──────────┘
         ▼
   Hyperparameter Tuning (RandomizedSearchCV + SMOTE)
         │
   Evaluation ──► Learning Curve · Confusion Matrix · ROC/PR · Profit Curve
         │
   Explainability ──► Permutation Importance · SHAP Beeswarm · SHAP Waterfall
         │
   Threshold Tuning ──► Profit-optimal threshold = 0.15
         │
   Calibration ──► Isotonic calibration for reliable probability scores
         │
   Export ──► best_churn_model.pkl · best_churn_model_calibrated.pkl
```

---

## 🗂️ Project Structure

```
telecom-churn-prediction/
│
├── 📓 notebooks/
│   └── Telecom_Churn_Prediction.ipynb   # Full end-to-end pipeline
│
├── 📊 data/
│   └── churn.csv                        # ← Place your dataset here (not tracked)
│
├── 🤖 models/
│   ├── best_churn_model.pkl             # Raw Gradient Boosting pipeline
│   └── best_churn_model_calibrated.pkl  # Isotonic-calibrated variant (recommended)
│
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔍 Key Findings

### Top Churn Drivers (Permutation Importance — ROC-AUC drop)

| Rank | Feature | Category | Business Signal |
|------|---------|----------|-----------------|
| 🥇 1 | `Day_Mins` | Usage | Heavy daytime users churn most — cost sensitivity |
| 🥈 2 | `Avg_Call_Duration` | Usage | Long calls → frustration or unresolved issues |
| 🥉 3 | `Night_Calls` | Usage | High night call volume is a churn signal |
| 4 | `CustServ_Level_Low` | Service | Under-served customers leave — top actionable driver |
| 5 | `Eve_Calls` | Usage | Evening call frequency adds signal |
| 6 | `Vmail_Message` | Engagement | High voicemail = engaged or frustrated users |
| 7 | `Eve_Mins` | Usage | Evening minutes usage |
| 8 | `Intl_Plan_yes` | Plan | International plan subscribers churn at elevated rates |

### SHAP Insights (Individual Explanation Example)

For a high-risk customer (model score f(x) = 1.095):

| Feature | SHAP Value | Direction |
|---------|-----------|-----------|
| International Plan = Yes | **+2.39** | 🔴 Strongest churn signal |
| Intl_Mins = 1.304 | **+1.04** | 🔴 Increases risk |
| CustServ_Level_Low = Yes | **-0.74** | 🔵 Reduces risk |
| Intl_Calls = 0.614 | **-0.41** | 🔵 Reduces risk |

---

## 💰 Business Impact

### Profit vs. Decision Threshold

| Threshold | Expected Profit | Customers Flagged | Use Case |
|-----------|----------------|-------------------|----------|
| 0.10 | ~$5,100 | 219 | Maximum recall |
| **0.15** ✅ | **$5,940** | **175** | **Business optimal** |
| 0.25 | ~$5,500 | 130 | Tighter list |
| 0.50 | ~$3,400 | 101 | Default ML threshold |
| 0.70 | **Negative** | 56 | Too conservative — misses churners |

**Setting the threshold above 0.60 destroys value** — missed churners cost more than wasted offers.

### 3-Tier Intervention Strategy

| Tier | Score Range | Action |
|------|-------------|--------|
| 🔴 Critical | ≥ 0.65 | Proactive call from senior account manager + premium offer |
| 🟡 At-Risk | 0.35 – 0.65 | Targeted retention email/SMS + plan upgrade offer |
| 🟢 Watchlist | 0.15 – 0.35 | Automated nurture sequence + loyalty points |

---

## 🛠️ Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/telecom-churn-prediction.git
cd telecom-churn-prediction

# 2. Create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Place your dataset
cp /path/to/churn.csv data/churn.csv
```

---

## 🚀 Usage

### Run the Full Pipeline

```bash
jupyter notebook notebooks/Telecom_Churn_Prediction.ipynb
```

### Load the Saved Model & Score New Customers

```python
import joblib
import pandas as pd

# Load the production-ready calibrated model
bundle = joblib.load('models/best_churn_model_calibrated.pkl')
model     = bundle['model']
threshold = bundle['threshold']   # 0.15

# Score new customer data
new_customers = pd.read_csv('data/new_customers.csv')
churn_proba   = model.predict_proba(new_customers)[:, 1]
churn_flag    = (churn_proba >= threshold).astype(int)

results = new_customers.copy()
results['churn_probability'] = churn_proba.round(3)
results['intervention_flag'] = churn_flag
results['risk_tier'] = pd.cut(
    churn_proba,
    bins=[0, 0.15, 0.35, 0.65, 1.0],
    labels=['Low', 'Watchlist', 'At-Risk', 'Critical']
)

print(results[['churn_probability', 'intervention_flag', 'risk_tier']].head(10))
```

---

## 🔬 Model Explainability

The project uses two complementary explainability methods:

**1. Permutation Importance** — model-agnostic; measures AUC drop when a feature is randomly shuffled. Tells you *which* features matter globally.

**2. SHAP (SHapley Additive exPlanations)** — game-theoretically grounded; shows the *direction and magnitude* of each feature's contribution for each individual customer. Enables actionable, personalized retention messaging.

```python
import shap

explainer   = shap.TreeExplainer(model.named_steps['model'])
shap_values = explainer.shap_values(X_transformed)

# Global summary
shap.summary_plot(shap_values, X_transformed, feature_names=feature_names)

# Individual customer explanation
shap.waterfall_plot(shap.Explanation(
    values=shap_values[customer_idx],
    base_values=explainer.expected_value,
    data=X_transformed[customer_idx],
    feature_names=feature_names
))
```

---

## 📊 Threshold Strategy

The default 0.5 threshold is rarely optimal for imbalanced classification. The table below lets you choose based on operational constraints:

| Goal | Threshold | Precision | Recall | F1 | Flagged |
|------|-----------|-----------|--------|----|---------|
| Max profit | **0.15** | 0.469 | 0.845 | 0.603 | 175 |
| Best F1 | 0.50 | 0.723 | 0.753 | 0.737 | 101 |
| High-confidence VIPs | 0.70 | 0.946 | 0.546 | 0.693 | 56 |
| Minimum budget | 0.80 | 0.933 | 0.289 | 0.441 | 30 |

> **Use calibrated probabilities** for all threshold-based decisions. Raw model probabilities underestimate true churn rates in the mid-range (0.2–0.6).

---

## 📄 License

This project is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.

---

## 👤 Author

**Eng : Adham Essam**  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?style=flat&logo=linkedin)](https://www.linkedin.com/in/adham-essam-529492293/)
[![Kaggle](https://img.shields.io/badge/Kaggle-Profile-20BEFF?style=flat&logo=kaggle)](https://www.kaggle.com/adhamessam7)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?style=flat&logo=github)](https://github.com/AdhamEssam7/)


---

<p align="center">
  <i>If this project helped you, please consider giving it a ⭐</i>
</p>
