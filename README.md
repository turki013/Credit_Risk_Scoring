<div align="center">

# 🏦 Credit Risk Scoring & Loan Default Prediction

**An end-to-end, explainable machine learning system for loan default prediction and automated underwriting support.**

![Python](https://img.shields.io/badge/Python-3.14-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

[Overview](#-overview) •
[Business Problem](#-business-problem) •
[Methodology](#-methodology) •
[Results](#-results) •
[Streamlit App](#-streamlit-app) •
[Quickstart](#-quickstart) •
[Limitations](#-limitations--future-work)

</div>

---

## 📖 Overview

This project builds a complete credit-scoring pipeline on **255,347 loan applications** — from exploratory analysis and domain-driven feature engineering to model benchmarking, serialization, and deployment as an interactive **Streamlit** decision dashboard.

**Highlights**

- ⚖️ Handles severe class imbalance (**88.4% repaid vs. 11.6% defaulted**) using class weighting and metrics suited to imbalanced data.
- 🧮 Engineers financial-ratio features (loan-to-income, payment burden) that capture borrower affordability.
- 🔬 Benchmarks three classifiers under an identical, leakage-free evaluation protocol.
- 🔍 Selects an **interpretable** model (Logistic Regression) to support regulatory and audit requirements.
- 🖥️ Ships a single serialized pipeline so training and inference apply identical preprocessing.

---

## 💼 Business Problem

In consumer lending and FinTech underwriting, two errors pull in opposite directions:

| Decision error | Business consequence |
| :--- | :--- |
| Approving a high-risk borrower | Direct capital loss from default |
| Rejecting a creditworthy borrower | Lost revenue and slower growth |

Because the data is heavily skewed toward non-defaulters, a model that predicts "repaid" for everyone would score ~88% accuracy while catching **zero** defaults — so accuracy is misleading here.

**Evaluation priorities**

- **ROC-AUC** — threshold-independent measure of how well the model ranks risky vs. safe applicants.
- **Recall (default catch rate)** — share of actual defaults the model identifies.
- **Interpretability** — decisions must be explainable for compliance and risk review.

---

## 🧪 Methodology

### 1. Data

| Item | Detail |
| :--- | :--- |
| Source | [Loan Default Prediction Dataset (Kaggle)](https://www.kaggle.com/datasets/nikhil1e9/loan-default) |
| Records | 255,347 |
| Raw features | 18 |
| Target | Loan default (binary) — 11.6% positive class |

### 2. Feature Engineering

| Feature | Definition | Rationale |
| :--- | :--- | :--- |
| `Loan_to_Income` | Requested loan amount ÷ annual income | Core affordability signal — the **strongest positive driver of default risk** in the model |
| `Monthly_Installment` | `LoanAmount / LoanTerm` | Baseline estimate of monthly repayment |
| `Payment_to_MonthlyIncome` | Monthly installment ÷ gross monthly income | Monthly debt-service burden |

### 3. Preprocessing & Training Protocol

- **Split:** 80/20 stratified — `204,277` train / `51,070` test (preserves the default rate in both sets).
- **Leakage prevention:** all preprocessing is fitted on the training data only, inside a Scikit-Learn `Pipeline`.
  - Numeric features → `StandardScaler`
  - Categorical features → `OneHotEncoder`
- **Imbalance handling:** `class_weight='balanced'` for every model.

### 4. Risk Drivers

| Signal | Features |
| :--- | :--- |
| 🔴 **Increases risk** | High `Loan_to_Income`, elevated `InterestRate`, `Unemployed` or `Part-time` employment |
| 🟢 **Decreases risk** | Higher `Age`, longer `MonthsEmployed`, presence of a `Co-Signer`, higher educational attainment |

---

## 🏆 Results

All models were evaluated on the same held-out test set (`51,070` applications).

| Model | ROC-AUC | Recall | Precision | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** ✅ *(selected)* | **0.7616** | **0.6979** | 0.2281 | 0.3439 |
| HistGradientBoosting | 0.7571 | 0.6778 | 0.2304 | 0.3439 |
| Random Forest | 0.7530 | 0.6048 | **0.2522** | **0.3559** |

### Why Logistic Regression?

1. **Best ranking quality and best default catch rate** — highest ROC-AUC (0.7616) and Recall (69.79%), identifying roughly 7 in 10 actual defaults.
2. **Explainability** — coefficients map directly to log-odds, giving auditable, human-readable reasons for each decision.
3. **Competitive with complex models** — the margin over gradient boosting is small, so added complexity brings no measurable benefit here.
4. **Lightweight and fast** — simple to deploy, monitor, and recalibrate.

### Interpreting the Trade-off

Precision is low (~23%) by design: with `class_weight='balanced'`, the model favors catching defaults over avoiding false alarms. In practice, many flagged applicants will be creditworthy, so the output is best used as a **risk-screening and prioritization signal** (e.g., routing applications to manual review) rather than a fully automatic rejection rule. The decision threshold can be tuned to match an institution's cost of a missed default versus a wrongly declined applicant.

---

## 🖥️ Streamlit App

The interactive dashboard (`app.py`) turns the model into a usable underwriting tool:

- **Real-time risk assessment** — default probability (0%–100%) with an automated **Approve / Reject** recommendation.
- **Live financial ratios** — Loan-to-Income, estimated monthly installment, and monthly income deduction % computed on the fly.
- **Full pipeline integration** — loads `credit_risk_model.pkl`, guaranteeing identical scaling and encoding between training and inference.

### Main app Screenshot
![Main APP](/assets/MainAPP.png)
### Predict Screenshot
![PredUI](/assets/PredictUI.png)
---

## 📁 Project Structure

```text
Credit_Risk_Scoring/
├── data/
│   └── Loan_default.csv          # Dataset (255,347 records, 18 raw features)
├── notebook/
│   └── main.ipynb                # EDA, feature engineering, modeling & evaluation
├── app.py                        # Interactive Streamlit risk-scoring web app
├── credit_risk_model.pkl         # Serialized Scikit-Learn Pipeline (preprocessor + model)
├── requirements.txt              # Project dependencies
└── README.md                     # Project documentation
```

---

## 🚀 Quickstart

**1. Clone the repository**

```bash
git clone https://github.com/turki013/Credit_Risk_Scoring.git
cd Credit_Risk_Scoring
```

**2. (Recommended) Create a virtual environment**

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Launch the app**

```bash
streamlit run app.py
```

**5. (Optional) Reproduce the analysis**

Open `notebook/main.ipynb` in Jupyter or VS Code and run all cells. Download the dataset from Kaggle and place it at `data/Loan_default.csv` first.

---

## ⚠️ Limitations & Future Work

**Limitations**

- Moderate discriminative power (ROC-AUC ≈ 0.76) and low precision — not suitable as a sole, fully automated decision-maker.
- The dataset is public and may not reflect the distribution of any specific lender's portfolio.
- A linear model may miss non-linear interactions between features.

**Roadmap**

- [ ] Tune the decision threshold using a cost-sensitive (expected-loss) analysis
- [ ] Probability calibration (Platt scaling / isotonic regression)
- [ ] Model explainability with SHAP and per-applicant reason codes
- [ ] Hyperparameter optimization and cross-validation for tree-based models
- [ ] Fairness and bias audit across demographic groups
- [ ] Containerization (Docker) and cloud deployment of the Streamlit app

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome. Feel free to open an issue or submit a pull request.

## 📜 License

Distributed under the **MIT License**. See `LICENSE` for details.

## 👤 Author

**Turki** — Data Science (AI track)
GitHub: [@turki013](https://github.com/turki013)

---

<div align="center">

⭐ If you found this project useful, consider giving it a star.

</div>