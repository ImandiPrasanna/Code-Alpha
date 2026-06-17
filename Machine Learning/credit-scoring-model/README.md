# Credit Scoring Model

A machine learning project to predict individual creditworthiness using historical loan data. Three classification algorithms are benchmarked — K-Nearest Neighbours, Random Forest, and Decision Tree — with Random Forest identified as the top performer.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Feature Engineering](#feature-engineering)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Models](#models)
- [Results](#results)
- [Dependencies](#dependencies)

---

## Project Overview

**Task:** Develop a credit scoring model to predict the creditworthiness of individuals based on historical financial data using classification algorithms, and assess model accuracy.

Credit risk is framed as a binary classification problem:

| Label | Meaning |
|-------|---------|
| `0` | Low Risk — Fully Paid / Current loans |
| `1` | High Risk — Defaulted, Charged Off, or Late payments |

---

## Dataset

- **Source:** `loan.csv` (Lending Club loan dataset)
- **Input path:** `/home/user/Documents/Code Alpha/Machine Learning/credit-scoring-model/loan.csv`
- **Download:** [Lending Club Loan Dataset — Kaggle](https://www.kaggle.com/datasets/wordsforthewise/lending-club)

> **How to download:**
> 1. Open the link above in your browser (a Kaggle account is required — free to create).
> 2. Click the **Download** button on the dataset page.
> 3. Extract the downloaded archive and rename / place `loan.csv` in the project directory.
> 4. Update the file path in the notebook if it differs from the default.

**Selected Features:**

| Feature | Description |
|---------|-------------|
| `loan_amnt` | Total loan amount requested |
| `term` | Loan repayment term (36 or 60 months) |
| `int_rate` | Interest rate on the loan |
| `installment` | Monthly installment amount |
| `grade` | Lending Club assigned loan grade (A–E) |
| `emp_length` | Borrower's employment length |
| `home_ownership` | Home ownership status (RENT / MORTGAGE / OWN) |
| `annual_inc` | Borrower's annual income |
| `verification_status` | Income verification status |
| `purpose` | Stated purpose of the loan |

---

## Project Structure

```
credit-scoring-model/
│
├── credit-scoring-model.ipynb   # Main Jupyter notebook
├── loan.csv                     # Raw dataset (not included in repo)
└── README.md                    # Project documentation
```

---

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd credit-scoring-model
   ```

2. **Install dependencies**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn
   ```

3. **Launch the notebook**
   ```bash
   jupyter notebook credit-scoring-model.ipynb
   ```

---

## Usage

1. Place `loan.csv` in the project directory and update the file path in the notebook if needed.
2. Run all cells top to bottom.
3. The notebook will preprocess the data, visualise distributions, train three classifiers, and output a comparative performance chart.

---

## Feature Engineering

### Label Creation
`loan_status` is mapped to a binary `label` column:
- **0 (Low Risk):** `Fully Paid`, `Current`, `Does not meet the credit policy. Status:Fully Paid`
- **1 (High Risk):** `Charged Off`, `Default`, `Late (16-30 days)`, `Late (31-120 days)`, `In Grace Period`, `Does not meet the credit policy. Status:Charged Off`

### Custom Encoding
Three custom ordinal encoders are applied before sklearn processing:

| Feature | Encoding |
|---------|---------|
| `grade` | A=5, B=4, C=3, D=2, E=1, other=0 |
| `emp_length` | `< 1 year`=1 → `10+ years`=12, unknown=0 |
| `home_ownership` | RENT=1, MORTGAGE=2, OWN=3, other=0 |

`verification_status`, `purpose`, and `term` are encoded with `sklearn.preprocessing.LabelEncoder`. Missing `annual_inc` values are filled with `0`; missing `label` values are filled with `1` (conservative: treated as high risk).

### Scaling
All features are standardised with `StandardScaler` before training.

---

## Exploratory Data Analysis

The notebook produces several visualisations:

- **Grade × Home Ownership** — count distribution
- **Term × Home Ownership** — count distribution
- **Grade × Verification Status** — count distribution
- **Term × Verification Status** — count distribution
- **Loan Amount distribution** by label
- **Term, Home Ownership, Verification Status** distributions by label
- **Pearson Correlation Heatmap** across numeric features and label

---

## Models

All models are trained on an 80/20 train-test split (`random_state=42`).

| Model | Key Hyperparameter |
|-------|--------------------|
| K-Nearest Neighbours | `n_neighbors=10` |
| Random Forest | `n_estimators=10` |
| Decision Tree | Default parameters |

Evaluation metrics collected per model: **Accuracy, Precision, Recall, F1 Score**.

---

## Results

Bar charts and line plots compare all three models across the four metrics. Based on the classification reports:

> **Random Forest is the best-performing model** for credit risk prediction, offering the best balance of precision, recall, and F1 score among the three classifiers.

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `numpy` | Numerical operations |
| `pandas` | Data manipulation |
| `matplotlib` | Plotting |
| `seaborn` | Statistical visualisation |
| `scikit-learn` | ML models, preprocessing, and metrics |

Install all at once:
```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

---

## License

This project was developed as part of a Code Alpha Machine Learning internship task.
