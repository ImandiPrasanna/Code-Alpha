# Disease Prediction Model

A multi-class machine learning project that predicts disease type — **Heart Disease**, **Diabetes**, or **Cancer** — from a combined clinical dataset. Four classifiers are benchmarked, with Random Forest selected as the final model and saved for deployment.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Data Preprocessing](#data-preprocessing)
- [Exploratory Analysis](#exploratory-analysis)
- [Models](#models)
- [Results & Evaluation](#results--evaluation)
- [Feature Importance](#feature-importance)
- [Model Saving](#model-saving)
- [Dependencies](#dependencies)

---

## Project Overview

**Task:** Build a classification model that predicts the type of disease a patient has (Heart Disease, Diabetes, or Cancer) based on their clinical features.

The problem is framed as a **multi-class classification** task with three target classes:

| Encoded Label | Disease Type |
|---------------|-------------|
| `0` | Cancer |
| `1` | Diabetes |
| `2` | Heart |

---

## Dataset

- **File:** `final_combined_disease_dataset.csv`
- **Input path:** `/content/final_combined_disease_dataset.csv` (Google Colab)

The dataset is a merged/combined file containing records for three diseases. A `disease_type` column identifies which disease each row belongs to. An `Unnamed: 32` column (all-NaN artifact) is dropped during preprocessing.

**Disease-wise record counts** are inspected via `value_counts()` to understand class distribution before modelling.

---

## Project Structure

```
disease-prediction/
│
├── Disease_Prediction.ipynb          # Main Jupyter / Colab notebook
├── final_combined_disease_dataset.csv # Raw combined dataset (not included)
├── disease_prediction_model.pkl       # Saved Random Forest model (generated after training)
└── README.md                          # Project documentation
```

---

## Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd disease-prediction
   ```

2. **Install dependencies**
   ```bash
   pip install numpy pandas scikit-learn xgboost joblib matplotlib
   ```

3. **Run the notebook**
   ```bash
   jupyter notebook Disease_Prediction.ipynb
   ```
   > If running on **Google Colab**, upload `final_combined_disease_dataset.csv` to `/content/` before executing cells.

---

## Data Preprocessing

### 1. Disease-wise Splitting & Imputation
The combined dataset is split into three sub-dataframes by `disease_type`. Missing values in numeric columns are imputed **per disease group** using `SimpleImputer(strategy="mean")` to prevent cross-disease data leakage. The three cleaned sub-dataframes are then concatenated back.

### 2. Dropping Junk Columns
The `Unnamed: 32` column (entirely NaN) is dropped automatically if present.

### 3. Label Encoding
The `disease_type` column (string) is encoded to integers using `LabelEncoder`:
- Cancer → 0, Diabetes → 1, Heart → 2

### 4. Feature Selection
Only **numerical columns** are used as features. Non-numeric columns are excluded before scaling.

### 5. Scaling
All numeric features are standardised using `StandardScaler` after a second pass of mean imputation on `X` to handle any residual NaNs.

### 6. Train-Test Split
| Split | Proportion |
|-------|-----------|
| Training set | 80% |
| Test set | 20% |

`stratify=y_encoded` ensures class balance is preserved across both splits. `random_state=42` for reproducibility.

---

## Exploratory Analysis

The notebook performs basic exploratory checks:

- `df.shape` — total rows and columns
- `df.isnull().sum()` — missing value counts per column (sorted descending)
- `df["disease_type"].value_counts()` — class distribution across the three diseases
- Disease-wise shape inspection (`heart_df.shape`, `diabetes_df.shape`, `cancer_df.shape`)

---

## Models

Four classifiers are trained and compared on the same scaled dataset:

| Model | Library | Key Settings |
|-------|---------|--------------|
| Logistic Regression | `sklearn` | `max_iter=500` |
| Support Vector Machine (SVM) | `sklearn` | Default RBF kernel |
| Random Forest | `sklearn` | Default parameters |
| XGBoost | `xgboost` | `eval_metric='mlogloss'` |

---

## Results & Evaluation

Accuracy scores are printed for all four models. **Random Forest** is selected as the best model and its full evaluation is reported:

- **Confusion Matrix** — shows per-class prediction breakdown
- **Classification Report** — Precision, Recall, F1 Score per class + weighted averages

> To use a different best model, update `best_pred` in the evaluation cell to `lr_pred`, `svm_pred`, or `xgb_pred`.

---

## Feature Importance

Random Forest feature importances are extracted and the **top 10 most influential features** are displayed as a horizontal bar chart, helping interpret which clinical variables drive disease classification.

---

## Model Saving

The trained Random Forest model is persisted using `joblib` for later inference:

```python
import joblib
joblib.dump(rf, "disease_prediction_model.pkl")
```

**Loading the model for prediction:**

```python
import joblib
model = joblib.load("disease_prediction_model.pkl")
predictions = model.predict(X_new_scaled)
```

> Ensure `X_new_scaled` is preprocessed with the **same imputer and scaler** used during training.

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `numpy` | Numerical operations |
| `pandas` | Data manipulation |
| `scikit-learn` | Preprocessing, models, and metrics |
| `xgboost` | Gradient boosting classifier |
| `joblib` | Model serialisation |
| `matplotlib` | Feature importance visualisation |

Install all at once:
```bash
pip install numpy pandas scikit-learn xgboost joblib matplotlib
```

---

## Notes

- The notebook was developed in **Google Colab** (dataset path `/content/`). Update the path if running locally.
- Only numerical features are used; categorical columns beyond `disease_type` are not encoded or used.
- For production use, save the `imputer` and `scaler` objects alongside the model to ensure consistent preprocessing at inference time.
