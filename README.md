# 🚢 Titanic Dataset - Data Preprocessing and Exploratory Analysis

This project involves **data preprocessing and exploration** of the Titanic dataset using Python.  
The goal was to prepare the data for future machine learning tasks by handling missing values, encoding categorical features, normalizing numerical features, and visualizing/removing outliers.

---

## 📘 Project Overview

The Titanic dataset is one of the most famous datasets used for data science and machine learning.  
It contains information about passengers aboard the RMS Titanic, including their demographics, ticket details, and survival status.  
This project focuses on **cleaning and preprocessing the dataset** to make it ready for model training.

---

## 🗂️ Dataset Information

**Source:** Kaggle’s Titanic Dataset  
**Number of Records:** 418 entries  
**Number of Columns:** 12  

| Column Name | Description | Data Type | Missing Values |
|--------------|--------------|------------|----------------|
| PassengerId  | Unique ID for each passenger | int64 | 0 |
| Survived     | Survival status (0 = No, 1 = Yes) | int64 | 0 |
| Pclass       | Passenger class (1 = 1st, 2 = 2nd, 3 = 3rd) | int64 | 0 |
| Name         | Passenger’s name | object | 0 |
| Sex          | Gender | object | 0 |
| Age          | Age of passenger | float64 | 86 missing |
| SibSp        | Number of siblings/spouses aboard | int64 | 0 |
| Parch        | Number of parents/children aboard | int64 | 0 |
| Ticket       | Ticket number | object | 0 |
| Fare         | Ticket fare | float64 | 1 missing |
| Cabin        | Cabin number | object | 327 missing |
| Embarked     | Port of embarkation (C, Q, S) | object | 0 |

---

## ⚙️ Step-by-Step Workflow

### 1️⃣ Import and Explore Dataset
- Loaded the Titanic dataset using `pandas`.
- Checked data types, column names, and null values.
- Used `df.info()` and `df.describe()` to understand the structure.

### 2️⃣ Handle Missing Values
- **Age**: Filled using **median imputation** (since age is continuous and skewed).
- **Fare**: Filled using **mean imputation** (since only one value was missing).
- **Cabin**: Dropped due to too many missing values (over 75%).
- **Embarked**: Verified and found no missing values.

### 3️⃣ Encode Categorical Features
- Converted categorical columns (`Sex`, `Embarked`) into numerical values.
  - Used `LabelEncoder` from `sklearn.preprocessing` for simplicity.
  - `Sex`: male → 1, female → 0  
  - `Embarked`: encoded as 0, 1, 2 for S, C, Q respectively.

### 4️⃣ Normalize/Standardize Numerical Features
- Applied `StandardScaler` to:
  - `Age`
  - `Fare`
  - `SibSp`
  - `Parch`
- Ensured all numerical columns are scaled to have a mean of 0 and standard deviation of 1.

### 5️⃣ Visualize and Remove Outliers
- Used `seaborn.boxplot()` to visualize outliers in numerical columns.
- Detected and removed outliers using the **IQR (Interquartile Range) method**:
  - Calculated Q1 (25th percentile) and Q3 (75th percentile)
  - Removed data points outside `[Q1 - 1.5*IQR, Q3 + 1.5*IQR]`
- Re-visualized boxplots to confirm clean distributions.

---

## 📊 Visualizations

- **Boxplots** for detecting outliers in `Age`, `Fare`, `SibSp`, `Parch`, and `Pclass`
- **Histogram / Distribution plots** for visualizing distributions before and after cleaning (optional)
- **Correlation heatmap** (optional) to understand feature relationships

---

## 🧠 Insights (From EDA)
- Most passengers were in **3rd class**.
- **Females** had a higher survival rate compared to males.
- Younger passengers were more likely to survive.
- Ticket fare was right-skewed with a few extreme values (outliers removed).
- Cabin data was too incomplete to be used effectively.

---

## 💾 Dependencies

Make sure you have the following Python libraries installed:

```bash
pip install pandas numpy seaborn matplotlib scikit-learn
   
