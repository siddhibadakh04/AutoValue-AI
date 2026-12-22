# 🚗 AutoValue AI – Used Car Price Prediction Using Machine Learning

### Predicting Used Car Prices with Machine Learning

AutoValue AI is a machine learning-based web application that predicts the estimated selling price of used cars based on important vehicle characteristics such as manufacturing year, kilometers driven, fuel type, transmission, mileage, engine capacity, and maximum power.

The project uses multiple regression algorithms to identify the best-performing model and integrates the trained model with a Flask web application for real-time predictions.

---

## 📌 Project Overview

Buying or selling a used car can be challenging because determining its fair market value depends on several factors.

AutoValue AI addresses this problem by using machine learning algorithms to estimate used car prices from historical vehicle data. It provides a simple and user-friendly interface for individual predictions as well as bulk predictions through CSV file uploads.

## 🎯 Objectives

- Analyze and preprocess used car dataset.
- Perform exploratory data analysis.
- Identify important factors affecting used car prices.
- Implement and compare multiple machine learning algorithms.
- Select the best-performing regression model.
- Develop a Flask-based web application.
- Support individual and bulk CSV price predictions.

## ✨ Features

- **Single Car Prediction:** Enter vehicle details and obtain an estimated selling price.
- **Bulk CSV Prediction:** Upload a CSV file containing multiple car records.
- **Download Results:** Download predicted prices as a CSV file.
- **Machine Learning Model Comparison:** Compare Ridge, Lasso, and Random Forest regression models.
- **Data Preprocessing:** Handle missing values, duplicate records, and categorical features.
- **Feature Engineering:** Generate useful features such as car age and kilometers driven per year.
- **Responsive Interface:** Clean and user-friendly web application.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Web Framework | Flask |
| Model Saving | Joblib |
| Development Environment | Jupyter Notebook, VS Code |
| Frontend | HTML, CSS |

## 📊 Dataset Information

**Dataset:** Car Details V3

- Original records: 8,128
- Records after duplicate removal: 6,926
- Original features: 13
- Final features after preprocessing and feature engineering: 15

### Important Features

- Manufacturing Year
- Selling Price
- Kilometers Driven
- Fuel Type
- Seller Type
- Transmission
- Owner Type
- Mileage
- Engine Capacity
- Maximum Power
- Torque
- Number of Seats

## ⚙️ Machine Learning Models

Three regression algorithms were implemented and evaluated:

1. Ridge Regression
2. Lasso Regression
3. Random Forest Regressor

### Model Performance Comparison

| Model | R² Score | RMSE (₹) | MAE (₹) |
|---|---:|---:|---:|
| Ridge Regression | 0.8484 | 182,344.14 | 107,528.72 |
| Lasso Regression | 0.8504 | 181,159.94 | 107,349.14 |
| Random Forest Regressor | **0.9075** | **142,467.24** | **76,324.34** |

**Best Model: Random Forest Regressor**

The Random Forest model achieved an R² score of approximately **90.75%**, indicating that it explains approximately 90.75% of the variance in the test-set selling prices.

## 🔍 Methodology

The project follows these steps:

1. Dataset collection and loading.
2. Data cleaning and duplicate removal.
3. Handling missing values.
4. Numerical feature extraction.
5. Categorical feature encoding.
6. Feature engineering.
7. Log transformation of the target variable.
8. Train-test splitting (80:20).
9. Model training and evaluation.
10. Best model selection.
11.
