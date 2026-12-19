# 🏠 House Price Prediction Using Machine Learning

## 📌 Project Overview

House Price Prediction is a Machine Learning-based web application that predicts the approximate price of a house based on important property details such as area, number of bedrooms, property type, and location.

The project uses different Machine Learning regression algorithms and selects the best-performing model based on evaluation metrics. An interactive web interface is developed using Streamlit to make predictions easily.

## 🎯 Objectives

- Predict approximate house prices using Machine Learning.
- Analyze important factors that influence house prices.
- Compare multiple regression algorithms.
- Evaluate model performance using MAE, RMSE, and R² Score.
- Develop a user-friendly web application for price prediction.

## 📊 Dataset Information

The original dataset contains **3,660 records**.

After data cleaning and preprocessing, **2,043 records** were retained for model development.

### Input Features

| Feature | Description |
|---|---|
| Bedrooms | Number of bedrooms |
| Property Type | Apartment, Villa, Independent House, etc. |
| Area | Property area in square feet |
| Location | Location of the property |

**Target Variable:** House Price

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## 🤖 Machine Learning Algorithms

The following regression algorithms were implemented and compared:

1. Linear Regression
2. Random Forest Regressor
3. Extra Trees Regressor

### Best Model

**Extra Trees Regressor** was selected based on its performance on the test dataset.

## 📈 Model Performance

| Algorithm | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 68.47 | 333.86 | -1.4947 |
| Random Forest | 49.88 | 189.58 | 0.1956 |
| Extra Trees | 35.52 | 124.67 | 0.6521 |

*Note: MAE and RMSE are measured in ₹ Lakhs. R² Score indicates how much variation in house prices is explained by the model.*

## ⚙️ Project Workflow

1. Dataset Collection
2. Data Analysis
3. Data Cleaning and Preprocessing
4. Feature Extraction
5. Train-Test Split (80:20)
6. Model Training
7. Model Evaluation
8. Best Model Selection
9. Streamlit Web Application Development
10. House Price Prediction

## 📂 Project Structure

```text
HousePricePrediction/
│
├── dataset/
│   ├── price.json
│   ├── house_data.csv
│   ├── cleaned_house_data.csv
│   ├── X_train.csv
│   ├── X_test.csv
│   ├── y_train.csv
│   ├── y_test.csv
│   └── test_predictions.csv
│
├── models/
│   ├── linear_model.pkl
│   ├── house_price_model.pkl
│   └── model_metrics.json
│
├── src/
│   ├── data_analysis.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## 🚀 How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/House-Price-Prediction-ML.git
```

### 2. Navigate to the Project Folder

```bash
cd House-Price-Prediction-ML
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser at:

```text
http://localhost:8501
```

## 💻 Application Features

- Interactive Dashboard
- House Price Prediction
- Model Performance Analysis
- Dataset Analysis and Visualization
- Prediction History during the current session

## 🔮 Future Enhancements

- Include additional verified features such as bathrooms, property age, and parking availability.
- Expand the dataset with more property records.
- Improve prediction performance using additional algorithms and feature engineering.
- Deploy the application online for public access.

## 👨‍💻 Project Information

**Project Title:** House Price Prediction Using Machine Learning

**Domain:** Artificial Intelligence and Machine Learning

**Project Type:** Machine Learning Regression

**College:** Narsimha Reddy Engineering College

## 📌 Conclusion

This project demonstrates how Machine Learning regression algorithms can be used to estimate house prices based on property-related features. Among the tested algorithms, Extra Trees Regressor achieved the best performance with an MAE of 35.52, RMSE of 124.67, and R² Score of 0.6521.

The project provides an interactive Streamlit application that makes house price prediction simple and accessible.

---

⭐ If you find this project useful, consider giving this repository a star!
