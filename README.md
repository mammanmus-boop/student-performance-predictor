# 🎓 Student Performance Predictor

A machine learning web application that predicts student academic performance based on personal, behavioral, and demographic features. Built with **Python**, **Scikit-learn**, and **Streamlit**.

---

##  Table of Contents
- [Overview](#overview)
- [Demo](#demo)
- [Features](#features)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Machine Learning Pipeline](#machine-learning-pipeline)
- [Installation](#installation)
- [Usage](#usage)
- [Model Performance](#model-performance)
- [Technologies Used](#technologies-used)
- [Author](#author)

---

##  Overview

This project predicts a student's final academic score using machine learning. The model is trained on student data including study habits, attendance, parental education, and previous scores. The final model is served through an interactive **Streamlit** web application where users can input student details and receive an instant prediction.

---

##  Demo

To run the app locally:

```bash
python -m streamlit run app.py
```

The app will open in your browser automatically at `http://localhost:8501`

---

## ✨ Features

- Predicts student final score based on input features
- Interactive and user-friendly web interface
- Dropdown menus for categorical inputs (gender, parent education, etc.)
- Handles data preprocessing automatically (encoding + scaling)
- Trained using 5 machine learning models with the best one selected
- Hyperparameter tuned using RandomizedSearchCV and GridSearchCV

---

## 📁 Project Structure

```
student_performance_project/
│
├── app.py                      # Streamlit web application
├── train.py                    # Model training script
├── student_performance.csv     # Dataset
├── student_model.pkl           # Saved trained model
├── scaler.pkl                  # Saved StandardScaler
├── feature_names.pkl           # Saved feature names
├── encoders.pkl                # Saved label encoders
└── requirements.txt            # Project dependencies
```

---

##  Dataset

The dataset contains student records with the following features:

| Feature | Type | Description |
|---|---|---|
| gender | Categorical | Student's gender |
| age | Numerical | Student's age |
| study_hours_per_week | Numerical | Weekly study hours |
| attendance_rate | Numerical | Class attendance percentage |
| parent_education | Categorical | Highest education level of parent |
| internet_access | Categorical | Whether student has internet access |
| extracurricular | Categorical | Participation in extracurricular activities |
| previous_score | Numerical | Score from previous term |

**Target Variable:** `final_score` — the student's predicted final academic score.

---

##  Machine Learning Pipeline

The following steps were applied during model development:

1. **Data Cleaning** — Removed duplicate records
2. **Exploratory Data Analysis (EDA)** — Distribution plots, correlation heatmap, boxplots, pairplots
3. **Encoding** — Label Encoding for categorical variables (one encoder saved per column)
4. **Train-Test Split** — 80% training, 20% testing (`random_state=42`)
5. **Feature Scaling** — StandardScaler applied (fit on train, transform on test only)
6. **Model Comparison** — 5 models evaluated:
   - Linear Regression
   - Decision Tree
   - Random Forest ✅ *(best performer)*
   - Gradient Boosting
   - Support Vector Regressor (SVR)
7. **Hyperparameter Tuning** — RandomizedSearchCV followed by GridSearchCV
8. **Model Saving** — Best model and all preprocessors saved using `joblib`

---

## ⚙️ Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/student-performance-predictor.git
cd student-performance-predictor
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the Model
Run this once to generate the `.pkl` files:
```bash
python train.py
```
You should see:
```
All files saved successfully!
```

### 4. Launch the App
```bash
python -m streamlit run app.py
```

---

## 🖥️ Usage

1. Open the app in your browser
2. Fill in the student details:
   - Select gender, parent education, internet access, extracurricular activity
   - Enter age, study hours per week, attendance rate, and previous score
3. Click the **Predict** button
4. The app displays the **Predicted Final Score** instantly

---

## 📈 Model Performance

The final tuned Random Forest model achieved the following on the test set:

| Metric | Score |
|---|---|
| MAE | *run train.py to see your value* |
| RMSE | *run train.py to see your value* |
| R² Score | *run train.py to see your value* |

> To see exact scores, run `python train.py` and check the terminal output.

---

## 🛠️ Technologies Used

| Tool | Purpose |
|---|---|
| Python 3.11 | Core programming language |
| Pandas & NumPy | Data handling and processing |
| Scikit-learn | Machine learning models and preprocessing |
| Streamlit | Web application framework |
| Matplotlib & Seaborn | Data visualization |
| Joblib | Model serialization |

---

## 👤 Author

**Musa Mamman**
- GitHub: mammanmus-boop
- LinkedIn: https://www.linkedin.com/in/musa-mamman-703aa1a4

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

> ⭐ If you found this project helpful, please consider giving it a star on GitHub!
