# Personality Prediction Using Machine Learning

A machine learning classification project that predicts whether an individual is an **Introvert or Extrovert** based on behavioural and social activity patterns.

## Overview

This project explores the relationship between personality types and behavioural characteristics such as time spent alone, social event attendance, frequency of going outside, friends circle size and social media activity.

Multiple classification algorithms are trained, optimized and evaluated to identify an effective predictive model.

## Dataset

The dataset contains behavioural and social activity features.

**Features used:**
- Time Spent Alone
- Stage Fear
- Social Event Attendance
- Going Outside
- Drained After Socializing
- Friends Circle Size
- Post Frequency

**Target Variable:** Personality (Introvert / Extrovert)

## Technologies Used

- Python
- Pandas & NumPy
- Scikit-learn
- XGBoost
- Plotly
- Joblib

## Project Workflow

### 1. Exploratory Data Analysis (EDA)
- Analysed numerical and categorical feature distributions.
- Visualized personality distribution.
- Studied numerical feature correlations.
- Identified missing values.

### 2. Data Preprocessing
- Handled missing numerical values using median imputation.
- Handled missing categorical values using mode imputation.
- Applied Label Encoding to categorical variables.
- Used PowerTransformer (Yeo-Johnson) and StandardScaler for numerical feature transformation.
- Used stratified train-test splitting.

### 3. Model Training

Implemented and compared three classification algorithms:

- Logistic Regression
- Random Forest
- XGBoost

Used Stratified 5-Fold Cross-Validation to evaluate model performance through:
- F1-Score
- Precision
- Recall

### 4. Hyperparameter Optimization

Applied RandomizedSearchCV to tune model hyperparameters and identify better-performing configurations.

### 5. Ensemble Learning

Implemented a Stacking Classifier combining the optimized base models with Logistic Regression as the final estimator.

### 6. Model Evaluation

Evaluated the final model using:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

### 7. Feature Importance

Used Permutation Importance to identify the behavioural features contributing to model predictions.

### 8. Model Saving

Saved the trained stacking model using Joblib for future use.

## Project Structure

```text
Personality-Prediction-ML/
│
├── extro-intro-prediction.ipynb
├── dataset/
│   ├── train.csv
│   └── test.csv
├── Stack.pkl
├── Submission.csv
├── requirements.txt
└── README.md
```

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Personality-Prediction-ML.git
```

2. Navigate to the project directory:

```bash
cd Personality-Prediction-ML
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

4. Open the Jupyter Notebook:

```bash
jupyter notebook extro-intro-prediction.ipynb
```

5. Run the notebook cells to perform data analysis, preprocessing, model training and evaluation.

## Future Improvements

- Build an interactive personality prediction interface.
- Explore additional classification algorithms.
- Improve model generalization through further experimentation.
- Deploy the trained model as a web application.

## Author

**Tanvi Gupta**

- GitHub: [TanviGupta12](https://github.com/TanviGupta12)
