# Titanic Survival Prediction Using Machine Learning

## Project Overview
This project predicts whether a passenger survived the Titanic disaster using Machine Learning algorithms. The project uses data preprocessing, visualization, model training, and evaluation techniques to build predictive models.

---

## Dataset
The dataset used in this project is the Titanic dataset from Kaggle.

Dataset Link:
https://www.kaggle.com/competitions/titanic/data

---

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- VS Code
- GitHub

---

## Machine Learning Algorithms Used
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

---

## Project Workflow

### 1. Data Collection
- Downloaded Titanic dataset from Kaggle
- Loaded dataset using Pandas

### 2. Data Preprocessing
- Checked missing values
- Filled null values
- Removed unnecessary columns
- Encoded categorical data

### 3. Data Visualization
- Survival count graph
- Gender vs survival graph
- Missing values heatmap
- Confusion matrix visualization

### 4. Model Training
The dataset was divided into:
- 80% Training Data
- 20% Testing Data

Models were trained using:
- Logistic Regression
- Decision Tree
- Random Forest

### 5. Model Evaluation
Models were evaluated using:
- Accuracy Score
- Confusion Matrix
- Classification Report

---

## Expected Results

| Model | Accuracy |
|------|------|
| Logistic Regression | ~80% |
| Decision Tree | ~78% |
| Random Forest | ~85% |

Random Forest achieved the best performance.

---

## Project Structure

Titanic_Survival_Prediction/

├── data/

│ └── train.csv

├── notebooks/

│ └── Titanic_Project.ipynb

├── images/

├── README.md

├── requirements.txt

└── model.py

---

## Installation

Install required libraries using:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter