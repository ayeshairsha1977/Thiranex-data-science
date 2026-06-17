# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier


# Load Dataset
df = pd.read_csv("data/test.csv")

print("First 5 Rows:")
print(df.head())


# Dataset Information
print("\nDataset Shape:")
print(df.shape)

print("\nDataset Info:")
print(df.info())


# Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())


# Handle Missing Values
df['Age'] = df['Age'].fillna(df['Age'].median())

df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

df['Fare'] = df['Fare'].fillna(df['Fare'].median())


# Visualize Missing Values
sns.heatmap(df.isnull(), cbar=False)

plt.title("Missing Values Heatmap")

plt.show()


# Survival Count
sns.countplot(x='Survived', data=df)

plt.title("Survival Count")

plt.show()


# Gender vs Survival
sns.countplot(x='Sex', hue='Survived', data=df)

plt.title("Gender vs Survival")

plt.show()


# Drop Unnecessary Columns
df = df.drop(columns=['Name', 'Ticket', 'Cabin', 'PassengerId'])


# Encode Categorical Data
le = LabelEncoder()

df['Sex'] = le.fit_transform(df['Sex'])

df['Embarked'] = le.fit_transform(df['Embarked'])


# Split Features and Target
X = df.drop('Survived', axis=1)

y = df['Survived']


# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# Logistic Regression
lr = LogisticRegression(max_iter=1000)

lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)

lr_accuracy = accuracy_score(y_test, y_pred_lr)

print("\nLogistic Regression Accuracy:")
print(lr_accuracy)


# Decision Tree
dt = DecisionTreeClassifier()

dt.fit(X_train, y_train)

y_pred_dt = dt.predict(X_test)

dt_accuracy = accuracy_score(y_test, y_pred_dt)

print("\nDecision Tree Accuracy:")
print(dt_accuracy)


# Random Forest
rf = RandomForestClassifier()

rf.fit(X_train, y_train)

y_pred_rf = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, y_pred_rf)

print("\nRandom Forest Accuracy:")
print(rf_accuracy)


# Accuracy Comparison Graph
models = ['Logistic Regression', 'Decision Tree', 'Random Forest']

accuracy = [lr_accuracy, dt_accuracy, rf_accuracy]

plt.figure(figsize=(8, 5))

plt.bar(models, accuracy)

plt.title("Model Accuracy Comparison")

plt.ylabel("Accuracy")

plt.show()


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_rf)

plt.figure(figsize=(6, 4))

sns.heatmap(cm, annot=True, fmt='d')

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.show()


# Classification Report
print("\nClassification Report:")

print(classification_report(y_test, y_pred_rf))