import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

# Load cleaned dataset
df = pd.read_csv("Data/Superstore.csv", encoding='latin1')

# Features and target
X = df[["Quantity", "Discount"]]

y = df["Sales"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()

model.fit(X_train, y_train)

# Predictions
predictions = model.predict(X_test)

# Model evaluation
mae = mean_absolute_error(y_test, predictions)

print("Mean Absolute Error:", mae)

# Sample predictions
print("\nSample Predictions:")
print(predictions[:5])