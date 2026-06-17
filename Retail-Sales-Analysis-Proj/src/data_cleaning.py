import pandas as pd

# Load dataset
df = pd.read_csv("Data/Superstore.csv", encoding='latin1')

# Display first rows
print(df.head())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Convert Order Date to datetime
df["Order Date"] = pd.to_datetime(df["Order Date"])

# Create Month column
df["Month"] = df["Order Date"].dt.month

# Save cleaned data
df.to_csv("data/cleaned_superstore.csv", index=False)

print("\nData cleaning completed successfully.")