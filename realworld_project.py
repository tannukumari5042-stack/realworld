import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load Dataset
df = pd.read_csv("sales_dataset.csv")

# Show First Rows
print("First 5 Rows:")
print(df.head())

# Dataset Information
print("\nDataset Info:")
print(df.info())

# Handle Missing Values
# Drop columns with more than 50% missing values, then fill remaining numeric NaNs
df = df.loc[:, df.isnull().mean() < 0.5]

# Remove Duplicates
df = df.drop_duplicates()

# Statistical Summary
print("\nStatistical Summary:")
print(df.describe())

# Select Numeric Columns and fill remaining numeric NaNs
numeric_cols = df.select_dtypes(include=np.number).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

# ---------------- VISUALIZATION ---------------- #

# Histogram
plt.figure(figsize=(8,5))
df[numeric_cols[0]].hist()
plt.title("Histogram")
plt.xlabel(numeric_cols[0])
plt.ylabel("Frequency")
plt.show()

# Correlation Heatmap
plt.figure(figsize=(10,6))
sns.heatmap(df[numeric_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ---------------- MACHINE LEARNING ---------------- #

# Features and Target
X = df[numeric_cols[:-1]]
y = df[numeric_cols[-1]]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model
model = LinearRegression()

# Train
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy Metrics
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Squared Error:", mse)
print("R2 Score:", r2)

# Scatter Plot
plt.figure(figsize=(8,5))
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Actual vs Predicted")
plt.show()

print("\nReal-world Data Project Completed Successfully!")
