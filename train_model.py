"""
train_model.py
----------------
This script trains a Linear Regression model that predicts a student's
marks based on the number of hours they studied.

Steps:
1. Load the dataset (study_data.csv)
2. Split it into training and testing data
3. Train a Linear Regression model
4. Check how accurate the model is
5. Save the trained model to a file (model.pkl) so the app can use it later
6. Save a graph showing the line of best fit
"""

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
import joblib

# 1. Load the dataset
data = pd.read_csv("study_data.csv")
print("First 5 rows of data:")
print(data.head())

X = data[["study_hours"]]   # input feature
y = data["marks"]           # target value

# 2. Split into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Evaluate the model
predictions = model.predict(X_test)
r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print(f"\nModel Performance:")
print(f"R2 Score: {r2:.2f}   (closer to 1.0 = better)")
print(f"Mean Absolute Error: {mae:.2f} marks")
print(f"\nEquation: marks = {model.coef_[0]:.2f} * study_hours + {model.intercept_:.2f}")

# 5. Save the trained model
joblib.dump(model, "model.pkl")
print("\nModel saved as model.pkl")

# 6. Save a graph of the data + the prediction line
plt.figure(figsize=(7, 5))
plt.scatter(X, y, color="#4C6EF5", label="Actual student data")
plt.plot(X, model.predict(X), color="#FA5252", linewidth=2, label="Predicted line")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Study Hours vs Marks")
plt.legend()
plt.tight_layout()
plt.savefig("prediction_graph.png")
print("Graph saved as prediction_graph.png")
