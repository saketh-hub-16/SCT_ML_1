import os
print("Current directory:", os.getcwd())
print("Files in this directory:", os.listdir())
# Step 1: Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 2: Load dataset
# Make sure 'HousePriceDataset.csv' is in the same folder as this file
data = pd.read_csv('HousePriceDataset.csv')
print("✅ Dataset loaded successfully!")
print(data.head())

# Step 3: Select features and target
X = data[['SquareFeet', 'Bedrooms', 'Bathrooms']]
y = data['Price']

# Step 4: Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 6: Predict and evaluate
y_pred = model.predict(X_test)
predictions = pd.DataFrame({
    'Actual Price': y_test.values,
    'Predicted Price': y_pred
})

print("\n📊 Actual vs Predicted Prices:")
print(predictions)

#step 7: visuailize the data
y_pred = model.predict(X_test)

plt.scatter(y_test, y_pred, color='blue', alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel("Actual Prices", color="red")
plt.ylabel("Predicted Prices", color="blue")
plt.title("Actual vs Predicted House Prices")
plt.show()
