# Week 2 Task - Solar Energy Prediction Model
# -----------------------------------------------------

# 1️⃣ Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ Load dataset
df = pd.read_csv(r"C:\Users\Dell\solar_energy_prediction\cleaned_solar_data.csv")

# Show basic info
print("✅ Dataset Loaded Successfully!")
print(df.head())
print("\nColumns:", df.columns.tolist())

# 3️⃣ Data Preprocessing
# Remove unnecessary columns
df = df.drop(columns=["DATE_TIME", "PLANT_ID", "SOURCE_KEY_x", "SOURCE_KEY_y"])

# Handle missing values (if any)
df = df.fillna(df.median(numeric_only=True))

# 4️⃣ Define Features (X) and Target (y)
X = df.drop(columns=["AC_POWER"])   # Input features
y = df["AC_POWER"]                  # Target variable

# 5️⃣ Split Data into Train and Test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6️⃣ Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# 7️⃣ Make Predictions
y_pred = model.predict(X_test)

# 8️⃣ Evaluate Model Performance
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n📊 Model Evaluation:")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R² Score (Accuracy): {r2 * 100:.2f}%")

# 9️⃣ Optional: Compare Real vs Predicted
comparison = pd.DataFrame({"Actual": y_test.values[:10], "Predicted": y_pred[:10]})
print("\n🔍 Sample Comparison:")
print(comparison)
def train_model():
    return model
