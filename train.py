# ==========================
# Go Green Score Predictor
# ==========================

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import matplotlib.pyplot as plt

# ---------- Step 1: Create or Load Dataset ----------
np.random.seed(42)
n_samples = 500

data = {
    "carbon_emission": np.random.uniform(100, 500, n_samples),          # metric tons per capita
    "renewable_energy_share": np.random.uniform(10, 80, n_samples),     # %
    "waste_recycled": np.random.uniform(5, 90, n_samples),              # %
    "water_efficiency": np.random.uniform(40, 95, n_samples),           # %
    "sustainability_practices": np.random.uniform(20, 100, n_samples),  # %
}

df = pd.DataFrame(data)

# ---------- Step 2: Define Target (GGS formula reference) ----------
df["go_green_score"] = (
    0.35 * (100 - (df["carbon_emission"] / 5)) +   # lower carbon → higher score
    0.25 * df["renewable_energy_share"] +
    0.15 * df["waste_recycled"] +
    0.15 * df["water_efficiency"] +
    0.10 * df["sustainability_practices"]
)
df["go_green_score"] = np.clip(df["go_green_score"], 0, 100)

print(" Sample of the dataset:")
print(df.head(), "\n")

# ---------- Step 3: Split Dataset ----------
X = df.drop(columns=["go_green_score"])
y = df["go_green_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f" Training samples: {X_train.shape[0]}, Testing samples: {X_test.shape[0]}\n")

# ---------- Step 4: Train Model ----------
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    max_depth=8,
    min_samples_split=5
)
model.fit(X_train, y_train)

# ---------- Step 5: Evaluate Model ----------
y_pred = model.predict(X_test)

# Metrics
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
accuracy = r2 * 100  # rough interpretation for regression

print(" Model Evaluation Metrics:")
print(f" R² Score (Coefficient of Determination): {r2:.4f}")
print(f" Mean Absolute Error (MAE): {mae:.4f}")
print(f" Mean Squared Error (MSE): {mse:.4f}")
print(f" Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f" Approx. Model Accuracy: {accuracy:.2f}%\n")

# ---------- Step 6: Feature Importance ----------
importances = model.feature_importances_
feat_imp = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("Feature Importance (which features influence GGS the most):")
print(feat_imp, "\n")

# Plot Feature Importance
plt.figure(figsize=(7,4))
plt.barh(feat_imp["Feature"], feat_imp["Importance"], color="seareen")
plt.xlabel("Importance Score")
plt.title("Feature Importance - Go Green Score Model")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# ---------- Step 7: Save Model ----------
joblib.dump(model, "go_green_model.pkl")
print(" Model saved successfully as 'go_green_model.pkl'")

# ---------- Step 8: ML Terminology Summary ----------
print("\nMACHINE LEARNING TERMINOLOGY EXPLAINED:")
print("• Features (X): Input variables used for prediction (e.g., carbon_emission, renewable_energy_share).")
print("• Target (y): The value we want to predict — Go Green Score (GGS).")
print("• Train-Test Split: Dividing data to test model performance on unseen samples.")
print("• RandomForestRegressor: Ensemble ML algorithm combining multiple decision trees.")
print("• R² Score: Measures how well the model fits the data (1.0 = perfect fit).")
print("• MAE/RMSE: Measure average prediction error — lower values are better.")
print("• Feature Importance: Tells which environmental factor contributes most to GGS prediction.")
