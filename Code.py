import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

import joblib


# ===============================
# Load dataset
# ===============================
df = pd.read_csv("student_scores.csv")

# Target column (คะแนนปลายภาค)
target_col = "final_score"

# Features & Target
X = df.drop(columns=[target_col])
y = df[target_col].values

print("X shape:", X.shape, "y shape:", y.shape)
print("Feature columns:", list(X.columns))


# ===============================
# Train / Test split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)


# ===============================
# Feature scaling
# ===============================
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)   # fit ONLY on train
X_test_s  = scaler.transform(X_test)        # transform test

print("Train:", X_train_s.shape, "Test:", X_test_s.shape)


# ===============================
# Train model
# ===============================
model = LinearRegression()
model.fit(X_train_s, y_train)

print("\nIntercept:", model.intercept_)
print("Coefficients:")
for name, coef in zip(X.columns, model.coef_):
    print(f"  {name}: {coef:.4f}")


# ===============================
# Evaluation metrics
# ===============================
def mse(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return np.mean((y_true - y_pred) ** 2)

def r2_score(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return 1 - ss_res / ss_tot if ss_tot != 0 else 0.0


# Predict on test set
y_pred_test = model.predict(X_test_s)

print("\nTest MSE:", mse(y_test, y_pred_test))
print("Test R2 :", r2_score(y_test, y_pred_test))


# ===============================
# Save model & scaler
# ===============================
joblib.dump(model, "student_score_model.pkl")
joblib.dump(scaler, "student_score_scaler.pkl")
print("\nSaved: student_score_model.pkl, student_score_scaler.pkl")


# ===============================
# Load & test again
# ===============================
loaded_model = joblib.load("student_score_model.pkl")
loaded_scaler = joblib.load("student_score_scaler.pkl")

y_pred_test_loaded = loaded_model.predict(
    loaded_scaler.transform(X_test)
)

print("\nReloaded model Test MSE:", mse(y_test, y_pred_test_loaded))
print("Reloaded model Test R2 :", r2_score(y_test, y_pred_test_loaded))
