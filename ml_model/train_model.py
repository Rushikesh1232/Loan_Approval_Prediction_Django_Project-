import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Step 1: Load dataset
df = pd.read_csv("dataset.csv")

# Step 2: Clean column names
df.columns = df.columns.str.strip()

# Step 3: Separate features and target
y = df["Loan_Status"]
X = df.drop("Loan_Status", axis=1)

# Step 4: Convert categorical → numerical
X = pd.get_dummies(X, drop_first=True)

# Step 5: Train model
model = RandomForestClassifier()
model.fit(X, y)

# Step 6: Save model
joblib.dump(model, "model.pkl")

print("Model trained successfully!")