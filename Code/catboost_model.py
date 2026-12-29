import pandas as pd
import joblib
from pathlib import Path
from zipfile import ZipFile
from catboost import CatBoostRegressor




# File paths
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"


# Load datasets
train_data = pd.read_csv(
    OUTPUT / "train_features_combined.csv",
    dtype="float32"
)

test_data = pd.read_csv(
    OUTPUT / "test_features_combined.csv",
    dtype="float32"
)

methylation = pd.read_csv(
    DATA / "train_methylation_values.txt",
    header=None
)


# Select prediction target
y = methylation[0]


# Select all extracted features
features = [
    column for column in train_data.columns
    if column not in ["sequence_id", "position"]
]


X = train_data[features]

X_test = test_data[features]


# Display dataset information
print("Number of features:", len(features))
print("Training data shape:", X.shape)
print("Testing data shape:", X_test.shape)


# Define model

model = CatBoostRegressor(
    iterations=1000,
    learning_rate=0.05,
    depth=8,
    l2_leaf_reg=3,
    loss_function="RMSE",
    random_seed=42,
    thread_count=4,
    verbose=50
)


model.fit(X, y)


predictions = model.predict(X_test)

predictions = predictions.clip(0, 100)


# Fit model
print("Training model...")

model.fit(X, y)

print("Training complete.")


# Make predictions
predictions = model.predict(X_test)
predictions = predictions.clip(0, 100)

print(predictions[:10])


# Save predictions
submission = pd.DataFrame({
    "methylation": predictions
})

submission.to_csv(
    OUTPUT / "predictions_combined.csv",
    index=False,
    header=False
)


# Save trained model
joblib.dump(
    model,
    OUTPUT / "random_forest_combined.joblib"
)


# Calculate feature importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

print("\nTop 20 most important features:")
print(importance.head(20))

importance.to_csv(
    OUTPUT / "feature_importance.csv",
    index=False
)


# Create submission ZIP
with ZipFile(OUTPUT / "submission0.zip", "w") as zip_file:

    zip_file.write(
        OUTPUT / "predictions_combined.csv",
        arcname="predictions.csv"
    )


print("Number of predictions:", len(predictions))
print("Submission saved successfully.")