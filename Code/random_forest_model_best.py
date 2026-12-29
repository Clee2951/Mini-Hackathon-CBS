import pandas as pd
import joblib
from pathlib import Path
from zipfile import ZipFile
from sklearn.ensemble import RandomForestRegressor


# File paths
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"
radius = 1000

# Load datasets
train_data = pd.read_csv(OUTPUT / f"train_features_radius{radius}.csv")

test_data = pd.read_csv(OUTPUT / f"test_features_radius{radius}.csv")

methylation = pd.read_csv(
    DATA / "train_methylation_values.txt",
    header=None
)


# Select prediction target
y = methylation[0]


# Select features
features = [
    "gc_pct",
    "cpg_density_pct"
]

X = train_data[features]

X_test = test_data[features]


# Define model
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=12,
    min_samples_leaf=25,
    random_state=42,
    n_jobs=2
)


# Fit model
print("Training model...")

model.fit(X, y)

print("Training complete.")


# Make predictions
predictions = model.predict(X_test)

print(predictions[:10])


# Save predictions
submission = pd.DataFrame({
    "methylation": predictions
})

submission.to_csv(
    OUTPUT / f"predictions.csv",
    index=False,
    header=False
)


# Save trained model
joblib.dump(model, OUTPUT / "random_forest.joblib")


# Create submission ZIP
with ZipFile(OUTPUT / "submission0.zip", "w") as zip_file:
    zip_file.write(
        OUTPUT / f"predictions.csv",
        arcname=f"predictions.csv"
    )


print("Number of predictions:", len(predictions))
print("Submission saved successfully.")