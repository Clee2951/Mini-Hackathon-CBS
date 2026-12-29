import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split


# File paths
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUTPUT = ROOT / "output"

radii = [10, 25, 50, 100, 250, 500, 1000, 2000]


# Load prediction target
methylation = pd.read_csv(
    DATA / "train_methylation_values.txt",
    header=None
)

y = methylation[0]


# Select features
features = [
    "gc_pct",
    "cpg_density_pct"
]


# Store results
results = []


# Test each radius
for radius in radii:

    print(f"Testing radius {radius}...")

    # Load training features
    train_data = pd.read_csv(
        OUTPUT / f"train_features_radius{radius}.csv"
    )

    X = train_data[features]


    # Split training and validation data
    train_X, val_X, train_y, val_y = train_test_split(
        X, y, random_state=0
    )


    # Define model
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        min_samples_leaf=25,
        random_state=42,
        n_jobs=2
    )


    # Train model
    model.fit(train_X, train_y)


    # Predict validation data
    predictions = model.predict(val_X)


    # Calculate MSE
    mse = mean_squared_error(val_y, predictions)

    print(f"Radius: {radius}, MSE: {mse:.4f}")


    # Store results
    results.append({
        "Radius": radius,
        "MSE": mse
    })


# Display results sorted by performance
results = pd.DataFrame(results)

results = results.sort_values("MSE")

print(results)