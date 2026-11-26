from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_PATH = DATA_DIR / "groundwater_sample.csv"
MODEL_PATH = BASE_DIR / "model.pkl"

def create_sample_dataset(rows=700, random_state=42):
    """Create an illustrative synthetic dataset for demonstrating the workflow.
    Replace it with measured/local groundwater data for meaningful real predictions.
    """
    rng = np.random.default_rng(random_state)
    rainfall = rng.uniform(0, 250, rows)
    temperature = rng.uniform(15, 42, rows)
    previous_depth = rng.uniform(2, 45, rows)
    soil_types = np.array(["Clay", "Loam", "Sand", "Silt"])
    soil_type = rng.choice(soil_types, rows)

    soil_effect = {"Clay": 1.8, "Loam": 0.0, "Sand": -2.0, "Silt": 0.8}
    effects = np.array([soil_effect[s] for s in soil_type])
    # Synthetic relationship only: more rainfall generally reduces depth-to-water.
    target = (previous_depth
              - 0.025 * rainfall
              + 0.08 * (temperature - 25)
              + effects
              + rng.normal(0, 1.8, rows))
    target = np.clip(target, 0.5, 60)

    df = pd.DataFrame({
        "rainfall": rainfall.round(2),
        "temperature": temperature.round(2),
        "previous_depth": previous_depth.round(2),
        "soil_type": soil_type,
        "groundwater_depth": target.round(2)
    })
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    return df

def main():
    if DATA_PATH.exists():
        data = pd.read_csv(DATA_PATH)
        required = {"rainfall", "temperature", "previous_depth", "soil_type", "groundwater_depth"}
        if not required.issubset(data.columns):
            raise ValueError(f"CSV must contain columns: {', '.join(sorted(required))}")
    else:
        data = create_sample_dataset()

    X = data[["rainfall", "temperature", "previous_depth", "soil_type"]]
    y = data["groundwater_depth"]

    numeric_features = ["rainfall", "temperature", "previous_depth"]
    categorical_features = ["soil_type"]
    preprocess = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("numeric", "passthrough", numeric_features)
    ])

    model = Pipeline([
        ("preprocess", preprocess),
        ("regressor", RandomForestRegressor(
            n_estimators=180, random_state=42, min_samples_leaf=2
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    joblib.dump(model, MODEL_PATH)
    print("Model saved to:", MODEL_PATH)
    print(f"MAE : {mae:.2f} metres")
    print(f"RMSE: {rmse:.2f} metres")
    print(f"R²  : {r2:.3f}")
    print("\nNOTE: Metrics are from illustrative synthetic data, not real groundwater measurements.")

if __name__ == "__main__":
    main()
