
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.inspection import permutation_importance


data_path = (
    ROOT / "data" / "processed"
    / "physics_simulation_dataset.csv"
)

df = pd.read_csv(data_path)

# Record_ID is used for grouping, not as a feature.
feature_columns = [
    "Mass_kg",
    "K1_MN_m",
    "K2_MN_m",
    "K3_MN_m",
    "K4_MN_m",
    "K5_MN_m",
    "Soft_Story_Factor",
    "Damping",
    "PGA_g",
    "Sa_T1_g",
    "Duration_s"
]

target_column = "Maximum_Drift_Ratio"

X = df[feature_columns]
y = df[target_column]
groups = df["Record_ID"]

# Hold out entire earthquake records
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.25,
    random_state=42
)

train_index, test_index = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_index]
X_test = X.iloc[test_index]

y_train = y.iloc[train_index]
y_test = y.iloc[test_index]


# BASELINE MODEL

baseline = DummyRegressor(strategy="mean")
baseline.fit(X_train, y_train)

baseline_prediction = baseline.predict(X_test)


# RANDOM FOREST

model = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

prediction = model.predict(X_test)


# EVALUATION

def evaluate(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    print(f"\n{name}")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2:", r2)


evaluate("Baseline", y_test, baseline_prediction)
evaluate("Random Forest", y_test, prediction)


# SAVE MODEL

model_dir = ROOT / "outputs" / "models"
model_dir.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": feature_columns,
        "target": target_column
    },
    model_dir / "drift_surrogate.joblib"
)


# PERMUTATION IMPORTANCE

importance = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=20,
    random_state=42,
    scoring="neg_mean_absolute_error"
)

importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": importance.importances_mean,
    "Std": importance.importances_std
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

importance_df.to_csv(
    ROOT / "outputs" / "tables"
    / "feature_importance.csv",
    index=False
)

print("\nFeature importance:")
print(importance_df)

print("\nSurrogate training completed.")
