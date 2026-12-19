from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "student_data.csv"
MODEL_PATH = BASE_DIR / "model" / "student_model.pkl"


def create_sample_data() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    size = 500

    attendance = rng.integers(55, 100, size)
    study_hours = np.round(rng.uniform(0.5, 8.0, size), 1)
    previous_score = np.round(rng.uniform(35, 95, size), 1)
    assignments = rng.integers(5, 21, size)

    noise = rng.normal(0, 4.0, size)
    final_score = (
        0.20 * attendance
        + 2.5 * study_hours
        + 0.45 * previous_score
        + 0.35 * assignments
        + noise
    )
    final_score = np.clip(final_score, 25, 100).round(1)

    return pd.DataFrame({
        "gender": rng.choice(["Female", "Male"], size),
        "age": rng.integers(15, 21, size),
        "study_hours": study_hours,
        "attendance": attendance,
        "previous_score": previous_score,
        "assignments_completed": assignments,
        "extramural_activity": rng.choice(["Yes", "No"], size),
        "parental_education": rng.choice(["School", "Graduate", "Postgraduate"], size),
        "internet_access": rng.choice(["Yes", "No"], size),
        "final_score": final_score,
    })


def train():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    if DATA_PATH.exists():
        data = pd.read_csv(DATA_PATH)
    else:
        data = create_sample_data()
        data.to_csv(DATA_PATH, index=False)

    X = data.drop(columns=["final_score"])
    y = data["final_score"]

    X = pd.get_dummies(
        X,
        columns=["gender", "extramural_activity", "internet_access", "parental_education"],
    )

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=250, random_state=42)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    print(f"R2 score: {r2_score(y_test, predictions):.3f}")
    print(f"RMSE: {mean_squared_error(y_test, predictions) ** 0.5:.3f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "feature_columns": list(X.columns)}, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    train()
