from pathlib import Path
import joblib
import pandas as pd

MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "student_model.pkl"


def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run model/train_model.py first."
        )
    return joblib.load(MODEL_PATH)


def predict_score(model_bundle: dict, student: pd.DataFrame) -> float:
    model = model_bundle["model"]
    expected_columns = model_bundle["feature_columns"]
    prepared = pd.get_dummies(
        student,
        columns=["gender", "extramural_activity", "internet_access", "parental_education"],
    )
    prepared = prepared.reindex(columns=expected_columns, fill_value=0)
    prediction = float(model.predict(prepared)[0])
    return round(max(0.0, min(100.0, prediction)), 2)
