"""Train and evaluate the rainfall classification pipeline."""
import argparse
from pathlib import Path
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    precision_score, recall_score, f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_utils import FEATURES, TARGET, load_weather_data


def train(data_path: str, model_path: str = "models/rainfall_model.joblib") -> dict:
    df = load_weather_data(data_path)
    X = df[FEATURES]
    y = df[TARGET].astype(int)

    if y.nunique() < 2:
        raise ValueError("The target must contain both 0 (no rain) and 1 (rain).")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    numeric_preprocessing = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessing = ColumnTransformer(transformers=[
        ("numeric", numeric_preprocessing, FEATURES)
    ])

    model = Pipeline(steps=[
        ("preprocessing", preprocessing),
        ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced"))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist()
    }

    print(f"Rows used: {len(df)}")
    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print("\nEvaluation metrics (demo results are not real forecast performance):")
    for name, value in metrics.items():
        print(f"{name}: {value}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    destination = Path(model_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": model, "features": FEATURES}, destination)
    print(f"\nSaved model to: {destination}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/sample_weather.csv")
    parser.add_argument("--model", default="models/rainfall_model.joblib")
    args = parser.parse_args()
    train(args.data, args.model)
