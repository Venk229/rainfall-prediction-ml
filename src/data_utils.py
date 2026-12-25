from pathlib import Path
import pandas as pd

FEATURES = ["temperature", "humidity", "pressure", "wind_speed", "cloud_cover"]
TARGET = "rainfall"
REQUIRED_COLUMNS = FEATURES + [TARGET]


def load_weather_data(path):
    """Load a weather CSV and validate its required columns and values."""
 csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Weather data file not found: {csv_path}")
 data = pd.read_csv(csv_path)
 missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if data.empty:
        raise ValueError("Weather dataset is empty")
    for column in REQUIRED_COLUMNS:
 data[column] = pd.to_numeric(data[column], errors="coerce")
    if data[REQUIRED_COLUMNS].isna().any().any():
        raise ValueError("Weather dataset contains missing or non-numeric required values")
    if not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError("'rainfall' must contain only binary values: 0 or 1")
    if data[TARGET].nunique() &lt; 2:
        raise ValueError("'rainfall' must contain both classes (0 and 1) for training")
    return data
