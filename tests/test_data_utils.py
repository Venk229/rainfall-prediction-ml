import pandas as pd
import pytest
from src.data_utils import FEATURES, TARGET, load_weather_data


def sample_frame():
    return pd.DataFrame({
        "temperature": [25, 30, 27, 31], "humidity": [40, 90, 55, 85],
        "pressure": [1015, 1002, 1010, 1004], "wind_speed": [5, 12, 7, 10],
        "cloud_cover": [20, 95, 45, 88], "rainfall": [0, 1, 0, 1],
    })


def test_loads_valid_csv(tmp_path):
    path = tmp_path / "weather.csv"
    sample_frame().to_csv(path, index=False)
    result = load_weather_data(path)
    assert list(result[FEATURES + [TARGET]].columns) == FEATURES + [TARGET]
    assert len(result) == 4


def test_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_weather_data(tmp_path / "missing.csv")


def test_missing_column_raises(tmp_path):
    path = tmp_path / "weather.csv"
    sample_frame().drop(columns=["humidity"]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Missing required columns"):
        load_weather_data(path)


def test_non_binary_target_raises(tmp_path):
    path = tmp_path / "weather.csv"
    frame = sample_frame()
    frame.loc[0, "rainfall"] = 2
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="binary"):
        load_weather_data(path)
