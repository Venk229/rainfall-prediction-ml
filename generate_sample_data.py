"""Generate synthetic demo observations. These are NOT real weather records."""
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 800
humidity = rng.uniform(25, 100, n)
cloud_cover = rng.uniform(0, 100, n)
pressure = rng.normal(1012, 8, n)
temperature = rng.normal(28, 6, n)
wind_speed = rng.gamma(shape=2.0, scale=5.0, size=n)

# A simulated relationship solely for demonstrating the code workflow.
score = (
    0.055 * (humidity - 60)
    + 0.035 * (cloud_cover - 50)
    - 0.10 * (pressure - 1012)
    + 0.025 * (wind_speed - 8)
)
probability = 1 / (1 + np.exp(-score))
rainfall = rng.binomial(1, probability)

df = pd.DataFrame({
    "temperature": temperature.round(1),
    "humidity": humidity.round(1),
    "pressure": pressure.round(1),
    "wind_speed": wind_speed.round(1),
    "cloud_cover": cloud_cover.round(1),
    "rainfall": rainfall
})
output = Path("data/sample_weather.csv")
output.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output, index=False)
print(f"Created {len(df)} synthetic demo rows at {output}")
