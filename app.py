"""Flask interface for the trained rainfall classifier."""
from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template_string, request

app = Flask(__name__)
MODEL_PATH = Path("models/rainfall_model.joblib")

PAGE = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Rainfall Prediction</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 650px; margin: 40px auto;
           padding: 0 18px; background: #f4f7fb; color: #182230; }
    main { background: white; padding: 26px; border-radius: 14px;
           box-shadow: 0 4px 20px #00000010; }
    label { display:block; margin-top:14px; font-weight:600; }
    input { width:100%; box-sizing:border-box; padding:11px; margin-top:6px;
            border:1px solid #ccd4df; border-radius:8px; }
    button { margin-top:22px; padding:12px 18px; border:0; border-radius:8px;
             background:#1456a0; color:white; font-weight:700; cursor:pointer; }
    .result { margin-top:20px; padding:14px; background:#eaf3ff; border-radius:8px; }
    .note { color:#5c6675; font-size:13px; }
  </style>
</head>
<body><main>
  <h1>Rainfall Prediction</h1>
  <p>Enter weather measurements to estimate the model's rainfall class.</p>
  <form method="post">
    {% for field, label, default in fields %}
      <label for="{{field}}">{{label}}</label>
      <input id="{{field}}" name="{{field}}" type="number" step="any"
             value="{{values.get(field, default)}}" required>
    {% endfor %}
    <button type="submit">Predict</button>
  </form>
  {% if result %}<div class="result"><strong>{{result}}</strong></div>{% endif %}
  {% if error %}<div class="result">{{error}}</div>{% endif %}
  <p class="note">Educational demo only. Prediction quality depends on the dataset;
  this is not an official weather forecast.</p>
</main></body></html>
"""

FIELDS = [
    ("temperature", "Temperature (°C)", "28"),
    ("humidity", "Humidity (%)", "80"),
    ("pressure", "Pressure (hPa)", "1008"),
    ("wind_speed", "Wind speed (km/h)", "10"),
    ("cloud_cover", "Cloud cover (%)", "85"),
]


@app.route("/", methods=["GET", "POST"])
def home():
    result = None
    error = None
    values = request.form.to_dict() if request.method == "POST" else {}

    if request.method == "POST":
        try:
            if not MODEL_PATH.exists():
                raise FileNotFoundError("Model not found. Run `python train.py` first.")
            row = {field: float(request.form[field]) for field, _, _ in FIELDS}
            if not 0 <= row["humidity"] <= 100:
                raise ValueError("Humidity must be between 0 and 100.")
            if not 0 <= row["cloud_cover"] <= 100:
                raise ValueError("Cloud cover must be between 0 and 100.")
            model_bundle = joblib.load(MODEL_PATH)
            sample = pd.DataFrame([row], columns=model_bundle["features"])
            prediction = int(model_bundle["pipeline"].predict(sample)[0])
            result = "Rain likely (class 1)" if prediction == 1 else "No rain predicted (class 0)"
        except (ValueError, KeyError, FileNotFoundError) as exc:
            error = str(exc)

    return render_template_string(PAGE, fields=FIELDS, values=values,
                                  result=result, error=error)


if __name__ == "__main__":
    app.run(debug=True)
