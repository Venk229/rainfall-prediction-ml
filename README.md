# Rainfall Prediction using Machine Learning

A machine learning project to predict rainfall using weather data.

## Technologies
- Python
- Pandas
- NumPy
- Scikit-learn
- Flask

## Dataset
The model uses the following weather features:
- temperature
- humidity
- pressure
- wind_speed
- cloud_cover

Target: rainfall (binary: 0 or 1)

## Running the Project

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Generate sample data:
```bash
python generate_sample_data.py
```

3. Train the model:
```bash
python train.py
```

4. Run the Flask application:
```bash
python app.py
```

5. Run tests:
```bash
pytest -q
```

## Note
The sample data provided is synthetic and generated for learning purposes only. It is not real weather data.
