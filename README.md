# Ground Water Level Prediction Using Machine Learning

A beginner-friendly Flask application that demonstrates how a regression model can estimate groundwater depth using rainfall, temperature, previous groundwater depth, and soil type.

## Important data note
The included sample dataset is **synthetic (computer-generated)** and is intended only for learning and demonstration. It is not measured groundwater data and should not be used for real water-management decisions. For meaningful predictions, replace it with verified local historical measurements.

## Features
- Data handling with Pandas and NumPy
- Random Forest Regression using Scikit-learn
- Soil type encoding with OneHotEncoder
- Model evaluation using MAE, RMSE, and R²
- Simple Flask web interface

## Project structure
```text
groundwater_level_prediction/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── groundwater_sample.csv
├── templates/
│   └── index.html
└── static/
    └── style.css
```

## Run on Windows 11

1. Install Python 3.10 or newer from https://www.python.org/downloads/ and select **Add Python to PATH**.
2. Open Command Prompt or PowerShell in this project folder.
3. Create and activate a virtual environment:

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

4. Install libraries:

   ```powershell
   pip install -r requirements.txt
   ```

5. Train the model:

   ```powershell
   python train_model.py
   ```

   The script creates `model.pkl` and, if needed, a synthetic sample CSV.

6. Start the website:

   ```powershell
   python app.py
   ```

7. Open http://127.0.0.1:5000 in your browser.

## Input fields
- Rainfall: millimetres
- Temperature: degrees Celsius
- Previous groundwater depth: metres
- Soil type: Clay, Loam, Sand, or Silt

## Replace the sample dataset
Use a CSV with these exact column names:
`rainfall, temperature, previous_depth, soil_type, groundwater_depth`

Save it as `data/groundwater_sample.csv`, then run `python train_model.py` again.

## Limitations
This is an academic demonstration. Groundwater behaviour depends on many factors not included here, such as geology, pumping, aquifer characteristics, season, recharge, and location. A model trained on synthetic data does not provide scientifically reliable local predictions.
