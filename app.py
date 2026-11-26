from pathlib import Path
import joblib
import pandas as pd
from flask import Flask, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)

def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None
    if request.method == "POST":
        try:
            rainfall = float(request.form["rainfall"])
            temperature = float(request.form["temperature"])
            previous_depth = float(request.form["previous_depth"])
            soil_type = request.form["soil_type"]

            if rainfall < 0:
                raise ValueError("Rainfall cannot be negative.")
            if not 0 <= temperature <= 60:
                raise ValueError("Please enter a temperature between 0 and 60 °C.")
            if not 0 <= previous_depth <= 500:
                raise ValueError("Please enter a previous depth between 0 and 500 metres.")

            model = load_model()
            if model is None:
                raise FileNotFoundError("Model is not trained yet. Run train_model.py first.")

            input_data = pd.DataFrame([{
                "rainfall": rainfall,
                "temperature": temperature,
                "previous_depth": previous_depth,
                "soil_type": soil_type
            }])
            predicted_depth = float(model.predict(input_data)[0])
            prediction = max(0, round(predicted_depth, 2))
        except Exception as exc:
            error = str(exc)

    return render_template("index.html", prediction=prediction, error=error)

if __name__ == "__main__":
    app.run(debug=True)
