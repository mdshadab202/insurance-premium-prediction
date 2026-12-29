from pathlib import Path
import math

import joblib
import pandas as pd
from flask import Flask, render_template, request

app = application = Flask(__name__)
MODEL_PATH = Path(__file__).resolve().parent / "artifacts/expense_pipeline.joblib"


def parse_form(form):
    age, bmi, children = int(form["age"]), float(form["bmi"]), int(form["children"])
    if not (18 <= age <= 100 and math.isfinite(bmi) and 10 <= bmi <= 70 and 0 <= children <= 10):
        raise ValueError("Enter plausible age, BMI and number of children.")
    values = {"age": age, "bmi": bmi, "children": children}
    for name, choices in {"sex": {"male", "female"}, "smoker": {"yes", "no"}, "region": {"northeast", "northwest", "southeast", "southwest"}}.items():
        if form.get(name) not in choices:
            raise ValueError("Select a valid option for every field.")
        values[name] = form[name]
    return values


@app.route("/", methods=["GET", "POST"])
@app.route("/prediction", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template("index.html")
    try:
        features = parse_form(request.form)
    except (KeyError, TypeError, ValueError):
        return render_template("index.html", error="Please complete all fields with valid values."), 400
    if not MODEL_PATH.is_file():
        return render_template("index.html", error="Train the model first: python train.py"), 503
    model = joblib.load(MODEL_PATH)  # Load only the artifact generated locally by train.py.
    result = max(float(model.predict(pd.DataFrame([features]))[0]), 0)
    return render_template("index.html", results=f"{result:,.2f}")


if __name__ == "__main__":
    app.run(host="127.0.0.1", debug=False)
