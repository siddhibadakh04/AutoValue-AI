import os
import io
import joblib
import numpy as np
import pandas as pd

from flask import Flask, render_template, request, send_file

app = Flask(__name__)

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

# Load trained model and preprocessing objects
model = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
feature_names = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
label_encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))

REFERENCE_YEAR = 2026

# Stores the latest bulk prediction file in memory
bulk_results_file = None

# Required CSV columns
required_columns = [
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage",
    "engine",
    "max_power",
    "torque",
    "seats"
]


# Prepare car data for prediction
def prepare_data(data):

    data = data.copy()

    # Convert numeric columns
    numeric_columns = [
        "year", "km_driven", "mileage",
        "engine", "max_power", "torque", "seats"
    ]

    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data[numeric_columns].isnull().any().any():
        raise ValueError("Some numeric fields contain missing or invalid values.")

    if (data["seats"] <= 0).any():
        raise ValueError("Seats must be greater than zero.")

    if (data["km_driven"] < 0).any():
        raise ValueError("Kilometers driven cannot be negative.")

    # Encode categorical columns
    for column in ["fuel", "seller_type", "transmission", "owner"]:

        data[column] = data[column].astype(str).str.strip()

        encoder = label_encoders[column]

        try:
            data[column] = encoder.transform(data[column])
        except ValueError:
            raise ValueError(
                f"Invalid category found in column: {column}"
            )

    # Feature engineering - same as model training
    data["age"] = REFERENCE_YEAR - data["year"]

    data["km_per_year"] = (
        data["km_driven"] / (data["age"] + 1)
    )

    data["power_to_weight"] = (
        data["max_power"] / data["seats"]
    )

    # Arrange features in the exact training order
    data = data[feature_names]

    return data


# Home page
@app.route("/")
def home():
    return render_template("index.html", prediction=None)


# Single car prediction
@app.route("/predict", methods=["POST"])
def predict():

    try:

        input_data = pd.DataFrame([{
            "year": request.form["year"],
            "km_driven": request.form["km_driven"],
            "fuel": request.form["fuel"],
            "seller_type": request.form["seller_type"],
            "transmission": request.form["transmission"],
            "owner": request.form["owner"],
            "mileage": request.form["mileage"],
            "engine": request.form["engine"],
            "max_power": request.form["max_power"],
            "torque": request.form["torque"],
            "seats": request.form["seats"]
        }])

        processed_data = prepare_data(input_data)

        prediction_log = model.predict(processed_data)[0]

        predicted_price = np.expm1(prediction_log)

        return render_template(
            "index.html",
            prediction=round(predicted_price, 2)
        )

    except Exception as e:

        return render_template(
            "index.html",
            prediction=None,
            error=str(e)
        )


# Bulk CSV prediction page
@app.route("/bulk-prediction", methods=["GET", "POST"])
def bulk_prediction():

    global bulk_results_file

    if request.method == "GET":
        return render_template("bulk_prediction.html")

    try:

        if "file" not in request.files:
            raise ValueError("Please select a CSV file.")

        file = request.files["file"]

        if file.filename == "":
            raise ValueError("No file selected.")

        if not file.filename.lower().endswith(".csv"):
            raise ValueError("Please upload a CSV file.")

        # Read uploaded CSV
        df = pd.read_csv(file)

        # Clean column names
        df.columns = df.columns.str.strip()

        # Check required columns
        missing_columns = [
            column for column in required_columns
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

        if df.empty:
            raise ValueError("The uploaded CSV file is empty.")

        # Prepare input data
        processed_data = prepare_data(df[required_columns])

        # Predict prices
        predictions_log = model.predict(processed_data)

        predictions = np.expm1(predictions_log)

        # Add predictions to original data
        df["predicted_selling_price"] = np.round(predictions, 2)

        # Create downloadable CSV in memory
        output = io.BytesIO()

        df.to_csv(output, index=False, encoding="utf-8-sig")

        bulk_results_file = output.getvalue()

        return render_template(
            "bulk_prediction.html",
            success=f"Successfully predicted prices for {len(df)} cars."
        )

    except Exception as e:

        return render_template(
            "bulk_prediction.html",
            error=str(e)
        )


# Download bulk prediction results
@app.route("/download-results")
def download_results():

    if bulk_results_file is None:
        return "No prediction results available. Upload a CSV first.", 404

    return send_file(
        io.BytesIO(bulk_results_file),
        mimetype="text/csv",
        as_attachment=True,
        download_name="AutoValue_AI_Prediction_Results.csv"
    )


# Run application
if __name__ == "__main__":
    app.run(debug=True)