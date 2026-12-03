import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request, jsonify, send_file
from sklearn.preprocessing import LabelEncoder

# Initialize Flask
app = Flask(
    __name__,
    static_folder="public",
    static_url_path=""
)

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load trained model
MODEL_PATH = BASE_DIR / "svc_trained_model.pkl"
DATA_PATH = BASE_DIR / "sample-data.csv"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

SAMPLE_PREVIEW = pd.read_csv(DATA_PATH).head(8).to_dict(orient="records")


# Recreate original label encoders
def build_label_encoders():

    encoders = {}

    encoders["PClass"] = LabelEncoder().fit(
        ["First", "Second", "Third"]
    )

    encoders["Gender"] = LabelEncoder().fit(
        ["Male", "Female"]
    )

    encoders["Sibling"] = LabelEncoder().fit(
        ["Zero", "One", "Two", "Three"]
    )

    encoders["Embarked"] = LabelEncoder().fit(
        ["Southampton", "Cherbourg", "Queenstown"]
    )

    return encoders


encoders = build_label_encoders()

PCLASS_ALIASES = {
    "1": "First",
    "1st": "First",
    "first": "First",
    "first class": "First",
    "2": "Second",
    "2nd": "Second",
    "second": "Second",
    "second class": "Second",
    "3": "Third",
    "3rd": "Third",
    "third": "Third",
    "third class": "Third",
}

GENDER_ALIASES = {
    "m": "Male",
    "male": "Male",
    "f": "Female",
    "female": "Female",
}

SIBLING_ALIASES = {
    "0": "Zero",
    "zero": "Zero",
    "none": "Zero",
    "1": "One",
    "one": "One",
    "2": "Two",
    "two": "Two",
    "3": "Three",
    "three": "Three",
}

EMBARKED_ALIASES = {
    "s": "Southampton",
    "southampton": "Southampton",
    "c": "Cherbourg",
    "cherbourg": "Cherbourg",
    "q": "Queenstown",
    "queenstown": "Queenstown",
}


def normalize_input(value, aliases, field_name):
    if value is None:
        raise ValueError(f"Missing value for {field_name}")
    normalized = aliases.get(str(value).strip().lower())
    if normalized is None:
        raise ValueError(f"Invalid value for {field_name}: {value!r}")
    return normalized


# Prediction function
def predict_survival(pclass, gender, sibling, embarked):

    clean_pclass = normalize_input(pclass, PCLASS_ALIASES, "PClass")
    clean_gender = normalize_input(gender, GENDER_ALIASES, "Gender")
    clean_sibling = normalize_input(sibling, SIBLING_ALIASES, "Sibling")
    clean_embarked = normalize_input(embarked, EMBARKED_ALIASES, "Embarked")

    user_input = pd.DataFrame({
        "PClass": [clean_pclass],
        "Gender": [clean_gender],
        "Sibling": [clean_sibling],
        "Embarked": [clean_embarked]
    })

    encoded = pd.DataFrame({
        "PClass": encoders["PClass"].transform(user_input["PClass"]),
        "Gender": encoders["Gender"].transform(user_input["Gender"]),
        "Sibling": encoders["Sibling"].transform(user_input["Sibling"]),
        "Embarked": encoders["Embarked"].transform(user_input["Embarked"])
    })

    prediction = int(model.predict(encoded)[0])

    return prediction, encoded


# Home page
@app.route("/")
def home():

    return render_template(
        "index.html",
        prediction=None,
        encoded=None,
        selected={},
        sample_rows=SAMPLE_PREVIEW
    )


# Prediction from HTML form
@app.route("/predict", methods=["POST"])
def predict():

    try:
        pclass = request.form["pclass"]
        gender = request.form["sex"]
        sibling = request.form["sibsp"]
        embarked = request.form["embarked"]

        prediction, encoded = predict_survival(
            pclass, gender, sibling, embarked
        )

        return render_template(
            "index.html",
            prediction=prediction,
            encoded=encoded.to_dict(orient="records")[0],
            selected=request.form,
            sample_rows=SAMPLE_PREVIEW
        )

    except (KeyError, ValueError):

        return render_template(
            "index.html",
            prediction=None,
            error="Invalid or missing passenger details. Please select valid options for all 4 fields.",
            selected=request.form,
            sample_rows=SAMPLE_PREVIEW
        ), 400

    except Exception:

        app.logger.exception("Prediction failed")

        return render_template(
            "index.html",
            prediction=None,
            error="Prediction failed. Check the server logs.",
            selected=request.form,
            sample_rows=SAMPLE_PREVIEW
        ), 500
# JSON prediction API
@app.route("/api/predict", methods=["POST"])
def api_predict():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({"error": "JSON input required"}), 400

    try:

        prediction, encoded = predict_survival(
            data["PClass"],
            data["Gender"],
            data["Sibling"],
            data["Embarked"]
        )

        return jsonify({
            "prediction": prediction,
            "result": "Survived" if prediction == 1 else "Not Survived",
            "encoded_features": encoded.to_dict(orient="records")[0]
        })

    except (KeyError, ValueError, TypeError):

        return jsonify({
            "error": "Invalid or missing passenger details"
        }), 400


# Download trained model
@app.route("/download/model")
def download_model():

    return send_file(
        MODEL_PATH,
        as_attachment=True,
        download_name="svc_trained_model.pkl"
    )


# Local development
if __name__ == "__main__":
    app.run(debug=True)
