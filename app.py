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

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)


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


# Prediction function
def predict_survival(pclass, gender, sibling, embarked):

    user_input = pd.DataFrame({
        "PClass": [pclass],
        "Gender": [gender],
        "Sibling": [sibling],
        "Embarked": [embarked]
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
        encoded=None
    )


# Prediction from HTML form
@app.route("/predict", methods=["POST"])
def predict():

    try:
        pclass = request.form["pclass"]
        gender = request.form["sex"]
        sibling = request.form["sibsp"]
        embarked = request.form["embarked"]

        encoded = pd.DataFrame({
            "PClass": encoders["PClass"].transform([pclass]),
            "Gender": encoders["Gender"].transform([gender]),
            "Sibling": encoders["Sibling"].transform([sibling]),
            "Embarked": encoders["Embarked"].transform([embarked])
        })

        prediction = int(model.predict(encoded)[0])

        return render_template(
            "index.html",
            prediction=prediction,
            encoded=encoded.to_dict(orient="records")[0],
            selected=request.form
        )

    except Exception as e:

        app.logger.exception("Prediction failed")

        return render_template(
            "index.html",
            prediction=None,
            error="Prediction failed. Check the server logs.",
            selected=request.form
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
