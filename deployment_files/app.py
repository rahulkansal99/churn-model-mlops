import joblib
import pandas as pd
from flask import Flask, request, jsonify

# Creating the Flask app
app = Flask(__name__)

# Loading the saved model pipeline once when API starts
MODEL_PATH = "final_logistic_regression_model.joblib"
model_pipeline = joblib.load(MODEL_PATH)

@app.get("/health")
def health():
    # Simple check to confirm API is running
    return jsonify({"status": "ok"}), 200

@app.post("/predict")
def predict():
    # Reading input JSON
    payload = request.get_json(silent=True)

    # Basic input validation
    if payload is None or "data" not in payload:
        return jsonify({"error": "Invalid input. Provide JSON with key: 'data'."}), 400

    data = payload["data"]

    # Converting input to DataFrame
    if isinstance(data, dict):
        input_df = pd.DataFrame([data])
    elif isinstance(data, list):
        input_df = pd.DataFrame(data)
    else:
        return jsonify({"error": "'data' must be a dict (single record) or list of dicts."}), 400

    # Getting predictions
    predicted_class = model_pipeline.predict(input_df)

    # Getting probability for class 1 (if supported)
    if hasattr(model_pipeline, "predict_proba"):
        prob_yes = model_pipeline.predict_proba(input_df)[:, 1]
    else:
        prob_yes = [None] * len(input_df)

    # Formatting output nicely
    results = []
    for i in range(len(input_df)):
        results.append({
            "prediction": int(predicted_class[i]),
            "probability_yes": float(prob_yes[i]) if prob_yes[i] is not None else None
        })

    return jsonify({"results": results}), 200

if __name__ == "__main__":
    # host=0.0.0.0 helps later in Docker
    app.run(host="0.0.0.0", port=5000, debug=True)
