
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import os

app = Flask(__name__)
CORS(app)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

fake_news_model = joblib.load(os.path.join(BASE_DIR, "fake_news_model.pkl"))
logistic_model = joblib.load(os.path.join(BASE_DIR, "logistic_model.pkl"))
tfidf_vectorizer = joblib.load(os.path.join(BASE_DIR, "tfidf_vectorizer.pkl"))


@app.route("/")
def home():
    return jsonify({
        "message": "TruthLens AI Backend is running!",
        "status": "success"
    })


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"error": "Invalid JSON"}), 400

        text = data.get("text", "").strip()

        if not text:
            return jsonify({"error": "Please enter news text"}), 400

        features = tfidf_vectorizer.transform([text])

        prediction = fake_news_model.predict(features)[0]
        logistic_prediction = logistic_model.predict(features)[0]

        return jsonify({
            "success": True,
            "prediction": int(prediction),
            "logistic_prediction": int(logistic_prediction)
        })

    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

