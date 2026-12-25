from flask import Flask, jsonify, render_template, request

from predict import InvalidImageError, ModelUnavailableError, predict_image
from recommendations import display_name, get_recommendations

app = Flask(__name__)


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/predict")
def predict():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return jsonify(error="Choose a plant image first."), 400

    try:
        disease, confidence = predict_image(uploaded.stream)
    except InvalidImageError:
        return jsonify(error="The file could not be read as an image."), 400
    except ModelUnavailableError:
        return jsonify(error="The trained model is unavailable. Run train_model.py first."), 503
    except Exception:
        app.logger.exception("Plant prediction failed")
        return jsonify(error="Prediction failed. Check the server logs."), 500

    return jsonify(
        disease=disease,
        display_name=display_name(disease),
        confidence=confidence,
        **get_recommendations(disease),
    )


if __name__ == "__main__":
    app.run()
