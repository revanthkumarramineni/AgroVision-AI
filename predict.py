from functools import lru_cache
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent / "models"


class ModelUnavailableError(RuntimeError):
    """The trained model or its class labels are missing or inconsistent."""


class InvalidImageError(ValueError):
    """The supplied file cannot be decoded as an image."""


@lru_cache(maxsize=1)
def load_predictor():
    model_path = MODEL_DIR / "plant_disease_model.keras"
    labels_path = MODEL_DIR / "class_names.txt"
    if not model_path.is_file():
        model_path = MODEL_DIR / "plant_disease_model.h5"
    if not model_path.is_file() or not labels_path.is_file():
        raise ModelUnavailableError("Model or class labels are missing.")

    from tensorflow.keras.models import load_model

    labels = labels_path.read_text(encoding="utf-8").splitlines()
    model = load_model(model_path, compile=False)
    if not labels or model.output_shape[-1] != len(labels):
        raise ModelUnavailableError("Model output does not match class labels.")
    return model, labels


def predict_image(source):
    import numpy as np
    from PIL import Image, ImageOps, UnidentifiedImageError

    model, labels = load_predictor()
    height, width = model.input_shape[1:3]
    try:
        with Image.open(source) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            rgb = rgb.resize((width, height), Image.Resampling.BILINEAR)
            pixels = np.asarray(rgb, dtype=np.float32)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError("Cannot decode image.") from exc

    # The model includes its own preprocessing and expects pixels in [0, 255].
    probabilities = model.predict(pixels[np.newaxis, ...], verbose=0)[0]
    index = int(np.argmax(probabilities))
    return labels[index], round(float(probabilities[index]) * 100, 2)
