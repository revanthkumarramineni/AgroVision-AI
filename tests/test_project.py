import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from app import app
from predict import InvalidImageError, ModelUnavailableError, predict_image
from recommendations import CARE, display_name, get_recommendations
from split_dataset import split_dataset


class SplitTests(unittest.TestCase):
    def test_reproducible_split_and_existing_output(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "source"
            for label in ("healthy", "blight"):
                folder = source / label
                folder.mkdir(parents=True)
                for i in range(10):
                    (folder / f"{i}.jpg").write_bytes(b"sample")
            first, second = root / "first", root / "second"
            self.assertEqual(split_dataset(source, first), {"train": 16, "val": 4})
            split_dataset(source, second)
            for split in ("train", "val"):
                a = {p.relative_to(first / split) for p in (first / split).rglob("*.jpg")}
                b = {p.relative_to(second / split) for p in (second / split).rglob("*.jpg")}
                self.assertEqual(a, b)
            train = {p.relative_to(first / "train") for p in (first / "train").rglob("*.jpg")}
            val = {p.relative_to(first / "val") for p in (first / "val").rglob("*.jpg")}
            self.assertFalse(train & val)
            with self.assertRaises(ValueError):
                split_dataset(source, first)

    def test_invalid_ratio(self):
        with self.assertRaises(ValueError):
            split_dataset(".", ".", val_ratio=1)


class ApplicationTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_home_and_missing_image(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.post("/predict").status_code, 400)

    @patch("app.predict_image", return_value=("Tomato_healthy", 98.5))
    def test_prediction(self, predict):
        response = self.client.post(
            "/predict", data={"image": (BytesIO(b"image"), "leaf.jpg")}
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["display_name"], "Tomato healthy")
        self.assertEqual(response.json["confidence"], 98.5)
        self.assertIn("No pesticide", response.json["pesticide"])

    @patch("app.predict_image", side_effect=ModelUnavailableError())
    def test_missing_model(self, predict):
        response = self.client.post(
            "/predict", data={"image": (BytesIO(b"image"), "leaf.jpg")}
        )
        self.assertEqual(response.status_code, 503)

    @patch("app.predict_image", side_effect=InvalidImageError())
    def test_invalid_image(self, predict):
        response = self.client.post(
            "/predict", data={"image": (BytesIO(b"bad"), "leaf.jpg")}
        )
        self.assertEqual(response.status_code, 400)

    def test_guidance(self):
        self.assertEqual(display_name("Potato___Early_blight"), "Potato Early blight")
        self.assertIn("No pesticide cures", get_recommendations("Tomato__Tomato_mosaic_virus")["pesticide"])
        self.assertIn("miticide", get_recommendations("Tomato_Spider_mites_Two_spotted_spider_mite")["pesticide"])

    def test_all_model_classes_have_distinct_guidance(self):
        labels = [
            "Pepper__bell___Bacterial_spot", "Pepper__bell___healthy",
            "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
            "Tomato_Bacterial_spot", "Tomato_Early_blight", "Tomato_Late_blight",
            "Tomato_Leaf_Mold", "Tomato_Septoria_leaf_spot",
            "Tomato_Spider_mites_Two_spotted_spider_mite", "Tomato__Target_Spot",
            "Tomato__Tomato_YellowLeaf__Curl_Virus", "Tomato__Tomato_mosaic_virus",
            "Tomato_healthy",
        ]
        keys = [display_name(label).lower() for label in labels]
        self.assertTrue(all(key in CARE for key in keys))
        self.assertEqual(len({get_recommendations(label)["organic"] for label in labels}), len(labels))


class PredictionTests(unittest.TestCase):
    @patch("predict.load_predictor")
    def test_image_pixels_and_class_selection(self, load):
        import numpy as np
        from PIL import Image

        model = load.return_value[0]
        model.input_shape = (None, 4, 4, 3)
        model.predict.return_value = np.array([[0.2, 0.8]])
        load.return_value = (model, ["healthy", "blight"])
        image = BytesIO()
        Image.new("RGB", (8, 8), (255, 128, 0)).save(image, format="PNG")
        image.seek(0)
        self.assertEqual(predict_image(image), ("blight", 80.0))
        pixels = model.predict.call_args.args[0]
        self.assertEqual(pixels.shape, (1, 4, 4, 3))
        self.assertEqual(float(pixels[0, 0, 0, 0]), 255.0)

    @patch("predict.load_predictor")
    def test_bad_image(self, load):
        load.return_value = (type("Model", (), {"input_shape": (None, 4, 4, 3)})(), ["a"])
        with self.assertRaises(InvalidImageError):
            predict_image(BytesIO(b"not an image"))


if __name__ == "__main__":
    unittest.main()
