import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Train the plant disease classifier.")
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", choices=["imagenet", "none"], default="imagenet")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.image_size) < 1:
        parser.error("epochs, batch size and image size must be positive")
    if args.image_size < 32:
        parser.error("MobileNetV2 requires an image size of at least 32.")

    train_dir, val_dir = args.dataset / "train", args.dataset / "val"
    if not train_dir.is_dir() or not val_dir.is_dir():
        parser.error("Create train and val folders with split_dataset.py first.")
    train_classes = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    val_classes = sorted(p.name for p in val_dir.iterdir() if p.is_dir())
    if len(train_classes) < 2 or train_classes != val_classes:
        parser.error("Train and val must contain the same two or more class folders.")

    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.callbacks import EarlyStopping

    tf.keras.utils.set_random_seed(args.seed)
    options = dict(
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        class_names=train_classes,
        seed=args.seed,
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(train_dir, **options)
    val_ds = tf.keras.utils.image_dataset_from_directory(val_dir, shuffle=False, **options)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

    base = MobileNetV2(
        input_shape=(args.image_size, args.image_size, 3),
        include_top=False,
        weights=None if args.weights == "none" else args.weights,
    )
    base.trainable = False
    model = models.Sequential([
        layers.Input(shape=(args.image_size, args.image_size, 3)),
        layers.RandomFlip("horizontal", seed=args.seed),
        layers.Rescaling(1.0 / 127.5, offset=-1),
        base,
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation="relu"),
        layers.Dense(len(train_classes), activation="softmax"),
    ])
    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        verbose=2,
        callbacks=[EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)],
    )
    model_dir = ROOT / "models"
    model_dir.mkdir(exist_ok=True)
    model.save(model_dir / "plant_disease_model.keras")
    (model_dir / "class_names.txt").write_text(
        "\n".join(train_classes) + "\n", encoding="utf-8"
    )
    metrics = {key: [float(value) for value in values] for key, values in history.history.items()}
    (model_dir / "training_history.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    print(f"Model and training history saved to {model_dir}")


if __name__ == "__main__":
    main()
