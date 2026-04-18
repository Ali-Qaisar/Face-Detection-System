from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf

from . import datasets, models
from .config import (
    BATCH_SIZE,
    CLASSIFIER_WEIGHTS,
    DATA_DIR,
    EPOCHS,
    FEATURE_EXTRACTOR_WEIGHTS,
    IMAGE_SIZE,
    MODELS_DIR,
    VAL_SPLIT,
)
from .utils import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train face recognition classifier")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Directory that contains one sub-folder per person with images.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size")
    parser.add_argument("--val-split", type=float, default=None, help="Validation split ratio")
    parser.add_argument("--train-base", action="store_true", help="Unfreeze MobileNetV2 backbone")
    return parser.parse_args()


def train(args: argparse.Namespace) -> None:
    data_dir = args.data_dir or DATA_DIR
    train_ds, val_ds, class_names, class_weights = datasets.prepare_datasets(
        dataset_dir=data_dir,
        image_size=IMAGE_SIZE,
        batch_size=args.batch_size or BATCH_SIZE,
        val_split=args.val_split or VAL_SPLIT,
    )

    model = models.build_classifier(
        num_classes=len(class_names),
        image_size=IMAGE_SIZE,
        train_base=args.train_base,
    )

    callbacks = [
        tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True, monitor="val_loss"),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=CLASSIFIER_WEIGHTS,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            save_weights_only=False,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs or EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    ensure_dir(MODELS_DIR)
    model.save(CLASSIFIER_WEIGHTS)

    embedding_layer = model.get_layer("l2_normalized_embedding")
    feature_model = tf.keras.Model(inputs=model.input, outputs=embedding_layer.output, name="face_feature_extractor")
    feature_model.save(FEATURE_EXTRACTOR_WEIGHTS)

    val_loss, val_acc = model.evaluate(val_ds, verbose=0)
    print(f"Validation accuracy: {val_acc:.4f} | Validation loss: {val_loss:.4f}")
    print(f"Class names: {class_names}")
    print(f"Training complete. Models saved to {MODELS_DIR}")


if __name__ == "__main__":
    parsed_args = parse_args()
    train(parsed_args)
