from __future__ import annotations

from pathlib import Path

import tensorflow as tf
from tensorflow.keras import applications, layers, models, optimizers

from .config import BASE_LEARNING_RATE, DROPOUT_RATE, IMAGE_SIZE


def build_feature_extractor(
    image_size: tuple[int, int] = IMAGE_SIZE,
    train_base: bool = False,
    dropout_rate: float = DROPOUT_RATE,
) -> tf.keras.Model:
    inputs = layers.Input(shape=(*image_size, 3), name="face_input")
    base_model = applications.MobileNetV2(
        include_top=False,
        input_tensor=inputs,
        weights="imagenet",
        pooling="avg",
    )
    base_model.trainable = train_base

    x = base_model.outputs[0]
    x = layers.Dropout(dropout_rate, name="embedding_dropout")(x)
    outputs = layers.LayerNormalization(name="l2_normalized_embedding")(x)
    model = models.Model(inputs, outputs, name="face_feature_extractor")
    return model


def build_classifier(
    num_classes: int,
    image_size: tuple[int, int] = IMAGE_SIZE,
    learning_rate: float = BASE_LEARNING_RATE,
    train_base: bool = False,
) -> tf.keras.Model:
    feature_extractor = build_feature_extractor(image_size=image_size, train_base=train_base)
    outputs = layers.Dense(num_classes, activation="softmax", name="face_classifier_head")(feature_extractor.output)
    model = models.Model(feature_extractor.input, outputs, name="face_classifier")

    optimizer = optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model



