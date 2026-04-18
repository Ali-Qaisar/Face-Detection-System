from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Iterable, Tuple

import tensorflow as tf

from .config import BATCH_SIZE, IMAGE_SIZE, VAL_SPLIT
from .utils import batch_preprocess

AUTOTUNE = tf.data.AUTOTUNE


def _count_class_images(data_dir: Path) -> Counter:
    counts: Counter = Counter()
    for class_dir in data_dir.iterdir():
        if class_dir.is_dir():
            counts[class_dir.name] = sum(1 for file in class_dir.iterdir() if file.is_file())
    if not counts:
        raise ValueError(f"No class folders with images were found inside {data_dir}")
    return counts


def compute_class_weights(class_names: Iterable[str], counts: Counter) -> dict[int, float]:
    total = sum(counts[c] for c in class_names)
    num_classes = len(class_names)
    weights: dict[int, float] = {}
    for idx, name in enumerate(class_names):
        class_count = counts.get(name, 1)
        weights[idx] = total / (num_classes * class_count)
    return weights


def prepare_datasets(
    dataset_dir: Path | str,
    image_size: Tuple[int, int] = IMAGE_SIZE,
    batch_size: int = BATCH_SIZE,
    val_split: float = VAL_SPLIT,
    seed: int = 1337,
) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str], dict[int, float]]:
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory {dataset_dir} does not exist")

    if not 0.0 < val_split < 1.0:
        raise ValueError("val_split must be between 0 and 1")

    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        labels="inferred",
        label_mode="int",
        validation_split=val_split,
        subset="training",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        labels="inferred",
        label_mode="int",
        validation_split=val_split,
        subset="validation",
        seed=seed,
        image_size=image_size,
        batch_size=batch_size,
    )

    class_names = train_ds.class_names
    counts = _count_class_images(dataset_dir)
    class_weights = compute_class_weights(class_names, counts)

    preprocessing = lambda x, y: (batch_preprocess(x), y)
    train_ds = train_ds.map(preprocessing, num_parallel_calls=AUTOTUNE)
    val_ds = val_ds.map(preprocessing, num_parallel_calls=AUTOTUNE)

    train_ds = train_ds.prefetch(AUTOTUNE)
    val_ds = val_ds.prefetch(AUTOTUNE)

    return train_ds, val_ds, class_names, class_weights
