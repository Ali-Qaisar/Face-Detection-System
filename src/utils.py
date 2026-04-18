from __future__ import annotations


from pathlib import Path
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input


def ensure_dir(path: Path | str) -> Path:
    """Ensure directory exists and return Path handle."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_and_preprocess_image(image_path: Path | str, image_size: tuple[int, int]) -> np.ndarray:
    """Load image from disk and preprocess for the feature extractor."""
    img = tf.keras.utils.load_img(image_path, target_size=image_size)
    arr = tf.keras.utils.img_to_array(img)
    arr = preprocess_input(arr)
    return arr


def batch_preprocess(images: tf.Tensor) -> tf.Tensor:
    """Applies MobileNetV2 preprocessing to batches."""
    return preprocess_input(images)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Inputs must be 1-D vectors")
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 0.0
    return float(np.dot(a, b) / denom)



