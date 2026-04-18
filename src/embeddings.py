from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import EMBEDDINGS_STORE, FEATURE_EXTRACTOR_WEIGHTS, IMAGE_SIZE, MIN_REFERENCE_IMAGES, REFERENCES_DIR
from .utils import ensure_dir, load_and_preprocess_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build reference embeddings for verification")
    parser.add_argument("--references", type=Path, default=REFERENCES_DIR, help="Directory with reference images grouped by person")
    parser.add_argument("--output", type=Path, default=EMBEDDINGS_STORE, help="Path to save embeddings npz file")
    parser.add_argument("--min-images", type=int, default=MIN_REFERENCE_IMAGES, help="Minimum images per identity")
    return parser.parse_args()


def build_embeddings(
    references_dir: Path,
    output_path: Path,
    min_images: int,
) -> dict[str, np.ndarray]:
    references_dir = Path(references_dir)
    if not references_dir.exists():
        raise FileNotFoundError(f"Reference directory {references_dir} not found")

    model = tf.keras.models.load_model(FEATURE_EXTRACTOR_WEIGHTS)
    embeddings: dict[str, np.ndarray] = {}

    for person_dir in sorted(references_dir.iterdir()):
        if not person_dir.is_dir():
            continue
        image_tensors = []
        for image_path in person_dir.iterdir():
            if image_path.is_file():
                image_tensors.append(load_and_preprocess_image(image_path, IMAGE_SIZE))
        if len(image_tensors) < min_images:
            print(f"Skipping {person_dir.name}: needs at least {min_images} images, found {len(image_tensors)}")
            continue

        batch = np.stack(image_tensors)
        vectors = model.predict(batch, verbose=0)
        mean_vector = vectors.mean(axis=0)
        norm = np.linalg.norm(mean_vector) + 1e-12
        embeddings[person_dir.name] = mean_vector / norm
        print(f"Stored embedding for {person_dir.name} using {len(image_tensors)} images")

    if not embeddings:
        raise RuntimeError("No valid embeddings created. Provide more reference images.")

    ensure_dir(output_path.parent)
    np.savez(output_path, **embeddings)
    print(f"Embeddings saved to {output_path}")
    return embeddings


if __name__ == "__main__":
    args = parse_args()
    build_embeddings(args.references, args.output, args.min_images)
