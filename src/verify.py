from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import EMBEDDINGS_STORE, FEATURE_EXTRACTOR_WEIGHTS, IMAGE_SIZE, SIMILARITY_THRESHOLD
from .utils import cosine_similarity, load_and_preprocess_image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify if a face matches a claimed identity")
    parser.add_argument("--image", type=Path, required=True, help="Path to the face image to verify")
    parser.add_argument("--person", type=str, required=True, help="Claimed person/identity name")
    parser.add_argument("--embeddings", type=Path, default=EMBEDDINGS_STORE, help="Path to embeddings npz file")
    parser.add_argument("--threshold", type=float, default=SIMILARITY_THRESHOLD, help="Cosine similarity threshold")
    return parser.parse_args()


def load_embeddings(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(f"Embeddings file not found at {path}. Build it via embeddings.py")
    data = np.load(path)
    return {key: data[key] for key in data.files}


def verify_identity(
    image_path: Path,
    claimed_person: str,
    embeddings_path: Path,
    threshold: float,
) -> tuple[bool, float]:
    model = tf.keras.models.load_model(FEATURE_EXTRACTOR_WEIGHTS)
    embeddings = load_embeddings(embeddings_path)

    if claimed_person not in embeddings:
        raise KeyError(f"No reference embedding found for '{claimed_person}'.")

    image = load_and_preprocess_image(image_path, IMAGE_SIZE)
    embedding = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
    reference_embedding = embeddings[claimed_person]
    similarity = cosine_similarity(embedding, reference_embedding)
    is_match = similarity >= threshold
    return is_match, similarity


if __name__ == "__main__":
    args = parse_args()
    result, sim = verify_identity(args.image, args.person, args.embeddings, args.threshold)
    print(f"Similarity: {sim:.3f}")
    if result:
        print(f"✅ Face belongs to {args.person}")
    else:
        print(f"❌ Face does not match {args.person}")
