import pathlib

# Root project directory
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

# Default directories
DATA_DIR = PROJECT_ROOT / "images"
MODELS_DIR = PROJECT_ROOT / "models"
REFERENCES_DIR = PROJECT_ROOT / "references"

# Model artifact names
CLASSIFIER_WEIGHTS = MODELS_DIR / "face_classifier.keras"
FEATURE_EXTRACTOR_WEIGHTS = MODELS_DIR / "face_feature_extractor.keras"
EMBEDDINGS_STORE = REFERENCES_DIR / "embeddings.npz"

# Training hyperparameters
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 15
VAL_SPLIT = 0.2
BASE_LEARNING_RATE = 1e-4
DROPOUT_RATE = 0.3

# Verification settings
SIMILARITY_THRESHOLD = 0.75  # cosine similarity
MIN_REFERENCE_IMAGES = 2
