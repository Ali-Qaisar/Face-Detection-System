# Face Recognization and verifying

End-to-end pipeline for training a face-recognition classifier, extracting embeddings, and verifying an identity from a probe image.

## Project layout

```
Face Recognization and verifying/
├── data/
│   └── faces/               # place training images here (one sub-folder per person)
├── models/                  # saved Keras models live here
├── references/              # reference images per person for verification
├── src/
│   ├── config.py            # central hyper-parameters and paths
│   ├── datasets.py          # dataset preparation utilities
│   ├── embeddings.py        # build reference embeddings
│   ├── models.py            # feature extractor + classifier builders
│   ├── train.py             # training entry-point
│   ├── utils.py             # image helpers and math utilities
│   └── verify.py            # verify a claimed identity
└── requirements.txt
```

## Preparing the dataset

1. Collect face images and store them in `data/faces` using the following structure:
   - `data/faces/person_a/img001.jpg`
   - `data/faces/person_b/imgXYZ.png`
   - Each folder name becomes the class label.
2. Aim for at least ~20 images per person to get a robust classifier.
3. Faces should already be cropped/aligned. Use a face detector (e.g. MTCNN, RetinaFace) beforehand if necessary.

## Install dependencies

```powershell
cd "C:\Users\Ali Qaisar\Desktop\Face Recognization and verifying"
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train the classifier

```powershell
python -m src.train --data-dir data/faces --epochs 20 --batch-size 32
```

This will:
- Split data into training/validation sets.
- Train a MobileNetV2-based classifier.
- Save the full classifier to `models/face_classifier.keras`.
- Save the embedding model (feature extractor) to `models/face_feature_extractor.keras`.

## Build verification embeddings

Gather a few high-quality reference photos per person inside `references/<person_name>`. Then run:

```powershell
python -m src.embeddings --references references --output references/embeddings.npz
```

The script averages the embeddings per identity and stores them for quick verification.

## Verify a face claim

```powershell
python -m src.verify --image path/to/probe.jpg --person person_a --threshold 0.75
```

If the cosine similarity between the probe embedding and the stored reference exceeds the threshold, the script reports a match.

## Tips

- Increase `SIMILARITY_THRESHOLD` in `src/config.py` for stricter verification, lower it for more lenient matches.
- To fine-tune the backbone, rerun training with `--train-base` once the classifier head is stable.
- Always update embeddings after re-training the feature extractor.
