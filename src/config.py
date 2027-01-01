"""Shared constants and paths. Run everything from the repo root."""
from pathlib import Path

SEED, IMG_SIZE, BATCH = 42, 224, 32
LABEL2ID = {"NORMAL": 0, "PNEUMONIA": 1}
BORDER_FRAC = 0.15

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "splits"
MODELS = ROOT / "models"
LOGS = ROOT / "results" / "logs"
FIGS = ROOT / "results" / "figures"
for d in (SPLITS, MODELS, LOGS, FIGS):
    d.mkdir(parents=True, exist_ok=True)

# (tag, preprocessing key) for the seven evaluated models
MODEL_LIST = [
    ("cnn", "cnn"), ("resnet50_frozen", "resnet50"), ("r50f_noaug", "resnet50"),
    ("r50f_unweighted", "resnet50"), ("resnet50_finetune", "resnet50"),
    ("effb0_frozen", "effb0"), ("effb0_finetune", "effb0"),
]
