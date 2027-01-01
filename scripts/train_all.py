"""Train all seven configurations in order. Use --only <tag> to train a single one (one per run is safer on RAM)."""
import argparse, gc, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tensorflow as tf
from config import SEED, MODELS
from data import load_splits
import models as M
from train import train_model

ap = argparse.ArgumentParser(); ap.add_argument("--only")
args = ap.parse_args()
train, val, _ = load_splits()
ck = lambda t: str(MODELS / f"{t}_best.keras")

JOBS = [  # tag, builder, key, lr, kwargs
    ("cnn", M.build_cnn, "cnn", 1e-3, {}),
    ("resnet50_frozen", M.build_resnet50_frozen, "resnet50", 1e-3, dict(min_lr=1e-7)),
    ("r50f_noaug", M.build_resnet50_frozen, "resnet50", 1e-3, dict(aug=False)),
    ("r50f_unweighted", M.build_resnet50_frozen, "resnet50", 1e-3, dict(weighted=False)),
    ("resnet50_finetune", lambda: M.finetune_resnet50(ck("resnet50_frozen")), "resnet50", 1e-5, dict(min_lr=1e-7)),
    ("effb0_frozen", M.build_effb0_frozen, "effb0", 1e-3, {}),
    ("effb0_finetune", lambda: M.finetune_effb0(ck("effb0_frozen")), "effb0", 1e-5, {}),
]
for tag, build, key, lr, kw in JOBS:
    if args.only and tag != args.only:
        continue
    tf.keras.utils.set_random_seed(SEED)
    train_model(build(), tag, key, train, val, lr, **kw)
    tf.keras.backend.clear_session(); gc.collect()
