"""Training loop with early stopping on val AUC, per-epoch CSV/text logs and best checkpoints."""
import os, time
import numpy as np
import tensorflow as tf
from tqdm.keras import TqdmCallback
from config import MODELS, LOGS
from data import make_ds, class_weights


class EpochLog(tf.keras.callbacks.Callback):
    def __init__(self, path):
        super().__init__()
        self.path = path

    def on_epoch_begin(self, epoch, logs=None):
        self.t0 = time.time()

    def on_epoch_end(self, epoch, logs=None):
        lr = float(self.model.optimizer.learning_rate.numpy())
        line = (f"epoch {epoch + 1:02d} | {time.time() - self.t0:.0f}s | lr={lr:.2e} | "
                + " | ".join(f"{k}={v:.4f}" for k, v in logs.items()))
        with open(self.path, "a") as f:
            f.write(line + "\n")


def train_model(model, tag, key, train, val, lr, epochs=30, patience=5, aug=True, weighted=True,
                min_lr=1e-6):
    for f in (LOGS / f"{tag}_train.log", LOGS / f"{tag}_epochs.csv"):
        if f.exists():
            os.remove(f)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(lr), loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc"),
                 tf.keras.metrics.Precision(name="precision"), tf.keras.metrics.Recall(name="recall")])
    cbs = [
        tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=patience,
                                         restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=min_lr),
        tf.keras.callbacks.ModelCheckpoint(str(MODELS / f"{tag}_best.keras"), monitor="val_auc",
                                           mode="max", save_best_only=True),
        tf.keras.callbacks.CSVLogger(str(LOGS / f"{tag}_epochs.csv")),
        EpochLog(str(LOGS / f"{tag}_train.log")),
        TqdmCallback(verbose=1),
    ]
    hist = model.fit(make_ds(train, key, True, aug), validation_data=make_ds(val, key, False),
                     epochs=epochs, class_weight=class_weights(train) if weighted else None,
                     callbacks=cbs, verbose=0)
    print(f"{tag}: {len(hist.history['loss'])} epochs, best epoch {int(np.argmax(hist.history['val_auc'])) + 1}")
    return hist
