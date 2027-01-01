"""tf.data pipeline with per-model preprocessing; augmentation in training only."""
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from tensorflow.keras.applications import resnet50, efficientnet
from config import SEED, IMG_SIZE, BATCH, LABEL2ID, SPLITS

augment = tf.keras.Sequential([
    layers.RandomRotation(0.03, fill_mode="constant"),
    layers.RandomTranslation(0.05, 0.05, fill_mode="constant"),
    layers.RandomZoom(0.1, fill_mode="constant"),
    layers.RandomContrast(0.15),
], name="augment")  # no horizontal flip (laterality markers)

PREPROCESS = {
    "cnn": lambda x: x / 255.0,
    "resnet50": resnet50.preprocess_input,
    "effb0": efficientnet.preprocess_input,  # passthrough, expects 0-255
}


def load_splits():
    out = []
    for n in ("train", "val", "test"):
        d = pd.read_csv(SPLITS / f"{n}.csv")
        d["y"] = d["label"].map(LABEL2ID)
        out.append(d)
    return out


def class_weights(train):
    n, n_neg, n_pos = len(train), (train.y == 0).sum(), (train.y == 1).sum()
    return {0: n / (2 * n_neg), 1: n / (2 * n_pos)}


def load_image(path, label):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
    return tf.cast(tf.round(img), tf.uint8), label


def make_ds(df, model_key, training, aug=True):
    prep = PREPROCESS[model_key]
    ds = tf.data.Dataset.from_tensor_slices((df["path"].values, df[["y"]].values.astype("float32")))
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).cache()
    if training:
        ds = ds.shuffle(len(df), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.batch(BATCH)

    def finish(x, y):
        x = tf.cast(x, tf.float32)
        if training and aug:
            x = augment(x, training=True)
        return prep(x), y

    return ds.map(finish, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)
