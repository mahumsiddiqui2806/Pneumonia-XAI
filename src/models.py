"""Baseline CNN, frozen ResNet50 / EfficientNetB0, and fine-tuning helpers."""
import tensorflow as tf
from tensorflow.keras import layers
from config import IMG_SIZE


def build_cnn(name="cnn"):
    inp = layers.Input((IMG_SIZE, IMG_SIZE, 3))
    x = inp
    for f in (32, 64, 128, 256):
        for _ in range(2):
            x = layers.Conv2D(f, 3, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    return tf.keras.Model(inp, layers.Dense(1, activation="sigmoid")(x), name=name)


def _frozen(backbone_cls, name):
    b = backbone_cls(include_top=False, weights="imagenet", input_shape=(IMG_SIZE, IMG_SIZE, 3))
    b.trainable = False
    i = layers.Input((IMG_SIZE, IMG_SIZE, 3))
    x = b(i, training=False)  # BN in inference mode
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    return tf.keras.Model(i, layers.Dense(1, activation="sigmoid")(x), name=name)


def build_resnet50_frozen(name="resnet50_frozen"):
    return _frozen(tf.keras.applications.ResNet50, name)


def build_effb0_frozen(name="effb0_frozen"):
    return _frozen(tf.keras.applications.EfficientNetB0, name)


def _nested(m):
    return [l for l in m.layers if isinstance(l, tf.keras.Model)][0]


def unfreeze(m, prefixes, new_name):
    """Unfreeze backbone layers whose name starts with `prefixes`; BatchNorm stays frozen."""
    base = _nested(m)
    base.trainable = True
    for l in base.layers:
        l.trainable = l.name.startswith(prefixes) and not isinstance(l, layers.BatchNormalization)
    m._name = new_name
    return m


def finetune_resnet50(ckpt):  # conv5 stage
    return unfreeze(tf.keras.models.load_model(ckpt), ("conv5",), "resnet50_finetune")


def finetune_effb0(ckpt):  # block6, block7, top
    return unfreeze(tf.keras.models.load_model(ckpt), ("block6", "block7", "top_"), "effb0_finetune")
