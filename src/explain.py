"""Grad-CAM, LIME and masking probes for the fine-tuned ResNet50 (chosen before test evaluation)."""
import numpy as np, pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, confusion_matrix
from tensorflow.keras.applications import resnet50
from config import MODELS, LOGS, FIGS, IMG_SIZE, BORDER_FRAC
from data import load_image

TAG = "resnet50_finetune"


def load():
    model = tf.keras.models.load_model(MODELS / f"{TAG}_best.keras")
    base = [l for l in model.layers if isinstance(l, tf.keras.Model)][0]
    feat = tf.keras.Model(base.input, base.get_layer("conv5_block3_out").output)
    return model, feat


def gradcam(model, feat, img_u8):
    W, b = model.layers[-1].kernel, model.layers[-1].bias  # score = pre-sigmoid logit
    x = resnet50.preprocess_input(tf.cast(img_u8, tf.float32)[None])
    with tf.GradientTape() as tape:
        f = feat(x, training=False)
        tape.watch(f)
        z = tf.matmul(tf.reduce_mean(f, axis=[1, 2]), W) + b
    g = tape.gradient(z, f)
    w = tf.reduce_mean(g, axis=[1, 2], keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(w * f, axis=-1))[0].numpy()
    cam = tf.image.resize(cam[..., None], (IMG_SIZE, IMG_SIZE)).numpy()[..., 0]
    return cam / (cam.max() + 1e-8), float(tf.sigmoid(z)[0, 0])


def border_frac(cam, m=BORDER_FRAC):
    k = int(m * IMG_SIZE)
    mask = np.ones_like(cam, bool); mask[k:-k, k:-k] = False
    return cam[mask].sum() / (cam.sum() + 1e-8)


def groups_from_predictions():
    P = pd.read_csv(LOGS / "test_predictions.csv")
    P["p"] = P[TAG]; P["pred"] = (P.p >= 0.5).astype(int)
    return {"False positive": P[(P.y == 0) & (P.pred == 1)], "True negative": P[(P.y == 0) & (P.pred == 0)],
            "True positive": P[(P.y == 1) & (P.pred == 1)], "False negative": P[(P.y == 1) & (P.pred == 0)]}


def run_gradcam(model, feat, groups):
    for name, d in groups.items():
        bf = [border_frac(gradcam(model, feat, load_image(p, 0.0)[0])[0]) for p in d.path]
        print(f"{name:15s} n={len(d):3d} | border CAM share mean={np.mean(bf):.3f}")
    N = {"False positive": 8, "True negative": 4, "True positive": 4, "False negative": 2}
    sel = [(nm, r) for nm, d in groups.items() for _, r in d.sample(min(len(d), N[nm]), random_state=42).iterrows()]
    cols = 6; rows = int(np.ceil(len(sel) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(3 * cols, 3.1 * rows))
    for a in ax.ravel(): a.axis("off")
    for a, (nm, r) in zip(ax.ravel(), sel):
        img = load_image(r.path, 0.0)[0]
        cam, p = gradcam(model, feat, img)
        a.imshow(img.numpy()); a.imshow(cam, cmap="jet", alpha=0.4)
        a.set_title(f"{nm}\np(pneumonia)={p:.2f}", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGS / f"gradcam_{TAG}.png", dpi=300, bbox_inches="tight")


def run_lime(model, groups):
    from lime import lime_image
    from skimage.segmentation import mark_boundaries

    def clf_fn(imgs):
        p = model.predict(resnet50.preprocess_input(imgs.astype("float32")), batch_size=64, verbose=0).ravel()
        return np.stack([1 - p, p], axis=1)

    explainer = lime_image.LimeImageExplainer(random_state=42)
    N = {"False positive": 3, "True negative": 2, "True positive": 2}
    sel = [(nm, r) for nm, d in groups.items() if nm in N for _, r in d.sample(N[nm], random_state=42).iterrows()]
    kk = int(BORDER_FRAC * IMG_SIZE)
    frame = np.ones((IMG_SIZE, IMG_SIZE), bool); frame[kk:-kk, kk:-kk] = False
    fig, ax = plt.subplots(2, len(sel), figsize=(3 * len(sel), 6.2))
    for j, (nm, r) in enumerate(sel):
        img = load_image(r.path, 0.0)[0].numpy()
        exp = explainer.explain_instance(img, clf_fn, labels=(1,), hide_color=0, num_samples=1000,
                                         batch_size=64, random_seed=42)
        t, m = exp.get_image_and_mask(1, positive_only=True, num_features=5, hide_rest=False)
        print(f"{nm:15s} p={r.p:.2f} | top-5 regions in outer frame: {frame[m > 0].mean():.2f}")
        ax[0, j].imshow(img); ax[0, j].set_title(f"{nm}\np={r.p:.2f}", fontsize=8)
        ax[1, j].imshow(mark_boundaries(t / 255.0, m)); ax[1, j].set_title("LIME: top-5 regions", fontsize=8)
    for a in ax.ravel(): a.axis("off")
    plt.tight_layout()
    plt.savefig(FIGS / f"lime_{TAG}.png", dpi=300, bbox_inches="tight")


def run_masking(model, test):
    X = np.stack([load_image(p, 0.0)[0].numpy() for p in test.path]); y = test.y.values
    k = int(BORDER_FRAC * IMG_SIZE)
    mean = X.mean(axis=(1, 2, 3), keepdims=True).astype(np.uint8)

    def keep_center(X, fill=None):  # frame masked, lungs kept
        Z = (np.broadcast_to(mean, X.shape).copy() if fill is None else np.full_like(X, fill))
        Z[:, k:-k, k:-k] = X[:, k:-k, k:-k]; return Z

    def keep_border(X, fill=None):  # centre masked, frame kept
        Z = X.copy()
        Z[:, k:-k, k:-k] = (np.broadcast_to(mean, X.shape)[:, k:-k, k:-k] if fill is None else fill)
        return Z

    def predict(Z):
        ds = tf.data.Dataset.from_tensor_slices(Z).batch(32).map(lambda x: resnet50.preprocess_input(tf.cast(x, tf.float32)))
        return model.predict(ds, verbose=0).ravel()

    rows, probs = [], {}
    for name, Z in [("original", X), ("frame masked, mean fill", keep_center(X)),
                    ("center masked, mean fill", keep_border(X)),
                    ("frame masked, const 127", keep_center(X, 127)),
                    ("center masked, const 127", keep_border(X, 127))]:
        p = predict(Z); probs[name] = p
        tn, fp, fn, tp = confusion_matrix(y, (p >= 0.5).astype(int)).ravel()
        rows.append(dict(variant=name, auc=roc_auc_score(y, p), recall=tp / (tp + fn), specificity=tn / (tn + fp),
                         mean_p_normal=p[y == 0].mean(), frac_pred_pneumonia=(p >= 0.5).mean()))
    res = pd.DataFrame(rows).round(4)
    res.to_csv(LOGS / "masking_results_repro.csv", index=False)
    print(res.to_string(index=False))
