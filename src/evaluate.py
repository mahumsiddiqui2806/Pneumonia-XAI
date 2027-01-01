"""Final TEST evaluation: run once, after all training decisions are made."""
import gc, os
import numpy as np, pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, confusion_matrix, roc_curve
from config import MODELS, LOGS, FIGS, MODEL_LIST
from data import make_ds


def mets(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(acc=(tp + tn) / len(y), precision=tp / max(tp + fp, 1), recall=tp / (tp + fn),
                specificity=tn / (tn + fp), f1=2 * tp / (2 * tp + fp + fn), fn=fn, fp=fp)


def auc_ci(y, p, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) == 2:
            out.append(roc_auc_score(y[i], p[i]))
    return np.percentile(out, [2.5, 97.5])


def evaluate_all(val, test):
    yv, yt = val.y.values, test.y.values
    rows, preds, rocs = [], pd.DataFrame({"path": test.path, "y": yt}), {}
    for tag, key in MODEL_LIST:
        f = MODELS / f"{tag}_best.keras"
        if not f.exists():
            print("SKIP (missing):", tag); continue
        m = tf.keras.models.load_model(f)
        pv = m.predict(make_ds(val, key, False), verbose=0).ravel()
        pt = m.predict(make_ds(test, key, False), verbose=0).ravel()
        del m; tf.keras.backend.clear_session(); gc.collect()
        fpr, tpr, thr = roc_curve(yv, pv)
        t_star = float(thr[np.argmax(tpr - fpr)])  # Youden-J threshold from VALIDATION only
        lo, hi = auc_ci(yt, pt)
        for tname, t in (("0.5", 0.5), ("val-tuned", t_star)):
            r = mets(yt, pt, t)
            r.update(model=tag, threshold=f"{t:.2f} ({tname})", auc=roc_auc_score(yt, pt), auc_lo=lo, auc_hi=hi)
            rows.append(r)
        preds[tag] = pt
        rocs[tag] = roc_curve(yt, pt)[:2]
    cols = ["model", "threshold", "auc", "auc_lo", "auc_hi", "acc", "precision", "recall",
            "specificity", "f1", "fn", "fp"]
    res = pd.DataFrame(rows)[cols]
    res.to_csv(LOGS / "final_test_results.csv", index=False)
    preds.to_csv(LOGS / "test_predictions.csv", index=False)
    print(res.round(4).to_string(index=False))

    plt.figure(figsize=(6, 5))
    for tag, (f_, t_) in rocs.items():
        plt.plot(f_, t_, label=tag)
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("Test ROC curves"); plt.legend(fontsize=7)
    plt.savefig(FIGS / "test_roc_all.png", dpi=300, bbox_inches="tight")
    return res
