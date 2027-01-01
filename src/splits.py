"""Patient-level, leakage-controlled splits (StratifiedGroupKFold, MD5 de-duplication)."""
import glob, hashlib, os, re
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from config import SEED, SPLITS


def patient_id(path):
    """Patient ID inferred from the file name (person<ID>_... or IM-<ID>...)."""
    name = os.path.basename(path)
    m = re.match(r"(person\d+)_", name)
    if m:
        return m.group(1)
    m = re.search(r"IM-(\d+)", name)
    return "IM" + m.group(1) if m else name


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def build_index(root):
    rows = []
    for split in ("train", "val", "test"):
        for cls in ("NORMAL", "PNEUMONIA"):
            for p in glob.glob(f"{root}/{split}/{cls}/*"):
                if p.lower().endswith((".jpeg", ".jpg", ".png")):
                    rows.append((p, split, cls))
    df = pd.DataFrame(rows, columns=["path", "split", "label"])
    df["group"] = df["path"].map(patient_id)
    return df


def make_splits(root, n_folds=7):
    df = build_index(root)
    pool = df[df.split != "test"].reset_index(drop=True)
    test = df[df.split == "test"].reset_index(drop=True)
    pool["md5"], test["md5"] = pool.path.map(md5), test.path.map(md5)

    # drop pool images of patients that also appear in the official test set, and exact duplicates
    pool = pool[~pool.group.isin(set(test.group))].drop_duplicates(subset="md5").reset_index(drop=True)

    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    tr, va = next(sgkf.split(pool, pool.label, groups=pool.group))
    train, val = pool.iloc[tr].reset_index(drop=True), pool.iloc[va].reset_index(drop=True)

    assert not set(train.group) & set(val.group), "train/val patient overlap"
    assert not set(pool.group) & set(test.group), "pool/test patient overlap"
    assert not set(train.md5) & set(val.md5), "train/val duplicate images"
    assert not set(pool.md5) & set(test.md5), "pool/test duplicate images"

    for name, d in (("train", train), ("val", val), ("test", test)):
        d[["path", "label", "group"]].to_csv(SPLITS / f"{name}.csv", index=False)
        print(name, len(d), d.label.value_counts().to_dict())
    return train, val, test
