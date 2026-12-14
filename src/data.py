import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_flows_csv(path, label_col="Label", benign_label="BENIGN",
                   max_rows_per_class=50_000, seed=0):
    """Load a CIC-style flow CSV. Returns (X: float32 array, y: 0 benign / 1 attack, names).

    Column names in CIC files often have leading spaces, so they are stripped.
    Rows with NaN/inf are dropped. Each class is subsampled to max_rows_per_class.
    Document how you sampled in your README.
    """
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    labels = df[label_col].astype(str).str.strip()
    feats = df.drop(columns=[label_col]).select_dtypes(include=[np.number])
    feats = feats.replace([np.inf, -np.inf], np.nan)
    keep = feats.notna().all(axis=1)
    feats, labels = feats[keep], labels[keep]
    y = (labels != benign_label).astype(int).to_numpy()

    rng = np.random.default_rng(seed)
    idx = []
    for cls in (0, 1):
        cls_idx = np.where(y == cls)[0]
        if len(cls_idx) > max_rows_per_class:
            cls_idx = rng.choice(cls_idx, max_rows_per_class, replace=False)
        idx.append(cls_idx)
    idx = np.concatenate(idx)
    return feats.to_numpy(dtype=np.float32)[idx], y[idx], list(feats.columns)


def synthetic_flows(n_benign=6000, n_attack=2000, n_features=18, seed=0):
    """PLACEHOLDER data for smoke-testing the pipeline only. Never report results from it."""
    rng = np.random.default_rng(seed)
    benign = rng.normal(0.0, 1.0, (n_benign, n_features))
    shift = rng.normal(0.0, 1.5, n_features)
    attack = rng.normal(0.0, 1.0, (n_attack, n_features)) * 1.3 + shift
    X = np.vstack([benign, attack]).astype(np.float32)
    y = np.concatenate([np.zeros(n_benign), np.ones(n_attack)]).astype(int)
    return X, y, [f"f{i}" for i in range(n_features)]


def make_splits(X, y, seed=0):
    """Benign -> train/val/test (60/20/20). All attacks go to the test set.

    The scaler is fit on benign TRAIN only. Returns scaled arrays plus
    per-feature bounds (min/max over all data, in scaled space) used to keep
    adversarial samples inside the observed feature range.
    """
    Xb, Xa = X[y == 0], X[y == 1]
    b_train, b_rest = train_test_split(Xb, test_size=0.4, random_state=seed)
    b_val, b_test = train_test_split(b_rest, test_size=0.5, random_state=seed)

    scaler = StandardScaler().fit(b_train)
    s = lambda a: scaler.transform(a).astype(np.float32)
    out = dict(train=s(b_train), val=s(b_val), test_benign=s(b_test), test_attack=s(Xa))
    all_scaled = np.vstack([out["train"], out["val"], out["test_benign"], out["test_attack"]])
    out["lo"], out["hi"] = all_scaled.min(axis=0), all_scaled.max(axis=0)
    out["scaler"] = scaler
    return out
