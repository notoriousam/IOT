# scripts/02_sanity_check.py
"""
Within-dataset grouped cross-validation sanity check.

Verifies that the 21-feature vectors are learnable on CWRU alone,
using StratifiedGroupKFold so no recording leaks across folds.

Usage:
    python scripts/02_sanity_check.py
    python scripts/02_sanity_check.py --data_dir outputs/cwru
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from sklearn.model_selection import StratifiedGroupKFold
    _SPLITTER = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    _SPLITTER_NAME = "StratifiedGroupKFold"
except ImportError:
    from sklearn.model_selection import GroupKFold
    _SPLITTER = GroupKFold(n_splits=5)
    _SPLITTER_NAME = "GroupKFold"

LABELS_3C  = [0, 1, 2]
LABELS_BIN = [0, 1]


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> float:
    recalls = []
    for c in labels:
        m = y_true == c
        if m.sum() == 0:
            continue
        recalls.append(float((y_pred[m] == c).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


def _mlp(hidden: tuple, seed: int = 42) -> MLPClassifier:
    return MLPClassifier(
        hidden_layer_sizes=hidden, activation="relu",
        alpha=1e-4, learning_rate_init=1e-3,
        max_iter=800, early_stopping=True, n_iter_no_change=20,
        random_state=seed,
    )


def run_cv(X: np.ndarray, y: np.ndarray, groups: np.ndarray,
           hidden: tuple, label_set: list[int], tag: str) -> None:
    fold_baccs, cm_sum = [], None

    for fold, (tr, te) in enumerate(
        _SPLITTER.split(X, y, groups), start=1
    ):
        sc = StandardScaler().fit(X[tr])
        clf = _mlp(hidden).fit(sc.transform(X[tr]), y[tr])
        yp = clf.predict(sc.transform(X[te]))

        ba = balanced_accuracy(y[te], yp, label_set)
        cm = confusion_matrix(y[te], yp, labels=label_set)
        fold_baccs.append(ba)
        cm_sum = cm if cm_sum is None else cm_sum + cm

        missing = [c for c in label_set if c not in np.unique(y[te])]
        ms = f"  missing_classes={missing}" if missing else ""
        print(f"  [{tag}] fold {fold:02d}: bAcc={ba:.4f}  n_test={len(te)}{ms}")

    mean_ba = np.mean(fold_baccs)
    std_ba  = np.std(fold_baccs)
    print(f"\n  [{tag}] SUMMARY  bAcc={mean_ba:.4f} ± {std_ba:.4f}")
    print(f"  Confusion matrix (sum):\n{cm_sum}\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="outputs/cwru")
    args = ap.parse_args()

    d = Path(args.data_dir)
    X      = np.load(d / "X.npy")
    y      = np.load(d / "y.npy")
    groups = np.load(d / "groups.npy", allow_pickle=True)

    uniq, cnt = np.unique(y, return_counts=True)
    print(f"Loaded: X={X.shape}  class_counts={ {int(k): int(v) for k, v in zip(uniq, cnt)} }")
    print(f"Splitter: {_SPLITTER_NAME}\n")

    # 3-class
    run_cv(X, y, groups, hidden=(32,), label_set=LABELS_3C,  tag="3-class H/IR/OR")

    # Binary fault detection
    y_bin = (y != 0).astype(np.int64)
    run_cv(X, y_bin, groups, hidden=(16,), label_set=LABELS_BIN, tag="Binary FD")


if __name__ == "__main__":
    main()
