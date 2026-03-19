# scripts/03_transfer_baselines.py
"""
Naive cross-dataset transfer baselines (no domain adaptation).

Reports:
  - Train CWRU → Test Paderborn  (3-class + binary FD)

These numbers form the "no-adaptation" lower bound for the
full experiment in script 04.

Usage:
    python scripts/03_transfer_baselines.py
    python scripts/03_transfer_baselines.py --cwru_dir outputs/cwru --pad_dir outputs/paderborn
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


def train_mlp(X: np.ndarray, y: np.ndarray, hidden: tuple = (32,),
              max_iter: int = 800, seed: int = 42):
    sc = StandardScaler().fit(X)
    clf = MLPClassifier(
        hidden_layer_sizes=hidden, activation="relu",
        alpha=1e-4, learning_rate_init=1e-3,
        max_iter=max_iter, early_stopping=True, n_iter_no_change=20,
        random_state=seed,
    ).fit(sc.transform(X), y)
    return sc, clf


def _print_result(title: str, y_true: np.ndarray, y_pred: np.ndarray,
                  labels: list[int]) -> None:
    ba = balanced_accuracy(y_true, y_pred, labels)
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(f"  Balanced accuracy : {ba:.4f}")
    print(f"  Confusion matrix  (rows=true, cols=pred):")
    _print_cm(cm, labels)
    if len(labels) == 3:
        label_names = {0: "Healthy", 1: "IR", 2: "OR"}
        print("  Per-class recall:")
        for c in labels:
            m = y_true == c
            rec = float((y_pred[m] == c).mean()) if m.sum() else float("nan")
            n   = int(m.sum())
            print(f"    class {c} ({label_names[c]:7s}): recall={rec:.4f}  n={n}")


def _print_cm(cm: np.ndarray, labels: list[int]) -> None:
    header = "       " + "  ".join(f"P{c}" for c in labels)
    print(f"  {header}")
    for i, row in enumerate(cm):
        row_str = "  ".join(f"{v:5d}" for v in row)
        print(f"  T{labels[i]} |  {row_str}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwru_dir", default="outputs/cwru")
    ap.add_argument("--pad_dir",  default="outputs/paderborn")
    ap.add_argument("--seed",     type=int, default=42)
    args = ap.parse_args()

    Xc = np.load(Path(args.cwru_dir) / "X.npy")
    yc = np.load(Path(args.cwru_dir) / "y.npy")
    Xp = np.load(Path(args.pad_dir)  / "X.npy")
    yp = np.load(Path(args.pad_dir)  / "y.npy")

    print("Loaded:")
    uc, cc = np.unique(yc, return_counts=True)
    up, cp = np.unique(yp, return_counts=True)
    print(f"  CWRU       X={Xc.shape}  class_counts={ {int(k): int(v) for k, v in zip(uc, cc)} }")
    print(f"  Paderborn  X={Xp.shape}  class_counts={ {int(k): int(v) for k, v in zip(up, cp)} }")

    # ---- 3-class transfer ----
    sc3, clf3 = train_mlp(Xc, yc, hidden=(32,), max_iter=800, seed=args.seed)
    yhat3 = clf3.predict(sc3.transform(Xp))
    _print_result(
        "Transfer  CWRU → Paderborn  |  3-class (H / IR / OR)",
        yp, yhat3, LABELS_3C,
    )

    # ---- Binary FD transfer ----
    yc_bin = (yc != 0).astype(np.int64)
    yp_bin = (yp != 0).astype(np.int64)

    scb, clfb = train_mlp(Xc, yc_bin, hidden=(16,), max_iter=600, seed=args.seed)
    yhatb = clfb.predict(scb.transform(Xp))
    _print_result(
        "Transfer  CWRU → Paderborn  |  Binary FD (Healthy vs Fault)",
        yp_bin, yhatb, LABELS_BIN,
    )


if __name__ == "__main__":
    main()
