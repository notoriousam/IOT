# scripts/04_experiment.py
"""
Cross-dataset transfer experiment: CWRU → Paderborn.

Replaces the original 04_coral_calib_experiment.py.
Now supports multiple domain adaptation methods and two calibration
selection strategies, addressing three critiques of the original study:

  1. Sampling-rate conflation  →  run with --pad_dir outputs/paderborn_12k
     (built by 01_build_arrays.py --resample_to 12000) to get a clean
     ablation of whether the fs mismatch was the root cause.

  2. Only CORAL tested  →  --methods now accepts: none, coral, tca, finetune
     Results land in the same CSV so 05_report.py can compare all methods.

  3. High variance at low calib fracs  →  --calib_strategy stratified
     selects calibration bearings so each operating-condition group
     (inferred from the group name prefix) is represented before
     duplicating, instead of pure random selection.

CSV columns (one row per seed × method × calib_frac):
    seed, method, calib_strategy, calib_frac,
    n_calib_windows, n_test_windows,
    bacc_3c_source, bacc_3c_mixed,
    bacc_fd_source, bacc_fd_mixed,
    target_damage_type  (artificial | real | mixed)

Usage
-----
    # Quickstart — all methods, stratified calib, native Paderborn rate
    python scripts/04_experiment.py

    # Ablation: resampled Paderborn to match CWRU fs
    python scripts/04_experiment.py --pad_dir outputs/paderborn_12k \\
        --out_csv results/generalisation_results_12k.csv

    # Specific methods only
    python scripts/04_experiment.py --methods coral tca

    # Artificial-damage bearings only (subset experiment)
    python scripts/04_experiment.py --damage_type artificial
"""
from __future__ import annotations

import copy
import csv
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.domain_adaptation import CoralAdapter, TCAAdapter, FineTuneAdapter, NoAdapter

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LABELS_3C  = [0, 1, 2]
LABELS_BIN = [0, 1]

# All methods available in this script
ALL_METHODS = ["none", "coral", "tca", "finetune"]

# Default calib fractions to sweep
DEFAULT_FRACS = [0.10, 0.20, 0.30, 0.50, 0.70]

# Default number of random seeds
DEFAULT_SEEDS = 30


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray,
                      labels: list[int]) -> float:
    recalls = []
    for c in labels:
        m = y_true == c
        if m.sum() == 0:
            continue
        recalls.append(float((y_pred[m] == c).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


# ---------------------------------------------------------------------------
# Balanced subsampling
# ---------------------------------------------------------------------------

def subsample_balanced(X: np.ndarray, y: np.ndarray,
                       max_per_class: int,
                       rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    Randomly downsample each class to at most max_per_class windows.
    Keeps class proportions balanced and results reproducible via rng.
    Groups are not considered here — subsampling is purely for speed.
    """
    idx_keep = []
    for c in np.unique(y):
        idx_c = np.where(y == c)[0]
        if len(idx_c) > max_per_class:
            idx_c = rng.choice(idx_c, size=max_per_class, replace=False)
        idx_keep.append(idx_c)
    idx_all = np.concatenate(idx_keep)
    idx_all = rng.permutation(idx_all)   # shuffle so MLP sees mixed classes
    return X[idx_all], y[idx_all]


# ---------------------------------------------------------------------------
# MLP training helper
# ---------------------------------------------------------------------------

def train_mlp(X: np.ndarray, y: np.ndarray,
              hidden: tuple = (32,),
              max_iter: int = 300,
              seed: int = 42) -> tuple[StandardScaler, MLPClassifier]:
    sc  = StandardScaler().fit(X)
    clf = MLPClassifier(
        hidden_layer_sizes=hidden, activation="relu",
        alpha=1e-4, learning_rate_init=1e-3,
        max_iter=max_iter, early_stopping=True, n_iter_no_change=15,
        random_state=seed,
    ).fit(sc.transform(X), y)
    return sc, clf


# ---------------------------------------------------------------------------
# Calibration set selection
# ---------------------------------------------------------------------------

def _operating_condition(group_name: str) -> str:
    """
    Infer a coarse operating-condition label from the bearing group name.

    Paderborn groups are named like K001, KA01, KI04 etc.  The condition
    (load level / speed) is encoded in the .mat filenames as N09_M07_F10…
    but at the group level we only have the bearing name.  We use the
    bearing's health prefix (K0=healthy, KI=inner, KA=outer) as a proxy
    so stratified selection ensures each fault type is represented.

    For finer control, replace this function with one that reads the
    'damage_type' column from meta.csv.
    """
    n = group_name.upper()
    if n.startswith("K0"):
        return "healthy"
    if n.startswith("KI"):
        return "inner"
    if n.startswith("KA"):
        return "outer"
    return "other"


def select_calibration_groups(
    groups: np.ndarray,
    calib_frac: float,
    strategy: str,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Split unique groups into calibration and test sets.

    Parameters
    ----------
    groups      : array of group labels for every window
    calib_frac  : fraction of unique groups to assign to calibration
    strategy    : 'random' or 'stratified'
    rng         : numpy random Generator (for reproducibility)

    Returns
    -------
    calib_mask, test_mask  : boolean arrays over windows
    """
    unique_groups = np.unique(groups)
    n_groups = len(unique_groups)
    n_calib  = max(1, int(np.round(calib_frac * n_groups)))

    if strategy == "stratified":
        # Group by operating condition, then pick proportionally
        condition_map: dict[str, list[str]] = {}
        for g in unique_groups:
            cond = _operating_condition(g)
            condition_map.setdefault(cond, []).append(g)

        calib_groups: list[str] = []
        # Round-robin across conditions until we have n_calib
        conditions  = sorted(condition_map.keys())
        iterators   = {c: iter(rng.permutation(condition_map[c])) for c in conditions}
        cond_idx    = 0
        while len(calib_groups) < n_calib:
            cond = conditions[cond_idx % len(conditions)]
            try:
                g = next(iterators[cond])
                calib_groups.append(g)
            except StopIteration:
                pass  # condition exhausted; skip
            cond_idx += 1
            if cond_idx > n_calib * len(conditions) + 10:
                break   # safety: avoid infinite loop if groups < n_calib

        calib_set = set(calib_groups[:n_calib])
    else:
        # Pure random
        chosen = rng.choice(unique_groups, size=n_calib, replace=False)
        calib_set = set(chosen)

    test_set = set(unique_groups) - calib_set

    calib_mask = np.array([g in calib_set for g in groups])
    test_mask  = np.array([g in test_set  for g in groups])
    return calib_mask, test_mask


# ---------------------------------------------------------------------------
# Single-run evaluation
# ---------------------------------------------------------------------------

def run_one(
    Xc: np.ndarray, yc: np.ndarray,
    Xp: np.ndarray, yp: np.ndarray, gp: np.ndarray,
    calib_frac: float,
    method: str,
    calib_strategy: str,
    seed: int,
    max_per_class: int | None = None,
) -> dict:
    rng = np.random.default_rng(seed)

    # Split target by groups
    calib_mask, test_mask = select_calibration_groups(
        gp, calib_frac, calib_strategy, rng
    )
    X_calib, y_calib = Xp[calib_mask], yp[calib_mask]
    X_test,  y_test  = Xp[test_mask],  yp[test_mask]

    if X_calib.shape[0] == 0 or X_test.shape[0] == 0:
        return {}

    # Subsample test set for speed (unbiased — group integrity already enforced above)
    if max_per_class is not None:
        X_test, y_test = subsample_balanced(X_test, y_test, max_per_class, rng)

    # Cap calib used for adapter fitting only (not MLP mixed training).
    # Keeps CORAL/TCA kernel matrices tractable regardless of calib_frac.
    MAX_ADAPTER_FIT = 500
    if len(X_calib) > MAX_ADAPTER_FIT:
        idx_fit = rng.choice(len(X_calib), size=MAX_ADAPTER_FIT, replace=False)
        X_calib_fit = X_calib[idx_fit]
    else:
        X_calib_fit = X_calib

    # Derive binary labels after subsampling so all shapes stay consistent
    yc_bin      = (yc     != 0).astype(np.int64)
    y_test_bin  = (y_test != 0).astype(np.int64)
    y_calib_bin = (y_calib != 0).astype(np.int64)

    # Source-only baseline
    sc_src,   clf_src   = train_mlp(Xc, yc,     hidden=(32,), seed=seed)
    sc_src_b, clf_src_b = train_mlp(Xc, yc_bin, hidden=(16,), seed=seed)
    bacc_3c_src = balanced_accuracy(y_test,     clf_src.predict(sc_src.transform(X_test)),     LABELS_3C)
    bacc_fd_src = balanced_accuracy(y_test_bin, clf_src_b.predict(sc_src_b.transform(X_test)), LABELS_BIN)

    # Adapted evaluation
    if method == "finetune":
        ft3 = FineTuneAdapter(clf_src,   sc_src,   X_src=Xc, y_src=yc,     n_extra_iter=200, learning_rate=1e-4)
        ftb = FineTuneAdapter(clf_src_b, sc_src_b, X_src=Xc, y_src=yc_bin, n_extra_iter=150, learning_rate=1e-4)
        ft3.fit(X_calib, y_calib)
        ftb.fit(X_calib, y_calib_bin)
        yhat_mix   = ft3.predict(X_test)
        yhat_mix_b = ftb.predict(X_test)

    else:
        if method == "coral":
            adapter3, adapterb = CoralAdapter(), CoralAdapter()
        elif method == "tca":
            # Subsample Xc for TCA fitting — kernel matrix is O(n^3), so cap at 300.
            # TCA estimates a subspace, not a point statistic; 300 points is sufficient.
            MAX_TCA_FIT = 300
            idx_tca = rng.choice(len(Xc), size=min(MAX_TCA_FIT, len(Xc)), replace=False)
            Xc_tca  = Xc[idx_tca].astype(np.float64)
            Xcf_tca = X_calib_fit[:min(MAX_TCA_FIT, len(X_calib_fit))].astype(np.float64)
            n_comp = min(10, X_calib_fit.shape[1], len(Xcf_tca) - 1, len(Xc_tca) - 1)
            adapter3 = TCAAdapter(n_components=n_comp)
            adapterb = TCAAdapter(n_components=n_comp)
            # Override fit inputs for TCA only
            adapter3.fit(Xc_tca, Xcf_tca)
            adapterb.fit(Xc_tca, Xcf_tca)
        else:
            adapter3, adapterb = NoAdapter(), NoAdapter()

        # 3-class  (TCA already fitted above with subsampled inputs)
        if method != "tca":
            adapter3.fit(Xc, X_calib_fit)
        X_mix3  = np.vstack([adapter3.transform(Xc), adapter3.transform(X_calib)])
        y_mix3  = np.concatenate([yc, y_calib])
        sc3     = StandardScaler().fit(X_mix3)
        _, clf3 = train_mlp(X_mix3, y_mix3, hidden=(32,), seed=seed)
        yhat_mix = clf3.predict(sc3.transform(adapter3.transform(X_test)))

        # Binary FD
        if method != "tca":
            adapterb.fit(Xc, X_calib_fit)
        X_mixb  = np.vstack([adapterb.transform(Xc), adapterb.transform(X_calib)])
        y_mixb  = np.concatenate([yc_bin, y_calib_bin])
        scb     = StandardScaler().fit(X_mixb)
        _, clfb = train_mlp(X_mixb, y_mixb, hidden=(16,), seed=seed)
        yhat_mix_b = clfb.predict(scb.transform(adapterb.transform(X_test)))

    bacc_3c_mix = balanced_accuracy(y_test,     yhat_mix,   LABELS_3C)
    bacc_fd_mix = balanced_accuracy(y_test_bin, yhat_mix_b, LABELS_BIN)

    return {
        "seed":            seed,
        "method":          method,
        "calib_strategy":  calib_strategy,
        "calib_frac":      calib_frac,
        "n_calib_windows": int(X_calib.shape[0]),
        "n_test_windows":  int(X_test.shape[0]),
        "bacc_3c_source":  round(bacc_3c_src, 4),
        "bacc_3c_mixed":   round(bacc_3c_mix, 4),
        "bacc_fd_source":  round(bacc_fd_src, 4),
        "bacc_fd_mixed":   round(bacc_fd_mix, 4),
    }


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

def run_experiment(
    Xc: np.ndarray, yc: np.ndarray,
    Xp: np.ndarray, yp: np.ndarray, gp: np.ndarray,
    methods: list[str],
    calib_fracs: list[float],
    calib_strategy: str,
    n_seeds: int,
    out_csv: Path,
    damage_type: str = "mixed",
    max_per_class: int | None = None,
) -> None:
    """
    Outer loop: seeds × methods × calib_fracs.
    Writes results incrementally to out_csv so progress is not lost on crash.
    """
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "seed", "method", "calib_strategy", "calib_frac",
        "n_calib_windows", "n_test_windows",
        "bacc_3c_source", "bacc_3c_mixed",
        "bacc_fd_source", "bacc_fd_mixed",
        "target_damage_type",
    ]

    total = n_seeds * len(methods) * len(calib_fracs)
    done  = 0
    t0    = time.time()

    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for seed in range(n_seeds):
            for method in methods:
                for frac in calib_fracs:
                    row = run_one(
                        Xc, yc, Xp, yp, gp,
                        calib_frac=frac,
                        method=method,
                        calib_strategy=calib_strategy,
                        seed=seed,
                        max_per_class=max_per_class,
                    )
                    done += 1
                    if not row:
                        print(f"  [SKIP] seed={seed} method={method} frac={frac:.2f} — degenerate split")
                        continue

                    row["target_damage_type"] = damage_type
                    writer.writerow(row)
                    f.flush()

                    elapsed = time.time() - t0
                    eta     = elapsed / done * (total - done) if done else 0
                    print(
                        f"  [{done:4d}/{total}] seed={seed:02d} method={method:8s} "
                        f"frac={frac:.2f}  "
                        f"3c_mix={row['bacc_3c_mixed']:.3f}  "
                        f"fd_mix={row['bacc_fd_mixed']:.3f}  "
                        f"ETA {eta/60:.1f}min"
                    )

    print(f"\nResults saved → {out_csv}  ({done} rows)")


# ---------------------------------------------------------------------------
# *** CONFIGURE EXPERIMENT HERE ***
# ---------------------------------------------------------------------------

# Input directories (produced by 01_build_arrays.py)
CWRU_DIR = Path("outputs/cwru")
PAD_DIR  = Path("outputs/paderborn")       # native 64 kHz features
# PAD_DIR  = Path("outputs/paderborn_12k") # ← swap to run the resampling ablation

# Output CSV
# Auto-named from PAD_DIR so native and resampled results never overwrite each other.
OUT_CSV = Path("results") / f"generalisation_results_{PAD_DIR.name}_stratified.csv"

# Domain adaptation methods to evaluate.
# Options: "none", "coral", "tca", "finetune"
METHODS = ALL_METHODS   # run all; or e.g. ["none", "coral", "finetune"]

# Calibration selection strategy.
# "stratified" — picks one bearing per fault type before duplicating (lower variance)
# "random"     — replicates the original experiment
CALIB_STRATEGY = "stratified"

# Calibration fractions to sweep
CALIB_FRACS = DEFAULT_FRACS   # [0.10, 0.20, 0.30, 0.50, 0.70]

# Number of random seeds
N_SEEDS = DEFAULT_SEEDS   # 30

# Filter Paderborn target to a damage type: "artificial", "real", or None (all)
DAMAGE_TYPE: str | None = None

# Cap the number of windows per class used for MLP training.
# The full Paderborn set has ~1.15M windows — far more than needed.
# 5000 per class gives fast, stable training with negligible accuracy loss.
# Set to None to use all windows (slow — not recommended).
MAX_WINDOWS_PER_CLASS: int | None = 2_000

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    cwru_dir = CWRU_DIR
    pad_dir  = PAD_DIR

    Xc = np.load(cwru_dir / "X.npy")
    yc = np.load(cwru_dir / "y.npy")

    Xp_full = np.load(pad_dir / "X.npy")
    yp_full = np.load(pad_dir / "y.npy")
    gp_full = np.load(pad_dir / "groups.npy", allow_pickle=True)

    print("Loaded:")
    uc, cc = np.unique(yc, return_counts=True)
    up, cp = np.unique(yp_full, return_counts=True)
    print(f"  CWRU      X={Xc.shape}  class_counts={ {int(k):int(v) for k,v in zip(uc,cc)} }")
    print(f"  Paderborn X={Xp_full.shape}  class_counts={ {int(k):int(v) for k,v in zip(up,cp)} }")

    # Subsample Paderborn at load time — keeps group structure intact but caps
    # windows per bearing so calib/test splits stay fast regardless of frac.
    # 3000/class total → ~1500 test + ~1500 calib at 50/50 split, scaling down
    # gracefully. This is the primary runtime fix.
    PAD_WINDOWS_PER_CLASS = 3_000
    rng_pad = np.random.default_rng(1)
    keep_idx = []
    for c in np.unique(yp_full):
        idx_c = np.where(yp_full == c)[0]
        if len(idx_c) > PAD_WINDOWS_PER_CLASS:
            idx_c = rng_pad.choice(idx_c, size=PAD_WINDOWS_PER_CLASS, replace=False)
        keep_idx.append(idx_c)
    keep_idx = np.concatenate(keep_idx)
    Xp_full = Xp_full[keep_idx]
    yp_full = yp_full[keep_idx]
    gp_full = gp_full[keep_idx]
    up2, cp2 = np.unique(yp_full, return_counts=True)
    print(f"  Paderborn subsampled: X={Xp_full.shape}  class_counts={ {int(k):int(v) for k,v in zip(up2,cp2)} }")

    # Optional damage-type filter
    damage_label = "mixed"
    Xp, yp, gp = Xp_full, yp_full, gp_full

    if DAMAGE_TYPE is not None:
        import pandas as pd
        meta_path = pad_dir / "meta.csv"
        meta = pd.read_csv(meta_path)
        keep_mask = ((meta["damage_type"] == DAMAGE_TYPE) |
                     (meta["damage_type"] == "healthy")).values
        Xp, yp, gp = Xp_full[keep_mask], yp_full[keep_mask], gp_full[keep_mask]
        damage_label = DAMAGE_TYPE
        up2, cp2 = np.unique(yp, return_counts=True)
        print(f"  Filtered to damage_type={DAMAGE_TYPE}  "
              f"class_counts={ {int(k):int(v) for k,v in zip(up2,cp2)} }")

    out_csv = OUT_CSV
    # Append damage type to filename if filtering
    if DAMAGE_TYPE is not None:
        out_csv = out_csv.with_name(
            out_csv.stem + f"_{DAMAGE_TYPE}" + out_csv.suffix
        )

    # Subsample source (CWRU) once — reused across all trials
    # This is the main training bottleneck; 5k/class is more than sufficient
    if MAX_WINDOWS_PER_CLASS is not None:
        rng_src = np.random.default_rng(999)
        Xc, yc = subsample_balanced(Xc, yc, MAX_WINDOWS_PER_CLASS, rng_src)
        print(f"  CWRU subsampled to {MAX_WINDOWS_PER_CLASS} windows/class: {Xc.shape}")

    print(f"\nExperiment config:")
    print(f"  methods         : {METHODS}")
    print(f"  calib_strategy  : {CALIB_STRATEGY}")
    print(f"  calib_fracs     : {CALIB_FRACS}")
    print(f"  n_seeds         : {N_SEEDS}")
    print(f"  damage_type     : {damage_label}")
    print(f"  output          : {out_csv}")
    print(f"  total trials    : {N_SEEDS * len(METHODS) * len(CALIB_FRACS)}\n")

    run_experiment(
        Xc, yc, Xp, yp, gp,
        methods=METHODS,
        calib_fracs=CALIB_FRACS,
        calib_strategy=CALIB_STRATEGY,
        n_seeds=N_SEEDS,
        out_csv=out_csv,
        damage_type=damage_label,
        max_per_class=MAX_WINDOWS_PER_CLASS,
    )


if __name__ == "__main__":
    main()