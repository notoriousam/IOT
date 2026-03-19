# scripts/01_build_arrays.py
"""
Build feature arrays for CWRU and Paderborn datasets.

Outputs (per dataset):
    outputs/<dataset>/X.npy       float32  (N, 21)
    outputs/<dataset>/y.npy       int64    (N,)
    outputs/<dataset>/groups.npy  object   (N,)
    outputs/<dataset>/meta.csv    aligned row-by-row

NEW: --resample_to flag
    When building Paderborn arrays, optionally resample each raw vibration
    signal to a target sampling rate (e.g. 12000 Hz to match CWRU) BEFORE
    feature extraction.  This ensures all 21 features have the same physical
    meaning across both datasets, isolating domain shift from sampling-rate
    conflation.

    python 01_build_arrays.py --dataset paderborn --pad_root /p2 --resample_to 12000
    # outputs saved to outputs/paderborn_12k/

Usage:
    python 01_build_arrays.py --dataset cwru --cwru_root /path/to/CWRU
    python 01_build_arrays.py --dataset paderborn --pad_root /path/to/Paderborn
    python 01_build_arrays.py --dataset paderborn --pad_root /path/to/Paderborn --resample_to 12000
    python 01_build_arrays.py --dataset both --cwru_root /p1 --pad_root /p2
    python 01_build_arrays.py --dataset both --cwru_root /p1 --pad_root /p2 --resample_to 12000
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from math import gcd

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.features_common import extract_features_21

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
FS_CWRU      = 12_000   # Hz
FS_PADERBORN = 64_000   # Hz  (HostService raster, vibration_1 channel)
WIN          = 2_048
HOP          = 512
MIN_LEN      = WIN + 1


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _resample_signal(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    """
    Resample x from fs_in to fs_out using a polyphase filter.
    Uses the reduced fraction up/down to minimise intermediate buffer size.
    Returns float32.
    """
    if fs_in == fs_out:
        return x.astype(np.float32)
    common = gcd(fs_out, fs_in)
    up   = fs_out // common
    down = fs_in  // common
    return resample_poly(x, up, down).astype(np.float32)


def _sliding_windows(x: np.ndarray, win: int, hop: int) -> np.ndarray:
    n = x.size
    if n < win:
        return np.empty((0, win), dtype=np.float32)
    nwin = 1 + (n - win) // hop
    out  = np.empty((nwin, win), dtype=np.float32)
    for i in range(nwin):
        s = i * hop
        out[i] = x[s : s + win]
    return out


def _save_arrays(out_dir: Path, X: np.ndarray, y: np.ndarray,
                 groups: np.ndarray, meta_rows: list[dict]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X.npy",      X)
    np.save(out_dir / "y.npy",      y)
    np.save(out_dir / "groups.npy", groups)

    with (out_dir / "meta.csv").open("w", newline="") as f:
        if meta_rows:
            w = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
            w.writeheader()
            w.writerows(meta_rows)

    counts = {int(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))}
    print(f"  Saved → {out_dir}")
    print(f"    X: {X.shape}   y: {y.shape}   class_counts: {counts}")
    print(f"    unique_groups: {len(np.unique(groups))}")


# ---------------------------------------------------------------------------
# CWRU builder  (source: .npz files, label from filename)
# ---------------------------------------------------------------------------

def _cwru_label(name: str) -> int | None:
    """
    Infer label from CWRU NumPy filenames, e.g.:
        1730_Normal.npz          → 0  healthy
        1730_IR_7_DE12.npz       → 1  inner race
        1730_OR@3_7_DE12.npz     → 2  outer race
        1730_OR@6_7_FE.npz       → 2  outer race
        1730_B_7_DE12.npz        → None  ball (excluded)

    Uses the second underscore-delimited token (after stripping the RPM
    prefix and the .npz suffix) so that 'Normal' and 'OR' are not
    confused with substrings inside other tokens.
    """
    stem   = Path(name).stem          # e.g. "1730_IR_7_DE12"
    parts  = stem.split("_")          # ["1730", "IR", "7", "DE12"]

    # parts[1] is the fault token: Normal, IR, OR@3, OR@6, OR@12, B
    if len(parts) < 2:
        return None
    token = parts[1].upper()

    if token == "NORMAL":
        return 0
    if token == "IR":
        return 1
    if token.startswith("OR"):
        return 2
    if token == "B":
        return None   # ball fault — excluded for 3-class H/IR/OR study
    return None       # unknown


def _cwru_first_1d(npz: np.lib.npyio.NpzFile) -> np.ndarray | None:
    best, best_len = None, 0
    for k in npz.files:
        a = np.asarray(npz[k]).squeeze()
        if a.ndim != 1 or a.dtype.kind not in "iuf" or a.size < MIN_LEN:
            continue
        if a.size > best_len:
            best, best_len = a.astype(np.float32), a.size
    return best


def build_cwru(root: Path, out_dir: Path) -> None:
    print(f"\n[CWRU] scanning {root} ...")
    mat_files = sorted(root.rglob("*.npz"))
    if not mat_files:
        raise FileNotFoundError(f"No .npz files under {root}")

    X_rows, y_rows, g_rows, meta_rows = [], [], [], []
    skipped = 0

    for fp in mat_files:
        label = _cwru_label(fp.name)
        if label is None:
            skipped += 1
            continue

        try:
            npz = np.load(fp, allow_pickle=True)
            sig = _cwru_first_1d(npz)
            npz.close()
        except Exception:
            skipped += 1
            continue

        if sig is None:
            skipped += 1
            continue

        sig = sig - sig.mean()
        windows = _sliding_windows(sig, WIN, HOP)
        if windows.shape[0] == 0:
            skipped += 1
            continue

        group = fp.stem   # one group per recording file
        for w in windows:
            X_rows.append(extract_features_21(w, FS_CWRU))
            y_rows.append(label)
            g_rows.append(group)
            meta_rows.append({"file": str(fp), "group": group, "label": label})

    if not X_rows:
        raise RuntimeError("No CWRU windows extracted — check root path and file naming.")

    if skipped:
        print(f"  Skipped {skipped} files (unknown label / unreadable / too short)")

    _save_arrays(
        out_dir,
        np.vstack(X_rows).astype(np.float32),
        np.array(y_rows,  dtype=np.int64),
        np.array(g_rows,  dtype=object),
        meta_rows,
    )


# ---------------------------------------------------------------------------
# Paderborn builder
# ---------------------------------------------------------------------------

# From Lessmeier et al. (2016) Tables 4 & 5
_PAD_ARTIFICIAL = {
    "KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09",
    "KI01", "KI03", "KI05", "KI07", "KI08",
}
_PAD_REAL = {
    "KA04", "KA15", "KA16", "KA22", "KA30",
    "KI04", "KI14", "KI16", "KI17", "KI18", "KI21",
}


def _pad_damage_type(folder_name: str) -> str:
    if folder_name.upper().startswith("K0"):
        return "healthy"
    if folder_name in _PAD_ARTIFICIAL:
        return "artificial"
    if folder_name in _PAD_REAL:
        return "real"
    return "unknown"


def _pad_label(folder_name: str) -> int | None:
    n = folder_name.upper()
    if n.startswith("K0"):
        return 0   # healthy
    if n.startswith("KI"):
        return 1   # inner race
    if n.startswith("KA"):
        return 2   # outer race
    return None    # KB*** (ball) or unknown → skip


def _pad_load_vibration(mat_path: Path) -> np.ndarray | None:
    """
    Extract vibration_1 signal from a Paderborn .mat file.
    Returns raw float32 signal at the native 64 kHz rate.
    Resampling (if requested) is done in build_paderborn().
    """
    try:
        d = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    except Exception:
        return None

    keys = [k for k in d.keys() if not k.startswith("__")]
    if not keys:
        return None
    s = d[keys[0]]

    Y = getattr(s, "Y", None)
    if Y is None or not (isinstance(Y, np.ndarray) and Y.dtype == object):
        return None

    sig = None
    try:
        data = getattr(Y.ravel()[6], "Data", None)
        if isinstance(data, np.ndarray) and data.squeeze().ndim == 1:
            sig = data.squeeze().astype(np.float32)
    except (IndexError, AttributeError):
        pass

    if sig is None:
        for ch in Y.ravel():
            name = getattr(ch, "Name", "")
            if isinstance(name, str) and "vibration_1" in name.lower():
                data = getattr(ch, "Data", None)
                if isinstance(data, np.ndarray) and data.squeeze().ndim == 1:
                    sig = data.squeeze().astype(np.float32)
                    break

    if sig is None or sig.size < MIN_LEN:
        return None

    return sig


def build_paderborn(root: Path, out_dir: Path,
                    resample_to: int | None = None) -> None:
    """
    Build Paderborn feature arrays.

    Parameters
    ----------
    root        : path to the Paderborn dataset root (contains K001, KA01, ... dirs)
    out_dir     : where to save X.npy / y.npy / groups.npy / meta.csv
    resample_to : if not None, resample each signal from FS_PADERBORN (64 kHz)
                  to this rate before feature extraction.  Use 12000 to match CWRU.
                  Features are then extracted with fs=resample_to so that all
                  spectral bands have the same physical meaning as CWRU features.
    """
    fs_extract = resample_to if resample_to is not None else FS_PADERBORN

    if resample_to is not None:
        print(f"\n[Paderborn] scanning {root} ...")
        print(f"  Resampling: {FS_PADERBORN} Hz → {resample_to} Hz before feature extraction")
    else:
        print(f"\n[Paderborn] scanning {root} ...")
        print(f"  No resampling — extracting features at native {FS_PADERBORN} Hz")

    bearing_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if not bearing_dirs:
        raise FileNotFoundError(f"No subdirectories found under {root}")

    X_rows, y_rows, g_rows, meta_rows = [], [], [], []
    skipped_files    = 0
    skipped_bearings = 0

    for bearing_dir in bearing_dirs:
        label = _pad_label(bearing_dir.name)
        if label is None:
            print(f"  Skipping bearing {bearing_dir.name} (ball fault or unknown)")
            skipped_bearings += 1
            continue

        group       = bearing_dir.name
        damage_type = _pad_damage_type(bearing_dir.name)
        mat_files   = sorted(bearing_dir.glob("*.mat"))

        if not mat_files:
            skipped_bearings += 1
            continue

        bearing_windows = 0
        for fp in mat_files:
            sig = _pad_load_vibration(fp)
            if sig is None:
                skipped_files += 1
                continue

            # ---- optional resampling ----
            if resample_to is not None:
                sig = _resample_signal(sig, FS_PADERBORN, resample_to)

            sig = sig - sig.mean()
            windows = _sliding_windows(sig, WIN, HOP)
            if windows.shape[0] == 0:
                skipped_files += 1
                continue

            for w in windows:
                X_rows.append(extract_features_21(w, fs_extract))
                y_rows.append(label)
                g_rows.append(group)
                meta_rows.append({
                    "file":        str(fp),
                    "group":       group,
                    "label":       label,
                    "damage_type": damage_type,
                    "fs_extract":  fs_extract,
                })
            bearing_windows += windows.shape[0]

        print(
            f"  {bearing_dir.name}  label={label}  damage_type={damage_type}"
            f"  files={len(mat_files)}  windows={bearing_windows}"
        )

    if not X_rows:
        raise RuntimeError("No Paderborn windows extracted — check root path.")

    if skipped_files:
        print(f"  Skipped {skipped_files} .mat files (unreadable / no vibration channel / too short)")
    if skipped_bearings:
        print(f"  Skipped {skipped_bearings} bearing folders (ball fault or no .mat files)")

    _save_arrays(
        out_dir,
        np.vstack(X_rows).astype(np.float32),
        np.array(y_rows,  dtype=np.int64),
        np.array(g_rows,  dtype=object),
        meta_rows,
    )


# ---------------------------------------------------------------------------
# *** CONFIGURE THESE PATHS BEFORE RUNNING ***
# ---------------------------------------------------------------------------

CWRU_ROOT   = Path(r"S:\IOT\CWRU_Bearing_NumPy-main\CWRU_Bearing_NumPy-main\Data")
PAD_ROOT    = Path(r"S:\IOT\paderborn")               # root containing K001/, KA01/, etc.
OUT_ROOT    = Path("outputs")

# Set to 12000 to also build a resampled Paderborn array at CWRU's sample rate.
# This produces outputs/paderborn_12k/ alongside outputs/paderborn/ and lets
# you run the sampling-rate ablation in 04_experiment.py.
# Set to None to skip resampling (just builds native 64 kHz features).
RESAMPLE_TO = 12_000   # Hz  (None to disable)

# Which datasets to build: "cwru", "paderborn", or "both"
DATASET = "both"

# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    out_root = OUT_ROOT

    if DATASET in ("cwru", "both"):
        build_cwru(CWRU_ROOT, out_root / "cwru")

    if DATASET in ("paderborn", "both"):
        # Always build the native-rate version (baseline)
        build_paderborn(PAD_ROOT, out_root / "paderborn", resample_to=None)

        # Also build the resampled version for the ablation experiment
        if RESAMPLE_TO is not None:
            khz_tag = f"{RESAMPLE_TO // 1000}k"
            build_paderborn(PAD_ROOT, out_root / f"paderborn_{khz_tag}",
                            resample_to=RESAMPLE_TO)

    print("\nDone.")


if __name__ == "__main__":
    main()