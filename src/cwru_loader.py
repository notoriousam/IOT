# src/cwru_loader.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np


@dataclass
class CWRUSample:
    path: Path
    rpm: int
    signal: np.ndarray
    label: int      # 0 healthy, 1 inner, 2 outer, 3 ball/other(optional)
    group: str      # leakage control (use file-based group by default)


_LABEL_MAP = {
    "normal": 0,
    "healthy": 0,
    "ir": 1,
    "inner": 1,
    "inner_race": 1,
    "or": 2,
    "outer": 2,
    "outer_race": 2,
    "ball": 3,
    "b": 3,
}


def _infer_rpm_from_path(p: Path) -> int:
    # expects ".../Data/1730 RPM/whatever.npz"
    m = re.search(r"(\d{4})\s*RPM", str(p))
    return int(m.group(1)) if m else -1


def _infer_label_from_filename(name: str) -> int:
    n = name.lower()

    # common tokens
    if "normal" in n or "healthy" in n:
        return 0
    # inner / IR
    if "ir" in n or "inner" in n:
        return 1
    # outer / OR
    if "or" in n or "outer" in n:
        return 2
    # ball
    if "ball" in n:
        return 3

    # fallback: try exact token map
    for k, v in _LABEL_MAP.items():
        if k in n:
            return v

    # unknown -> treat as "other"
    return 3


def _load_npz_signal(npz_path: Path) -> np.ndarray:
    d = np.load(npz_path, allow_pickle=True)

    # Try common keys first
    for key in ["x", "X", "signal", "data", "arr_0"]:
        if key in d:
            x = d[key]
            x = np.asarray(x).squeeze()
            return x.astype(np.float32)

    # Otherwise just take the first array-like item
    for k in d.files:
        x = np.asarray(d[k]).squeeze()
        if x.ndim == 1 and x.size > 0:
            return x.astype(np.float32)

    raise ValueError(f"Could not find 1D signal in {npz_path}")


def iter_cwru_npz(root: Path) -> list[Path]:
    root = Path(root)
    return sorted(root.rglob("*.npz"))


def load_cwru_samples(data_root: Path, drop_ball: bool = True) -> list[CWRUSample]:
    data_root = Path(data_root)
    npz_files = iter_cwru_npz(data_root)

    samples: list[CWRUSample] = []
    for p in npz_files:
        rpm = _infer_rpm_from_path(p)
        label = _infer_label_from_filename(p.name)
        if drop_ball and label == 3:
            continue

        x = _load_npz_signal(p)

        # Grouping choice:
        # - safest: group by file (prevents leakage across windows from the same recording)
        group = p.stem

        samples.append(CWRUSample(path=p, rpm=rpm, signal=x, label=label, group=group))
    return samples