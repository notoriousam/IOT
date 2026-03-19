# src/features_common.py
"""
Canonical feature extractor for bearing fault detection.
Produces a 21-dimensional vector:
  - 16 handcrafted time/frequency/envelope features
  - 5 wavelet energy features (db4, level 4)

This is the single source of truth for feature extraction across
all build, transfer, and evaluation scripts.
"""
from __future__ import annotations

import numpy as np
from scipy import stats, signal as sp_signal
import pywt


# ---------------------------------------------------------------------------
# Wavelet energy features
# ---------------------------------------------------------------------------

def wavelet_energy_features(
    x: np.ndarray,
    wavelet: str = "db4",
    level: int = 4,
    use_log: bool = True,
) -> np.ndarray:
    """
    Decompose x using DWT and return the energy (or log-energy) of each
    sub-band. Returns (level + 1) features: [cA_L, cD_L, cD_{L-1}, ..., cD_1].
    """
    x = np.asarray(x, dtype=np.float64)
    coeffs = pywt.wavedec(x, wavelet=wavelet, level=level)
    eps = 1e-12
    energies = []
    for c in coeffs:
        e = float(np.sum(c ** 2) + eps)
        energies.append(np.log(e) if use_log else e)
    return np.array(energies, dtype=np.float32)


# ---------------------------------------------------------------------------
# Spectral helpers
# ---------------------------------------------------------------------------

def _band_energy_welch(psd: np.ndarray, freqs: np.ndarray, f_lo: float, f_hi: float) -> float:
    m = (freqs >= f_lo) & (freqs < f_hi)
    return float(np.sum(psd[m])) if np.any(m) else 0.0


# ---------------------------------------------------------------------------
# 16-feature base extractor
# ---------------------------------------------------------------------------

def extract_features_16(x: np.ndarray, fs: float) -> np.ndarray:
    """
    16-dimensional feature vector (sensor-agnostic, embedded-friendly).

    Time-domain (9):
        0  rms
        1  std
        2  peak_abs
        3  peak-to-peak
        4  crest_factor  = peak_abs / rms
        5  skewness
        6  kurtosis (non-Fisher, Gaussian ≈ 3)
        7  mean_abs
        8  impulse_factor = peak_abs / mean_abs

    Spectral (4) via Welch PSD:
        9  band energy  0–1 kHz
        10 band energy  1–2 kHz
        11 band energy  2–4 kHz
        12 high/low ratio = E(2–4k) / E(0–1k)

    Envelope spectrum (3) via Hilbert → Welch:
        13 env band energy  0–200 Hz
        14 env band energy  200–500 Hz
        15 env band energy  500–1000 Hz
    """
    x = np.asarray(x, dtype=np.float32)
    x = x - np.mean(x)
    eps = 1e-9

    rms       = float(np.sqrt(np.mean(x * x) + eps))
    std       = float(np.std(x) + eps)
    peak_abs  = float(np.max(np.abs(x)) + eps)
    p2p       = float(np.ptp(x) + eps)
    mean_abs  = float(np.mean(np.abs(x)) + eps)
    crest     = peak_abs / rms
    impulse   = peak_abs / mean_abs
    skew      = float(stats.skew(x, bias=False))
    kurt      = float(stats.kurtosis(x, fisher=False, bias=False))

    # Welch PSD
    nperseg = min(256, len(x))
    freqs, psd = sp_signal.welch(x, fs=fs, nperseg=nperseg,
                                  noverlap=nperseg // 2, scaling="density")
    e0_1k  = _band_energy_welch(psd, freqs, 0.0,    1000.0)
    e1_2k  = _band_energy_welch(psd, freqs, 1000.0, 2000.0)
    e2_4k  = _band_energy_welch(psd, freqs, 2000.0, 4000.0)
    hl_ratio = (e2_4k + eps) / (e0_1k + eps)

    # Envelope spectrum
    env  = np.abs(sp_signal.hilbert(x))
    env -= np.mean(env)
    ef, epsd = sp_signal.welch(env, fs=fs, nperseg=nperseg,
                                noverlap=nperseg // 2, scaling="density")
    env0_200   = _band_energy_welch(epsd, ef, 0.0,   200.0)
    env200_500 = _band_energy_welch(epsd, ef, 200.0, 500.0)
    env500_1k  = _band_energy_welch(epsd, ef, 500.0, 1000.0)

    feats = np.array([
        rms, std, peak_abs, p2p, crest, skew, kurt, mean_abs, impulse,
        e0_1k, e1_2k, e2_4k, hl_ratio,
        env0_200, env200_500, env500_1k,
    ], dtype=np.float32)

    return np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)


# ---------------------------------------------------------------------------
# 21-feature combined extractor (16 base + 5 wavelet)
# ---------------------------------------------------------------------------

def extract_features_21(
    x: np.ndarray,
    fs: float,
    wavelet: str = "db4",
    wavelet_level: int = 4,
) -> np.ndarray:
    """
    21-dimensional vector = extract_features_16 + wavelet_energy_features.
    This is the default feature set used throughout the study.
    """
    f16 = extract_features_16(x, fs)
    fwv = wavelet_energy_features(x, wavelet=wavelet, level=wavelet_level, use_log=True)
    return np.concatenate([f16, fwv]).astype(np.float32)


FEATURE_NAMES_16 = [
    "rms", "std", "peak_abs", "p2p", "crest_factor",
    "skewness", "kurtosis", "mean_abs", "impulse_factor",
    "bandE_0_1k", "bandE_1k_2k", "bandE_2k_4k", "hl_ratio",
    "env_bandE_0_200", "env_bandE_200_500", "env_bandE_500_1k",
]

FEATURE_NAMES_21 = FEATURE_NAMES_16 + [
    "wv_cA4", "wv_cD4", "wv_cD3", "wv_cD2", "wv_cD1",
]
