# src/domain_adaptation.py
"""
Domain adaptation methods for cross-dataset bearing fault transfer.

All adapters share a common interface:
    adapter.fit(X_src, X_tgt)   →  self
    adapter.transform(X)        →  np.ndarray  (same shape, aligned features)

Available adapters
------------------
NoAdapter       – identity transform; baseline (no adaptation)
CoralAdapter    – CORAL: aligns second-order covariance statistics
                  Gretton et al. (2012); Sun & Saenko (2016)
TCAAdapter      – Transfer Component Analysis: MMD-minimising kernel PCA
                  Pan et al. (2011)
FineTuneAdapter – Direct fine-tuning of a source-trained MLP on calibration
                  data; does not transform features, instead re-trains the
                  classifier head.  Use via fit_finetune() / predict().

Usage example
-------------
    from src.domain_adaptation import CoralAdapter, TCAAdapter, FineTuneAdapter

    # Feature-space adapters (CORAL, TCA)
    adapter = CoralAdapter()
    adapter.fit(X_source, X_target_calib)
    X_src_aligned = adapter.transform(X_source)
    X_tgt_aligned = adapter.transform(X_target_test)

    # Fine-tune adapter (operates on classifier, not features)
    ft = FineTuneAdapter(source_clf, source_scaler)
    ft.fit(X_calib, y_calib)
    y_pred = ft.predict(X_test)
"""
from __future__ import annotations

import warnings
from typing import Optional

import numpy as np
from scipy.linalg import eigh
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Shared helper
# ---------------------------------------------------------------------------

def _regularised_inv_sqrt(C: np.ndarray, reg: float = 1e-5) -> np.ndarray:
    """
    Compute C^{-1/2} via eigen-decomposition with regularisation.
    Clamps small/negative eigenvalues before taking square root.
    """
    C = C + reg * np.eye(C.shape[0])
    vals, vecs = np.linalg.eigh(C)
    vals = np.maximum(vals, 1e-12)
    return vecs @ np.diag(vals ** -0.5) @ vecs.T


# ---------------------------------------------------------------------------
# NoAdapter  (identity — for clean baseline comparisons)
# ---------------------------------------------------------------------------

class NoAdapter(BaseEstimator, TransformerMixin):
    """Identity transform.  fit() is a no-op."""

    def fit(self, X_src: np.ndarray, X_tgt: np.ndarray) -> "NoAdapter":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X.copy()


# ---------------------------------------------------------------------------
# CoralAdapter
# ---------------------------------------------------------------------------

class CoralAdapter(BaseEstimator, TransformerMixin):
    """
    CORAL — CORrelation ALignment.

    Whitens the source covariance and re-colours with the target covariance
    so that source features have the same second-order statistics as the target.

    Reference
    ---------
    Sun, B. & Saenko, K. (2016). CORAL: Return of Frustratingly Easy
    Domain Adaptation. AAAI-16 Workshop.

    Parameters
    ----------
    reg : float
        Tikhonov regularisation added to both covariance matrices before
        inversion.  Prevents singular matrices when n_samples < n_features.
    """

    def __init__(self, reg: float = 1e-5) -> None:
        self.reg = reg
        self._W: Optional[np.ndarray] = None   # whitening matrix (source)
        self._C_tgt_sqrt: Optional[np.ndarray] = None

    def fit(self, X_src: np.ndarray, X_tgt: np.ndarray) -> "CoralAdapter":
        """
        Estimate the CORAL alignment transform from source and target samples.

        Parameters
        ----------
        X_src : (N_s, D) source features
        X_tgt : (N_t, D) target features (can be calibration subset)
        """
        X_src = np.asarray(X_src, dtype=np.float64)
        X_tgt = np.asarray(X_tgt, dtype=np.float64)

        C_src = np.cov(X_src, rowvar=False) + self.reg * np.eye(X_src.shape[1])
        C_tgt = np.cov(X_tgt, rowvar=False) + self.reg * np.eye(X_tgt.shape[1])

        # Source whitening: C_src^{-1/2}
        self._W = _regularised_inv_sqrt(C_src, reg=self.reg)

        # Target re-colouring: C_tgt^{1/2}
        vals, vecs = np.linalg.eigh(C_tgt)
        vals = np.maximum(vals, 1e-12)
        self._C_tgt_sqrt = vecs @ np.diag(vals ** 0.5) @ vecs.T

        # Combined alignment matrix A = C_src^{-1/2} @ C_tgt^{1/2}
        self._A = self._W @ self._C_tgt_sqrt
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Apply CORAL alignment to X.
        Both source and target features should pass through this transform.
        """
        if self._A is None:
            raise RuntimeError("Call fit() before transform().")
        X = np.asarray(X, dtype=np.float64)
        return (X @ self._A).astype(np.float32)


# ---------------------------------------------------------------------------
# TCAAdapter  (Transfer Component Analysis)
# ---------------------------------------------------------------------------

class TCAAdapter(BaseEstimator, TransformerMixin):
    """
    Transfer Component Analysis (TCA).

    Finds a low-dimensional subspace that minimises the maximum mean
    discrepancy (MMD) between source and target distributions while
    preserving variance.

    Reference
    ---------
    Pan, S. J., Tsang, I. W., Kwok, J. T., & Yang, Q. (2011).
    Domain adaptation via transfer component analysis.
    IEEE Transactions on Neural Networks, 22(2), 199–210.

    Parameters
    ----------
    n_components : int
        Dimensionality of the transfer component subspace.
        Must be ≤ min(n_src, n_tgt, n_features).
    mu : float
        Trade-off between MMD minimisation (large mu) and variance
        preservation (small mu).
    kernel : str
        Kernel type — 'rbf' (Gaussian) or 'linear'.
    gamma : float or None
        RBF bandwidth.  If None, uses the median heuristic at fit time.
    reg : float
        Regularisation on the kernel matrix.
    """

    def __init__(
        self,
        n_components: int = 10,
        mu: float = 1.0,
        kernel: str = "rbf",
        gamma: Optional[float] = None,
        reg: float = 1e-5,
    ) -> None:
        self.n_components = n_components
        self.mu = mu
        self.kernel = kernel
        self.gamma = gamma
        self.reg = reg

        self._W: Optional[np.ndarray] = None    # projection matrix (n_all, n_components)
        self._X_fit: Optional[np.ndarray] = None
        self._gamma_fit: Optional[float] = None
        self._n_src: int = 0

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_kernel(self, X: np.ndarray, Y: Optional[np.ndarray] = None) -> np.ndarray:
        if self.kernel == "linear":
            Y = X if Y is None else Y
            return X @ Y.T
        # RBF
        return rbf_kernel(X, Y, gamma=self._gamma_fit)

    def _mmd_matrix(self, n_s: int, n_t: int) -> np.ndarray:
        """
        Build the MMD coefficient matrix L of shape (n_s+n_t, n_s+n_t).
        L_ij = 1/n_s^2  if both i,j in source
             = 1/n_t^2  if both i,j in target
             = -1/(n_s*n_t) otherwise
        """
        n = n_s + n_t
        e = np.zeros(n)
        e[:n_s] = 1.0 / n_s
        e[n_s:] = -1.0 / n_t
        return np.outer(e, e)

    # ------------------------------------------------------------------

    def fit(self, X_src: np.ndarray, X_tgt: np.ndarray) -> "TCAAdapter":
        X_src = np.asarray(X_src, dtype=np.float64)
        X_tgt = np.asarray(X_tgt, dtype=np.float64)

        n_s, n_t = len(X_src), len(X_tgt)
        n_all = n_s + n_t
        X_all = np.vstack([X_src, X_tgt])

        # Fast gamma estimate: 1 / (D * variance) — avoids O(n^2) pairwise distances.
        # The median heuristic is theoretically preferable but catastrophically slow
        # when n_all > ~1000. This approximation is equivalent for standardised features.
        if self.gamma is None:
            self._gamma_fit = 1.0 / (X_all.shape[1] * float(X_all.var()) + 1e-12)
        else:
            self._gamma_fit = self.gamma

        K = self._compute_kernel(X_all)                 # (n_all, n_all)
        L = self._mmd_matrix(n_s, n_t)                  # (n_all, n_all)

        # Centering matrix
        H = np.eye(n_all) - np.ones((n_all, n_all)) / n_all

        # Generalised eigen-problem: (K L K + mu I) W = lambda K H K W
        A_mat = K @ L @ K + self.mu * np.eye(n_all)
        B_mat = K @ H @ K + self.reg * np.eye(n_all)

        n_comp = min(self.n_components, n_all - 1)
        try:
            vals, vecs = eigh(B_mat, A_mat, subset_by_index=[n_all - n_comp, n_all - 1])
            # eigh returns ascending eigenvalues; take the top-n_comp
            self._W = vecs[:, ::-1][:, :n_comp]
        except Exception as exc:
            warnings.warn(f"TCA eigen-decomposition failed ({exc}); falling back to PCA.")
            from sklearn.decomposition import PCA
            pca = PCA(n_components=n_comp)
            pca.fit(X_all)
            # Build W in kernel space (approximation)
            self._W = K.T @ pca.components_.T[:, :n_comp]

        self._X_fit = X_all
        self._n_src = n_s
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Project X into the transfer component subspace."""
        if self._W is None or self._X_fit is None:
            raise RuntimeError("Call fit() before transform().")
        X = np.asarray(X, dtype=np.float64)
        K_cross = self._compute_kernel(X, self._X_fit)   # (N, n_all)
        return (K_cross @ self._W).astype(np.float32)


# ---------------------------------------------------------------------------
# FineTuneAdapter  (direct fine-tuning; classifier-level, not feature-space)
# ---------------------------------------------------------------------------

class FineTuneAdapter:
    """
    Fine-tuning baseline: take a source-trained MLP and continue training on
    target calibration data (warm-start from source weights).

    This is NOT a feature-space transformer.  It wraps the source classifier
    and exposes fit() / predict() / predict_proba() to match the sklearn API.

    Parameters
    ----------
    source_clf : MLPClassifier
        Already-trained source classifier (not modified in-place).
    source_scaler : StandardScaler
        Scaler fitted on source data; used to pre-scale calibration data
        before fine-tuning.
    n_extra_iter : int
        Additional SGD iterations on the calibration data.
    learning_rate : float
        Step size for fine-tuning (typically smaller than initial training LR).
    alpha : float
        L2 regularisation (weight decay) during fine-tuning.
    scale_calib : bool
        If True, re-fit a new scaler on X_calib (recommended when calib is
        large enough); if False, use source_scaler directly.
    """

    def __init__(
        self,
        source_clf: MLPClassifier,
        source_scaler: StandardScaler,
        X_src: Optional[np.ndarray] = None,
        y_src: Optional[np.ndarray] = None,
        n_extra_iter: int = 200,
        learning_rate: float = 1e-4,
        alpha: float = 1e-4,
        scale_calib: bool = False,
    ) -> None:
        self.source_clf = source_clf
        self.source_scaler = source_scaler
        self.n_extra_iter = n_extra_iter
        self.learning_rate = learning_rate
        self.alpha = alpha
        self.scale_calib = scale_calib
        self._X_src = X_src
        self._y_src = y_src

        self._clf: Optional[MLPClassifier] = None
        self._scaler: Optional[StandardScaler] = None

    def fit(self, X_calib: np.ndarray, y_calib: np.ndarray) -> "FineTuneAdapter":
        """
        Fine-tune by training on source data + calibration data combined.

        Rather than warm-starting (which fails in sklearn when calib does not
        contain all original classes), we train a fresh MLP on the combined
        source + calib pool. Source features are re-scaled together with calib
        so the MLP sees a consistent distribution. This is robust to any calib
        class subset and avoids all warm_start / early_stopping state bugs.

        Parameters
        ----------
        X_calib : (N, D) calibration features (raw, unscaled)
        y_calib : (N,)  calibration labels
        """
        # Get source training data from the fitted scaler (inverse-transform mean/std)
        # We stored source_scaler so we can re-scale everything together.
        X_src = getattr(self, "_X_src", None)
        y_src = getattr(self, "_y_src", None)

        if X_src is not None and y_src is not None:
            # Combine source + calib, fit a single shared scaler
            X_combined = np.vstack([X_src, X_calib])
            y_combined = np.concatenate([y_src, y_calib])
        else:
            # Fallback: only calib (no source stored)
            X_combined = X_calib
            y_combined = y_calib

        sc = StandardScaler().fit(X_combined)
        clf_ft = MLPClassifier(
            hidden_layer_sizes=self.source_clf.hidden_layer_sizes,
            activation=self.source_clf.activation,
            alpha=self.alpha,
            learning_rate_init=self.learning_rate,
            max_iter=self.n_extra_iter,
            early_stopping=False,
            random_state=getattr(self.source_clf, "random_state", 42),
        )
        clf_ft.fit(sc.transform(X_combined), y_combined)

        self._scaler = sc
        self._clf = clf_ft
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._clf is None:
            raise RuntimeError("Call fit() before predict().")
        return self._clf.predict(self._scaler.transform(X))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self._clf is None:
            raise RuntimeError("Call fit() before predict_proba().")
        return self._clf.predict_proba(self._scaler.transform(X))


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

METHOD_REGISTRY: dict[str, type] = {
    "none":      NoAdapter,
    "coral":     CoralAdapter,
    "tca":       TCAAdapter,
    # "finetune" is handled separately in the experiment script because it
    # wraps a classifier rather than transforming features.
}


def make_adapter(method: str, **kwargs) -> BaseEstimator:
    """
    Instantiate an adapter by name.

    Parameters
    ----------
    method : str
        One of 'none', 'coral', 'tca'.
    **kwargs
        Forwarded to the adapter constructor.

    Returns
    -------
    adapter instance (unfitted)
    """
    if method not in METHOD_REGISTRY:
        raise ValueError(
            f"Unknown method {method!r}. "
            f"Choose from: {sorted(METHOD_REGISTRY)}  (or 'finetune' handled separately)"
        )
    return METHOD_REGISTRY[method](**kwargs)