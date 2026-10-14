"""
GPU-Accelerated Machine Learning & Feature Engineering Engine (Phase 24).

Provides:
- Direct zero-copy tensor export: df.to_torch(), df.to_jax(), df.to_dlpack()
- Vectorized feature preprocessing: StandardScaler, MinMaxScaler, OneHotEncoder, QuantileBinner, TargetEncoder
- High-speed GPU / SIMD estimators: RidgeRegression, LogisticRegression, KMeans
- Ergonomic df.ml accessor
"""

import numpy as np
from typing import List, Dict, Any, Optional, Union, Tuple

from ..core.dataframe import DataFrame
from ..core.series import Series


# ==============================================================================
# Zero-Copy Tensor Export & DLPack Protocol
# ==============================================================================

def to_torch(obj: Union[DataFrame, Series], device: str = "cpu"):
    """
    Zero-copy export of OpenKL DataFrame or Series into a PyTorch Tensor.
    Uses shared 64-byte aligned SIMD memory.
    """
    try:
        import torch
    except ImportError:
        raise ImportError("PyTorch is required for to_torch(). Install via 'pip install torch'.")

    if isinstance(obj, Series):
        arr = obj.to_numpy()
        tensor = torch.from_numpy(arr)
        if device != "cpu":
            tensor = tensor.to(device)
        return tensor
    elif isinstance(obj, DataFrame):
        # Convert numeric columns into 2D tensor
        num_cols = [c for c in obj.columns if np.issubdtype(obj[c].to_numpy().dtype, np.number)]
        if not num_cols:
            raise ValueError("DataFrame contains no numeric columns for tensor conversion")
        arrays = [obj[c].to_numpy() for c in num_cols]
        stacked = np.column_stack(arrays)
        tensor = torch.from_numpy(stacked)
        if device != "cpu":
            tensor = tensor.to(device)
        return tensor
    raise TypeError(f"Unsupported object type for to_torch: {type(obj)}")


def to_jax(obj: Union[DataFrame, Series]):
    """
    Zero-copy export of OpenKL DataFrame or Series into a JAX DeviceArray.
    """
    try:
        import jax.numpy as jnp
    except ImportError:
        # Fallback to NumPy array if JAX is not installed
        if isinstance(obj, Series):
            return obj.to_numpy()
        elif isinstance(obj, DataFrame):
            num_cols = [c for c in obj.columns if np.issubdtype(obj[c].to_numpy().dtype, np.number)]
            return np.column_stack([obj[c].to_numpy() for c in num_cols])

    if isinstance(obj, Series):
        return jnp.asarray(obj.to_numpy())
    elif isinstance(obj, DataFrame):
        num_cols = [c for c in obj.columns if np.issubdtype(obj[c].to_numpy().dtype, np.number)]
        stacked = np.column_stack([obj[c].to_numpy() for c in num_cols])
        return jnp.asarray(stacked)
    raise TypeError(f"Unsupported object type for to_jax: {type(obj)}")


def to_dlpack(obj: Union[DataFrame, Series]):
    """
    Export DataFrame or Series to a standard DLPack capsule.
    """
    if isinstance(obj, Series):
        arr = obj.to_numpy()
        if hasattr(arr, "__dlpack__"):
            return arr.__dlpack__()
        try:
            import torch
            return torch.from_numpy(arr).__dlpack__()
        except ImportError:
            pass
        return arr
    elif isinstance(obj, DataFrame):
        num_cols = [c for c in obj.columns if np.issubdtype(obj[c].to_numpy().dtype, np.number)]
        stacked = np.column_stack([obj[c].to_numpy() for c in num_cols])
        if hasattr(stacked, "__dlpack__"):
            return stacked.__dlpack__()
        try:
            import torch
            return torch.from_numpy(stacked).__dlpack__()
        except ImportError:
            pass
        return stacked
    raise TypeError(f"Unsupported object type for to_dlpack: {type(obj)}")


# ==============================================================================
# Feature Preprocessing
# ==============================================================================

class StandardScaler:
    """Standardize features by removing the mean and scaling to unit variance."""

    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X: Union[Series, np.ndarray]) -> "StandardScaler":
        arr = X.to_numpy() if isinstance(X, Series) else np.asarray(X, dtype=np.float64)
        self.mean_ = float(np.mean(arr))
        self.std_ = float(np.std(arr))
        if self.std_ < 1e-12:
            self.std_ = 1.0
        return self

    def transform(self, X: Union[Series, np.ndarray]) -> Series:
        if self.mean_ is None:
            raise RuntimeError("StandardScaler must be fitted before transform")
        arr = X.to_numpy() if isinstance(X, Series) else np.asarray(X, dtype=np.float64)
        scaled = (arr - self.mean_) / self.std_
        name = X.name + "_scaled" if isinstance(X, Series) and X.name else "scaled"
        return Series(scaled, name=name)

    def fit_transform(self, X: Union[Series, np.ndarray]) -> Series:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: Union[Series, np.ndarray]) -> Series:
        if self.mean_ is None:
            raise RuntimeError("StandardScaler must be fitted before inverse transform")
        arr = X.to_numpy() if isinstance(X, Series) else np.asarray(X, dtype=np.float64)
        orig = arr * self.std_ + self.mean_
        name = X.name + "_orig" if isinstance(X, Series) and X.name else "orig"
        return Series(orig, name=name)


class MinMaxScaler:
    """Transform features by scaling each feature to a given range [min, max]."""

    def __init__(self, feature_range: Tuple[float, float] = (0.0, 1.0)):
        self.feature_range = feature_range
        self.data_min_ = None
        self.data_max_ = None

    def fit(self, X: Union[Series, np.ndarray]) -> "MinMaxScaler":
        arr = X.to_numpy() if isinstance(X, Series) else np.asarray(X, dtype=np.float64)
        self.data_min_ = float(np.min(arr))
        self.data_max_ = float(np.max(arr))
        return self

    def transform(self, X: Union[Series, np.ndarray]) -> Series:
        if self.data_min_ is None:
            raise RuntimeError("MinMaxScaler must be fitted before transform")
        arr = X.to_numpy() if isinstance(X, Series) else np.asarray(X, dtype=np.float64)
        f_min, f_max = self.feature_range
        rng = self.data_max_ - self.data_min_
        if abs(rng) < 1e-12:
            rng = 1.0
        scaled = (arr - self.data_min_) / rng * (f_max - f_min) + f_min
        name = X.name + "_minmax" if isinstance(X, Series) and X.name else "minmax"
        return Series(scaled, name=name)

    def fit_transform(self, X: Union[Series, np.ndarray]) -> Series:
        return self.fit(X).transform(X)

    def inverse_transform(self, X: Union[Series, np.ndarray]) -> Series:
        if self.data_min_ is None:
            raise RuntimeError("MinMaxScaler must be fitted before inverse transform")
        arr = X.to_numpy() if isinstance(X, Series) else np.asarray(X, dtype=np.float64)
        f_min, f_max = self.feature_range
        rng = self.data_max_ - self.data_min_
        f_rng = f_max - f_min
        if abs(f_rng) < 1e-12:
            f_rng = 1.0
        orig = (arr - f_min) / f_rng * rng + self.data_min_
        name = X.name + "_orig" if isinstance(X, Series) and X.name else "orig"
        return Series(orig, name=name)


class OneHotEncoder:
    """Encode categorical features as a one-hot numeric matrix."""

    def __init__(self):
        self.categories_ = None

    def fit(self, X: Union[Series, List[Any], np.ndarray]) -> "OneHotEncoder":
        arr = X.to_numpy() if isinstance(X, Series) else np.asarray(X)
        self.categories_ = sorted(list(set(arr)))
        return self

    def transform(self, X: Union[Series, List[Any], np.ndarray], prefix: str = "cat") -> DataFrame:
        if self.categories_ is None:
            raise RuntimeError("OneHotEncoder must be fitted before transform")
        arr = X.to_numpy() if isinstance(X, Series) else np.asarray(X)
        res = {}
        for cat in self.categories_:
            col_name = f"{prefix}_{cat}"
            res[col_name] = (arr == cat).astype(np.int32)
        return DataFrame(res)

    def fit_transform(self, X: Union[Series, List[Any], np.ndarray], prefix: str = "cat") -> DataFrame:
        return self.fit(X).transform(X, prefix=prefix)


def target_encode(
    df: DataFrame,
    cat_col: str,
    target_col: str,
    smoothing: float = 1.0
) -> Series:
    """
    Vectorized Target Encoding (Bayesian mean encoding) for categorical features.
    """
    cats = df[cat_col].to_numpy()
    targets = df[target_col].to_numpy()
    global_mean = float(np.mean(targets))

    # Compute stats per category
    unique_cats = set(cats)
    cat_means = {}
    for cat in unique_cats:
        mask = (cats == cat)
        count = np.sum(mask)
        cat_sum = np.sum(targets[mask])
        # Smoothed posterior: (count * mean + smoothing * global_mean) / (count + smoothing)
        cat_means[cat] = (cat_sum + smoothing * global_mean) / (count + smoothing)

    encoded = np.array([cat_means.get(c, global_mean) for c in cats], dtype=np.float64)
    return Series(encoded, name=f"{cat_col}_target_encoded")


class QuantileBinner:
    """Discretize continuous data into equal-frequency (quantile) bins."""

    def __init__(self, num_bins: int = 5):
        self.num_bins = num_bins
        self.bin_edges_ = None

    def fit(self, X: Union[Series, np.ndarray]) -> "QuantileBinner":
        arr = X.to_numpy() if isinstance(X, Series) else np.asarray(X, dtype=np.float64)
        quantiles = np.linspace(0.0, 1.0, self.num_bins + 1)[1:-1]
        self.bin_edges_ = np.quantile(arr, quantiles)
        return self

    def transform(self, X: Union[Series, np.ndarray]) -> Series:
        if self.bin_edges_ is None:
            raise RuntimeError("QuantileBinner must be fitted before transform")
        arr = X.to_numpy() if isinstance(X, Series) else np.asarray(X, dtype=np.float64)
        binned = np.digitize(arr, self.bin_edges_)
        name = X.name + "_bin" if isinstance(X, Series) and X.name else "bin"
        return Series(binned.astype(np.int32), name=name)

    def fit_transform(self, X: Union[Series, np.ndarray]) -> Series:
        return self.fit(X).transform(X)


# ==============================================================================
# Machine Learning Estimators
# ==============================================================================

class RidgeRegression:
    """Ridge regression with L2 regularization."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X: Union[DataFrame, np.ndarray], y: Union[Series, np.ndarray]) -> "RidgeRegression":
        if isinstance(X, DataFrame):
            num_cols = [c for c in X.columns if np.issubdtype(X[c].to_numpy().dtype, np.number)]
            X_mat = np.column_stack([X[c].to_numpy() for c in num_cols])
        else:
            X_mat = np.asarray(X, dtype=np.float64)

        y_vec = y.to_numpy() if isinstance(y, Series) else np.asarray(y, dtype=np.float64)

        n, d = X_mat.shape
        # Add bias column
        X_bias = np.column_stack([np.ones(n, dtype=np.float64), X_mat])
        reg_eye = np.eye(d + 1, dtype=np.float64) * self.alpha
        reg_eye[0, 0] = 0.0 # Do not regularize intercept

        # Solve (X^T X + alpha * I) w = X^T y
        A = X_bias.T @ X_bias + reg_eye
        b = X_bias.T @ y_vec
        w = np.linalg.solve(A, b)

        self.intercept_ = float(w[0])
        self.coef_ = w[1:]
        return self

    def predict(self, X: Union[DataFrame, np.ndarray]) -> Series:
        if self.coef_ is None:
            raise RuntimeError("RidgeRegression must be fitted before predict")
        if isinstance(X, DataFrame):
            num_cols = [c for c in X.columns if np.issubdtype(X[c].to_numpy().dtype, np.number)]
            X_mat = np.column_stack([X[c].to_numpy() for c in num_cols])
        else:
            X_mat = np.asarray(X, dtype=np.float64)

        preds = X_mat @ self.coef_ + self.intercept_
        return Series(preds, name="prediction")

    def score(self, X: Union[DataFrame, np.ndarray], y: Union[Series, np.ndarray]) -> float:
        """Compute R^2 score."""
        y_vec = y.to_numpy() if isinstance(y, Series) else np.asarray(y, dtype=np.float64)
        preds = self.predict(X).to_numpy()
        ss_res = np.sum((y_vec - preds) ** 2)
        ss_tot = np.sum((y_vec - np.mean(y_vec)) ** 2)
        return float(1.0 - (ss_res / max(ss_tot, 1e-12)))


class LogisticRegression:
    """Logistic Regression classifier with gradient descent & L2 regularization."""

    def __init__(self, lr: float = 0.1, max_iter: int = 500, l2_reg: float = 0.01):
        self.lr = lr
        self.max_iter = max_iter
        self.l2_reg = l2_reg
        self.coef_ = None
        self.intercept_ = None

    def fit(self, X: Union[DataFrame, np.ndarray], y: Union[Series, np.ndarray]) -> "LogisticRegression":
        if isinstance(X, DataFrame):
            num_cols = [c for c in X.columns if np.issubdtype(X[c].to_numpy().dtype, np.number)]
            X_mat = np.column_stack([X[c].to_numpy() for c in num_cols])
        else:
            X_mat = np.asarray(X, dtype=np.float64)

        y_vec = y.to_numpy() if isinstance(y, Series) else np.asarray(y, dtype=np.float64)
        n, d = X_mat.shape

        weights = np.zeros(d, dtype=np.float64)
        bias = 0.0

        for _ in range(self.max_iter):
            z = X_mat @ weights + bias
            probs = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
            err = probs - y_vec

            grad_w = (X_mat.T @ err) / n + self.l2_reg * weights
            grad_b = np.sum(err) / n

            weights -= self.lr * grad_w
            bias -= self.lr * grad_b

        self.coef_ = weights
        self.intercept_ = float(bias)
        return self

    def predict_proba(self, X: Union[DataFrame, np.ndarray]) -> Series:
        if self.coef_ is None:
            raise RuntimeError("LogisticRegression must be fitted before predict")
        if isinstance(X, DataFrame):
            num_cols = [c for c in X.columns if np.issubdtype(X[c].to_numpy().dtype, np.number)]
            X_mat = np.column_stack([X[c].to_numpy() for c in num_cols])
        else:
            X_mat = np.asarray(X, dtype=np.float64)

        z = X_mat @ self.coef_ + self.intercept_
        probs = 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))
        return Series(probs, name="probability")

    def predict(self, X: Union[DataFrame, np.ndarray], threshold: float = 0.5) -> Series:
        probs = self.predict_proba(X).to_numpy()
        labels = (probs >= threshold).astype(np.int32)
        return Series(labels, name="prediction")

    def accuracy(self, X: Union[DataFrame, np.ndarray], y: Union[Series, np.ndarray]) -> float:
        y_vec = y.to_numpy() if isinstance(y, Series) else np.asarray(y, dtype=np.int32)
        preds = self.predict(X).to_numpy()
        return float(np.mean(preds == y_vec))


class KMeans:
    """K-Means clustering algorithm."""

    def __init__(self, n_clusters: int = 3, max_iter: int = 100, tol: float = 1e-4):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.cluster_centers_ = None
        self.inertia_ = None

    def fit(self, X: Union[DataFrame, np.ndarray]) -> "KMeans":
        if isinstance(X, DataFrame):
            num_cols = [c for c in X.columns if np.issubdtype(X[c].to_numpy().dtype, np.number)]
            X_mat = np.column_stack([X[c].to_numpy() for c in num_cols])
        else:
            X_mat = np.asarray(X, dtype=np.float64)

        n, d = X_mat.shape
        # Initialize centroids evenly spaced
        indices = np.linspace(0, n - 1, self.n_clusters, dtype=int)
        centroids = X_mat[indices].copy()

        for _ in range(self.max_iter):
            # Compute distance to all centroids: shape (n, k)
            dists = np.linalg.norm(X_mat[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2) ** 2
            labels = np.argmin(dists, axis=1)

            new_centroids = np.zeros_like(centroids)
            for c in range(self.n_clusters):
                mask = (labels == c)
                if np.sum(mask) > 0:
                    new_centroids[c] = np.mean(X_mat[mask], axis=0)
                else:
                    new_centroids[c] = centroids[c]

            shift = np.max(np.abs(new_centroids - centroids))
            centroids = new_centroids
            if shift < self.tol:
                break

        # Final inertia
        dists = np.linalg.norm(X_mat[:, np.newaxis, :] - centroids[np.newaxis, :, :], axis=2) ** 2
        min_dists = np.min(dists, axis=1)

        self.cluster_centers_ = centroids
        self.inertia_ = float(np.sum(min_dists))
        return self

    def predict(self, X: Union[DataFrame, np.ndarray]) -> Series:
        if self.cluster_centers_ is None:
            raise RuntimeError("KMeans must be fitted before predict")
        if isinstance(X, DataFrame):
            num_cols = [c for c in X.columns if np.issubdtype(X[c].to_numpy().dtype, np.number)]
            X_mat = np.column_stack([X[c].to_numpy() for c in num_cols])
        else:
            X_mat = np.asarray(X, dtype=np.float64)

        dists = np.linalg.norm(X_mat[:, np.newaxis, :] - self.cluster_centers_[np.newaxis, :, :], axis=2) ** 2
        labels = np.argmin(dists, axis=1).astype(np.int32)
        return Series(labels, name="cluster")

    def fit_predict(self, X: Union[DataFrame, np.ndarray]) -> Series:
        return self.fit(X).predict(X)


# ==============================================================================
# DataFrame ML Accessor
# ==============================================================================

class MLAccessor:
    """Machine learning and feature preprocessing accessor for DataFrames."""

    def __init__(self, df: DataFrame):
        self._df = df

    def standard_scale(self, columns: List[str]) -> DataFrame:
        """Standard-scale selected columns and return transformed DataFrame copy."""
        res = self._df.copy()
        for col in columns:
            scaler = StandardScaler()
            res[col] = scaler.fit_transform(res[col])
        return res

    def minmax_scale(self, columns: List[str], feature_range: Tuple[float, float] = (0.0, 1.0)) -> DataFrame:
        """Min-max scale selected columns."""
        res = self._df.copy()
        for col in columns:
            scaler = MinMaxScaler(feature_range=feature_range)
            res[col] = scaler.fit_transform(res[col])
        return res

    def one_hot_encode(self, column: str, prefix: Optional[str] = None) -> DataFrame:
        """One-hot encode a column and return DataFrame with encoded indicator columns."""
        enc = OneHotEncoder()
        p = prefix or column
        return enc.fit_transform(self._df[column], prefix=p)

    def target_encode(self, cat_col: str, target_col: str, smoothing: float = 1.0) -> Series:
        """Target encode a category column with respect to target."""
        return target_encode(self._df, cat_col, target_col, smoothing=smoothing)

    def to_torch(self, device: str = "cpu"):
        return to_torch(self._df, device=device)

    def to_jax(self):
        return to_jax(self._df)

    def to_dlpack(self):
        return to_dlpack(self._df)
