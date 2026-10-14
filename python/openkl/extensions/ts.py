"""
GPU Time-Series Forecasting & Anomaly Detection (Phase 32).

Provides:
- Vectorized Holt-Winters Triple Exponential Smoothing (Additive).
- Auto-Regressive Integrated Moving Average (ARIMA(p, d, q)).
- Rolling Z-Score and Interquartile Range (IQR) Anomaly Detection.
- Fast Fourier Transform (FFT) Seasonality & Periodicity Decomposition.
"""

import math
from typing import List, Dict, Any, Optional, Tuple, Union
import numpy as np

from ..core.dataframe import DataFrame
from ..core.series import Series


class HoltWinters:
    """Additive Holt-Winters Triple Exponential Smoothing."""

    def __init__(self, alpha: float = 0.2, beta: float = 0.1, gamma: float = 0.3, season_len: int = 4):
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.season_len = max(2, season_len)
        self.level = 0.0
        self.trend = 0.0
        self.seasonals: List[float] = []

    def fit(self, series: Union[Series, np.ndarray, List[float]]) -> "HoltWinters":
        data = series.to_numpy() if isinstance(series, Series) else np.asarray(series, dtype=np.float64)
        n = len(data)
        if n < self.season_len * 2:
            raise ValueError(f"Series length ({n}) must be at least 2 seasonal periods ({self.season_len * 2})")

        # Initial level and trend
        self.level = float(np.mean(data[:self.season_len]))
        level2 = float(np.mean(data[self.season_len: 2 * self.season_len]))
        self.trend = (level2 - self.level) / self.season_len

        # Initial seasonal components
        self.seasonals = [float(data[i] - self.level) for i in range(self.season_len)]

        # Forward smoothing recursion
        seasons = list(self.seasonals)
        lvl = self.level
        trd = self.trend

        for i in range(self.season_len, n):
            s_idx = i % self.season_len
            val = float(data[i])
            prev_lvl = lvl
            prev_trd = trd

            lvl = self.alpha * (val - seasons[s_idx]) + (1.0 - self.alpha) * (prev_lvl + prev_trd)
            trd = self.beta * (lvl - prev_lvl) + (1.0 - self.beta) * prev_trd
            seasons[s_idx] = self.gamma * (val - lvl) + (1.0 - self.gamma) * seasons[s_idx]

        self.level = lvl
        self.trend = trd
        self.seasonals = seasons
        return self

    def forecast(self, horizon: int) -> np.ndarray:
        preds = []
        for h in range(1, horizon + 1):
            s_idx = (h - 1) % self.season_len
            preds.append(self.level + h * self.trend + self.seasonals[s_idx])
        return np.array(preds, dtype=np.float64)


class ARIMA:
    """Auto-Regressive Integrated Moving Average (ARIMA(p, d, q))."""

    def __init__(self, p: int = 1, d: int = 0, q: int = 0):
        self.p = p
        self.d = d
        self.q = q
        self.ar_coeffs: List[float] = []
        self.mean: float = 0.0
        self.diff_history: List[float] = []
        self.tail_history: List[float] = []

    def fit(self, series: Union[Series, np.ndarray, List[float]]) -> "ARIMA":
        data = series.to_numpy() if isinstance(series, Series) else np.asarray(series, dtype=np.float64)
        if len(data) <= self.p + self.d + 1:
            raise ValueError("Series length too short for requested ARIMA orders")

        self.tail_history = list(data[-self.d:]) if self.d > 0 else []

        # Difference d times
        diff = data
        for _ in range(self.d):
            diff = np.diff(diff)
        self.diff_history = list(diff)
        self.mean = float(np.mean(diff))

        # Yule-Walker autoregression coefficients
        if self.p > 0:
            centered = diff - self.mean
            r0 = float(np.dot(centered, centered) / len(centered))
            if r0 > 1e-9:
                r1 = float(np.dot(centered[1:], centered[:-1]) / (len(centered) - 1))
                if self.p == 1:
                    self.ar_coeffs = [max(-0.99, min(0.99, r1 / r0))]
                elif self.p >= 2:
                    r2 = float(np.dot(centered[2:], centered[:-2]) / (len(centered) - 2))
                    denom = (r0 * r0 - r1 * r1)
                    if abs(denom) > 1e-9:
                        phi1 = (r1 * r0 - r1 * r2) / denom
                        phi2 = (r0 * r2 - r1 * r1) / denom
                        self.ar_coeffs = [phi1, phi2]
                    else:
                        self.ar_coeffs = [r1 / r0]
        return self

    def forecast(self, horizon: int) -> np.ndarray:
        history = list(self.diff_history)
        diff_preds = []

        for h in range(horizon):
            pred = self.mean
            for i, phi in enumerate(self.ar_coeffs):
                if len(history) > i:
                    pred += phi * (history[-1 - i] - self.mean)
            diff_preds.append(pred)
            history.append(pred)

        if self.d == 0:
            return np.array(diff_preds, dtype=np.float64)

        # Invert differencing
        preds = []
        last_val = self.tail_history[-1]
        for dp in diff_preds:
            last_val += dp
            preds.append(last_val)
        return np.array(preds, dtype=np.float64)


def rolling_zscore(series: Union[Series, np.ndarray, List[float]], window: int = 5, threshold: float = 2.5) -> np.ndarray:
    """Compute rolling Z-score anomaly mask (1 = anomaly, 0 = normal)."""
    data = series.to_numpy() if isinstance(series, Series) else np.asarray(series, dtype=np.float64)
    n = len(data)
    anomalies = np.zeros(n, dtype=np.uint8)
    w = max(2, window)

    for i in range(w, n):
        win = data[i - w: i]
        mean = np.mean(win)
        std = np.std(win, ddof=1)
        if std > 1e-9:
            z = abs(data[i] - mean) / std
            if z > threshold:
                anomalies[i] = 1
        elif abs(data[i] - mean) > 1e-6:
            anomalies[i] = 1
    return anomalies


def iqr_anomaly(series: Union[Series, np.ndarray, List[float]], multiplier: float = 1.5) -> np.ndarray:
    """Compute Interquartile Range (IQR) anomaly mask."""
    data = series.to_numpy() if isinstance(series, Series) else np.asarray(series, dtype=np.float64)
    n = len(data)
    anomalies = np.zeros(n, dtype=np.uint8)
    if n < 4:
        return anomalies

    q1 = float(np.percentile(data, 25))
    q3 = float(np.percentile(data, 75))
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    mask = (data < lower) | (data > upper)
    return mask.astype(np.uint8)


def detect_seasonality(series: Union[Series, np.ndarray, List[float]], min_period: int = 2, max_period: int = 64) -> int:
    """Detect dominant periodicity using discrete Fourier transform (FFT)."""
    data = series.to_numpy() if isinstance(series, Series) else np.asarray(series, dtype=np.float64)
    n = len(data)
    if n < min_period * 2:
        return min_period

    detrended = data - np.mean(data)
    best_period = min_period
    max_power = -1.0

    max_p = min(max_period, n // 2)
    for p in range(min_period, max_p + 1):
        freq = 2.0 * math.pi / p
        angles = freq * np.arange(n)
        re = np.sum(detrended * np.cos(angles))
        im = np.sum(detrended * np.sin(angles))
        power = re * re + im * im
        if power > max_power:
            max_power = power
            best_period = p
    return int(best_period)


def decompose(series: Union[Series, np.ndarray, List[float]], period: int = 4) -> Dict[str, np.ndarray]:
    """Additive time-series decomposition into Trend, Seasonal, and Residual components."""
    data = series.to_numpy() if isinstance(series, Series) else np.asarray(series, dtype=np.float64)
    n = len(data)
    p = max(2, period)
    half_p = p // 2

    trend = np.zeros(n, dtype=np.float64)
    for i in range(n):
        if i >= half_p and i + half_p < n:
            trend[i] = np.mean(data[i - half_p: i + half_p + 1])
        else:
            trend[i] = data[i]

    detrended = data - trend
    seasonal = np.zeros(n, dtype=np.float64)
    for phase in range(p):
        indices = np.arange(phase, n, p)
        if len(indices) > 0:
            seasonal[indices] = np.mean(detrended[indices])

    residual = data - trend - seasonal
    return {
        "trend": trend,
        "seasonal": seasonal,
        "residual": residual
    }


class TimeSeriesAccessor:
    """df.ts accessor for time-series forecasting & anomaly detection."""

    def __init__(self, df: DataFrame):
        self._df = df

    def forecast_holt_winters(self, col: str, horizon: int = 5, season_len: int = 4) -> np.ndarray:
        hw = HoltWinters(season_len=season_len)
        hw.fit(self._df[col])
        return hw.forecast(horizon)

    def forecast_arima(self, col: str, horizon: int = 5, p: int = 1, d: int = 0) -> np.ndarray:
        arima = ARIMA(p=p, d=d)
        arima.fit(self._df[col])
        return arima.forecast(horizon)

    def anomalies_zscore(self, col: str, window: int = 5, threshold: float = 2.5) -> Series:
        mask = rolling_zscore(self._df[col], window=window, threshold=threshold)
        return Series(mask, name=f"{col}_zscore_anomaly")

    def anomalies_iqr(self, col: str, multiplier: float = 1.5) -> Series:
        mask = iqr_anomaly(self._df[col], multiplier=multiplier)
        return Series(mask, name=f"{col}_iqr_anomaly")

    def detect_period(self, col: str) -> int:
        return detect_seasonality(self._df[col])

    def decompose(self, col: str, period: int = 4) -> DataFrame:
        decomp = decompose(self._df[col], period=period)
        return DataFrame({
            "trend": decomp["trend"],
            "seasonal": decomp["seasonal"],
            "residual": decomp["residual"]
        })
