#!/usr/bin/env python3
"""
Example 05: Time-Series IoT Telemetry Anomaly Detection & Holt-Winters Forecasting.
Demonstrates FFT seasonality detection, Holt-Winters exponential smoothing,
and rolling Z-score anomaly flags directly on columnar time-series data.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

import numpy as np
import openkl as okl
from openkl.ts import HoltWinters, rolling_zscore, detect_seasonality, decompose


def main():
    print("=== Example 05: Time-Series Telemetry & Anomaly Forecasting ===")
    rng = np.random.default_rng(42)

    # Synthetic server telemetry (e.g. CPU temperature / power draw with hourly periodicity)
    n_points = 500
    period = 24  # 24-hour cycle
    t = np.arange(n_points)

    # Base trend + daily seasonality + noise
    trend = 50.0 + 0.05 * t
    seasonal = 10.0 * np.sin(2 * np.pi * t / period)
    noise = rng.normal(0, 1.5, size=n_points)
    telemetry = trend + seasonal + noise

    # Inject 3 severe thermal anomalies
    telemetry[120] += 25.0
    telemetry[250] += 30.0
    telemetry[380] -= 20.0

    df_ts = okl.DataFrame({
        "step": t,
        "temperature_c": telemetry,
    })

    print(f"Generated {len(df_ts)} IoT telemetry points with periodic seasonal patterns.")

    # 1. FFT Dominant Periodicity Detection
    detected_p = detect_seasonality(df_ts["temperature_c"], min_period=12, max_period=48)
    print(f"Detected dominant seasonal periodicity: {detected_p} steps (Ground truth: {period})")

    # 2. Rolling Z-Score Anomaly Detection
    anomaly_mask = rolling_zscore(df_ts["temperature_c"], window=24, threshold=3.0)
    anomaly_indices = np.where(anomaly_mask == 1)[0]
    print(f"Detected {len(anomaly_indices)} statistical anomalies (Indices: {list(anomaly_indices)})")

    # 3. Holt-Winters Triple Exponential Forecasting
    hw_model = HoltWinters(alpha=0.2, beta=0.05, gamma=0.3, season_len=detected_p)
    hw_model.fit(df_ts["temperature_c"])
    forecast_steps = 12
    predictions = hw_model.forecast(horizon=forecast_steps)

    print(f"\nNext {forecast_steps}-step Holt-Winters Temperature Forecast (°C):")
    for i, pred in enumerate(predictions):
        print(f"  Step +{i+1:02d}: {pred:.2f} °C")

    # 4. Classical Additive Decomposition
    decomp = decompose(df_ts["temperature_c"], period=detected_p)
    print(f"\nDecomposed components verified: Trend shape {decomp['trend'].shape}, Seasonal shape {decomp['seasonal'].shape}")
    print("Finished successfully.")


if __name__ == "__main__":
    main()
