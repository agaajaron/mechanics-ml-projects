"""Run double pendulum ML examples.

Tasks:
1. Forecast next state from history window.
2. Flag anomalous windows using prediction error threshold.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor

from src.double_pendulum import generate_forecasting_dataset, inject_kick_anomaly, simulate
from src.noise import apply_noise

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def window_dataset_from_trajectory(Y, history_len=20, stride=1):
    X, y = [], []
    T = Y.shape[-1]
    for i in range(0, T - history_len - 1, stride):
        X.append(Y[:, i:i+history_len].reshape(-1))
        y.append(Y[:, i+history_len])
    return np.asarray(X), np.asarray(y)


def main(noise_type="white", snr_db=25.0):
    X, y = generate_forecasting_dataset(
        n_trajectories=40,
        n_steps=700,
        t_max=10.0,
        history_len=20,
        stride=4,
        noise_type=noise_type,
        seed=11,
        snr_db=snr_db,
        scale=0.05,
    )

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model = MLPRegressor(hidden_layer_sizes=(192, 192), activation="tanh", max_iter=80, random_state=0, verbose=True)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    print("Forecasting MSE:", mean_squared_error(yte, pred))
    joblib.dump(model, OUT / "double_pendulum_forecaster.joblib")

    # Error threshold from normal validation data
    errors = np.mean((yte - pred) ** 2, axis=1)
    threshold = np.percentile(errors, 99)
    print("Anomaly threshold, 99th percentile:", threshold)

    # Make an anomalous trajectory by a sudden kick
    t, clean = simulate([1.1, 0.0, 1.4, 0.0], t_max=10.0, n_steps=700)
    noisy = apply_noise(clean, noise_type=noise_type, seed=9, snr_db=snr_db, scale=0.05)
    anomalous, kick_idx = inject_kick_anomaly(noisy, seed=3)
    Xa, ya = window_dataset_from_trajectory(anomalous, history_len=20, stride=1)
    pa = model.predict(Xa)
    ea = np.mean((ya - pa) ** 2, axis=1)
    flags = ea > threshold
    print("Kick index:", kick_idx)
    print("Flagged anomalous window fraction:", flags.mean())

    plt.figure(figsize=(9, 4))
    plt.plot(t, anomalous[0], label="theta1 with kick anomaly")
    plt.axvline(t[kick_idx], linestyle="--", label="injected anomaly")
    plt.xlabel("time")
    plt.ylabel("theta1")
    plt.title("Double Pendulum Anomaly Injection")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "double_pendulum_anomaly.png", dpi=160)
    print(f"Saved plot to {OUT / 'double_pendulum_anomaly.png'}")


if __name__ == "__main__":
    main()
