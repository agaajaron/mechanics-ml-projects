"""Run harmonic oscillator ML examples.

Tasks:
1. Regression: infer omega0 and damping ratio zeta from noisy x(t),v(t).
2. Classification: classify damping phase: underdamped / critical / overdamped.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from src.harmonic_oscillator import generate_dataset, simulate
from src.noise import apply_noise

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main(noise_type="white", snr_db=15.0):
    X, y_reg, y_cls, meta = generate_dataset(
        n_samples=1500,
        n_steps=250,
        t_max=10.0,
        noise_type=noise_type,
        seed=7,
        snr_db=snr_db,
        scale=0.10,
    )

    # Regression: omega0, zeta
    Xtr, Xte, ytr, yte = train_test_split(X, y_reg, test_size=0.2, random_state=42)
    reg = RandomForestRegressor(n_estimators=250, random_state=0, n_jobs=-1)
    reg.fit(Xtr, ytr)
    pred = reg.predict(Xte)
    print("Regression targets: [omega0, zeta]")
    print("MSE:", mean_squared_error(yte, pred))
    print("R2 :", r2_score(yte, pred))
    joblib.dump(reg, OUT / "harmonic_regressor.joblib")

    # Classification: phase type
    enc = LabelEncoder()
    labels = enc.fit_transform(y_cls)
    Xtr, Xte, ytr, yte = train_test_split(X, labels, test_size=0.2, random_state=42, stratify=labels)
    clf = RandomForestClassifier(n_estimators=250, random_state=0, n_jobs=-1, class_weight="balanced")
    clf.fit(Xtr, ytr)
    yhat = clf.predict(Xte)
    print("\nClassification report:")
    print(classification_report(yte, yhat, target_names=enc.classes_))
    joblib.dump((clf, enc), OUT / "harmonic_classifier.joblib")

    # Plot one clean vs noisy trajectory
    m, c, k, x0, v0 = meta[0]
    t, Y = simulate(m=m, c=c, k=k, x0=x0, v0=v0, n_steps=250)
    Yn = apply_noise(Y, noise_type=noise_type, seed=4, snr_db=snr_db, scale=0.1)
    plt.figure(figsize=(8, 4))
    plt.plot(t, Y[0], label="clean x(t)")
    plt.plot(t, Yn[0], label=f"noisy x(t): {noise_type}", alpha=0.75)
    plt.xlabel("time")
    plt.ylabel("position")
    plt.title("Damped Harmonic Oscillator")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "harmonic_clean_vs_noisy.png", dpi=160)
    print(f"Saved plot to {OUT / 'harmonic_clean_vs_noisy.png'}")


if __name__ == "__main__":
    main()
