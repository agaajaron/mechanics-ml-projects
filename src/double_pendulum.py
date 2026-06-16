"""Synthetic datasets and ML tasks for chaotic double pendulum trajectories."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .noise import apply_noise


def rhs(t, y, m1=1.0, m2=1.0, L1=1.0, L2=1.0, g=9.81):
    th1, w1, th2, w2 = y
    delta = th2 - th1
    den1 = (m1 + m2) * L1 - m2 * L1 * np.cos(delta) ** 2
    den2 = (L2 / L1) * den1
    dth1 = w1
    dth2 = w2
    dw1 = (
        m2 * L1 * w1**2 * np.sin(delta) * np.cos(delta)
        + m2 * g * np.sin(th2) * np.cos(delta)
        + m2 * L2 * w2**2 * np.sin(delta)
        - (m1 + m2) * g * np.sin(th1)
    ) / den1
    dw2 = (
        -m2 * L2 * w2**2 * np.sin(delta) * np.cos(delta)
        + (m1 + m2) * (g * np.sin(th1) * np.cos(delta) - L1 * w1**2 * np.sin(delta) - g * np.sin(th2))
    ) / den2
    return [dth1, dw1, dth2, dw2]


def simulate(y0, t_max=20.0, n_steps=1500, m1=1.0, m2=1.0, L1=1.0, L2=1.0):
    t_eval = np.linspace(0.0, t_max, n_steps)
    sol = solve_ivp(rhs, (0.0, t_max), y0, t_eval=t_eval, args=(m1, m2, L1, L2), rtol=1e-8, atol=1e-8)
    if not sol.success:
        raise RuntimeError(sol.message)
    return t_eval, sol.y  # shape (4,T)


def generate_forecasting_dataset(n_trajectories=50, n_steps=800, t_max=12.0, history_len=20, stride=5, noise_type="white", seed=123, **noise_kwargs):
    """Create sliding-window forecasting samples.

    X shape: (N, 4*history_len), y shape: (N,4)
    """
    rng = np.random.default_rng(seed)
    X, y = [], []
    for _ in range(n_trajectories):
        y0 = [rng.uniform(-np.pi, np.pi), rng.uniform(-1.0, 1.0), rng.uniform(-np.pi, np.pi), rng.uniform(-1.0, 1.0)]
        _, Y = simulate(y0, t_max=t_max, n_steps=n_steps)
        Y = apply_noise(Y, noise_type=noise_type, seed=rng.integers(0, 2**32 - 1), **noise_kwargs)
        for i in range(0, n_steps - history_len - 1, stride):
            X.append(Y[:, i : i + history_len].reshape(-1))
            y.append(Y[:, i + history_len])
    return np.asarray(X), np.asarray(y)


def inject_kick_anomaly(Y, index=None, angle_kick=0.8, velocity_kick=1.5, seed=0):
    """Inject sudden state jumps to simulate sensor/physical anomaly."""
    rng = np.random.default_rng(seed)
    Z = np.asarray(Y, dtype=float).copy()
    T = Z.shape[-1]
    if index is None:
        index = rng.integers(T // 3, 2 * T // 3)
    Z[0, index:] += angle_kick
    Z[1, index:] += velocity_kick
    return Z, index
