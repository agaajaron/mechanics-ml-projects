"""Synthetic datasets and ML tasks for 1D damped harmonic oscillator."""
from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .noise import apply_noise


def rhs(t, y, m: float, c: float, k: float):
    x, v = y
    return [v, -(c / m) * v - (k / m) * x]


def simulate(m=1.0, c=0.1, k=1.0, x0=1.0, v0=0.0, t_max=10.0, n_steps=500):
    t_eval = np.linspace(0.0, t_max, n_steps)
    sol = solve_ivp(rhs, (0.0, t_max), [x0, v0], t_eval=t_eval, args=(m, c, k), rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(sol.message)
    return t_eval, sol.y  # shape (2,T): x,v


def parameters_to_targets(m, c, k):
    omega0 = np.sqrt(k / m)
    zeta = c / (2.0 * np.sqrt(k * m))
    return omega0, zeta


def phase_label(m, c, k, tol=0.03):
    _, zeta = parameters_to_targets(m, c, k)
    if abs(zeta - 1.0) <= tol:
        return "critical"
    return "underdamped" if zeta < 1.0 else "overdamped"


def generate_dataset(n_samples=1200, n_steps=300, t_max=10.0, noise_type="white", seed=42, **noise_kwargs):
    """Generate flattened time-series features and targets.

    X shape: (n_samples, 2*n_steps), containing noisy x(t), v(t).
    y_reg shape: (n_samples, 2), containing omega0 and zeta.
    y_cls shape: (n_samples,), string labels: underdamped/critical/overdamped.
    meta columns: m,c,k,x0,v0.
    """
    rng = np.random.default_rng(seed)
    X, y_reg, y_cls, meta = [], [], [], []
    for i in range(n_samples):
        m = rng.uniform(0.5, 2.5)
        k = rng.uniform(0.3, 6.0)
        # sample zeta to balance classes approximately
        class_pick = rng.choice(["underdamped", "critical", "overdamped"], p=[0.55, 0.15, 0.30])
        if class_pick == "underdamped":
            zeta = rng.uniform(0.02, 0.85)
        elif class_pick == "critical":
            zeta = rng.uniform(0.97, 1.03)
        else:
            zeta = rng.uniform(1.15, 2.2)
        c = 2.0 * zeta * np.sqrt(k * m)
        x0 = rng.uniform(-1.5, 1.5)
        v0 = rng.uniform(-1.5, 1.5)
        _, Y = simulate(m=m, c=c, k=k, x0=x0, v0=v0, t_max=t_max, n_steps=n_steps)
        Y_noisy = apply_noise(Y, noise_type=noise_type, seed=rng.integers(0, 2**32 - 1), **noise_kwargs)
        X.append(Y_noisy.reshape(-1))
        y_reg.append(parameters_to_targets(m, c, k))
        y_cls.append(phase_label(m, c, k))
        meta.append([m, c, k, x0, v0])
    return np.asarray(X), np.asarray(y_reg), np.asarray(y_cls), np.asarray(meta)
