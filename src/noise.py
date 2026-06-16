"""Noise models for synthetic physics time series.

Supported noise types:
- white Gaussian noise controlled by SNR in dB
- pink / colored 1/f^alpha noise
- Brownian / red noise as integrated white noise
- salt-and-pepper impulse glitches
"""
from __future__ import annotations

import numpy as np


def _as_rng(seed=None):
    return np.random.default_rng(seed)


def add_white_noise(signal, snr_db: float = 20.0, seed=None):
    """Add white Gaussian noise to any array using target SNR in dB."""
    rng = _as_rng(seed)
    x = np.asarray(signal, dtype=float)
    power_signal = np.mean(x**2)
    power_noise = power_signal / (10 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(power_noise), size=x.shape)
    return x + noise


def add_colored_noise(signal, alpha: float = 1.0, scale: float = 0.1, seed=None):
    """Add approximate 1/f^alpha colored noise along the last axis.

    alpha=0 gives white-like spectral scaling, alpha=1 pink, alpha=2 brown/red.
    """
    rng = _as_rng(seed)
    x = np.asarray(signal, dtype=float)
    n = x.shape[-1]
    freqs = np.fft.rfftfreq(n)
    if len(freqs) > 1:
        freqs[0] = freqs[1]
    else:
        freqs[0] = 1.0

    shape = x.shape[:-1] + (len(freqs),)
    re = rng.normal(size=shape)
    im = rng.normal(size=shape)
    spectrum = (re + 1j * im) / (freqs ** (alpha / 2.0))
    noise = np.fft.irfft(spectrum, n=n, axis=-1)
    std = np.std(noise, axis=-1, keepdims=True)
    noise = noise / np.where(std == 0, 1.0, std)
    return x + scale * noise


def add_pink_noise(signal, scale: float = 0.1, seed=None):
    return add_colored_noise(signal, alpha=1.0, scale=scale, seed=seed)


def add_brownian_noise(signal, scale: float = 0.05, seed=None):
    rng = _as_rng(seed)
    x = np.asarray(signal, dtype=float)
    white = rng.normal(size=x.shape)
    brown = np.cumsum(white, axis=-1)
    std = np.std(brown, axis=-1, keepdims=True)
    brown = brown / np.where(std == 0, 1.0, std)
    return x + scale * brown


def add_impulse_noise(signal, probability: float = 0.01, amplitude: float = 3.0, seed=None):
    """Add sparse impulse/glitch noise."""
    rng = _as_rng(seed)
    x = np.asarray(signal, dtype=float).copy()
    mask = rng.random(size=x.shape) < probability
    glitches = amplitude * np.std(x) * rng.choice([-1.0, 1.0], size=x.shape)
    x[mask] += glitches[mask]
    return x


def apply_noise(signal, noise_type: str = "none", seed=None, **kwargs):
    """Dispatch helper used by examples."""
    noise_type = noise_type.lower()
    if noise_type in ["none", "clean", "no"]:
        return np.asarray(signal, dtype=float)
    if noise_type == "white":
        return add_white_noise(signal, snr_db=kwargs.get("snr_db", 20.0), seed=seed)
    if noise_type == "pink":
        return add_pink_noise(signal, scale=kwargs.get("scale", 0.1), seed=seed)
    if noise_type in ["brown", "brownian", "red"]:
        return add_brownian_noise(signal, scale=kwargs.get("scale", 0.05), seed=seed)
    if noise_type in ["impulse", "glitch"]:
        return add_impulse_noise(signal, probability=kwargs.get("probability", 0.01), amplitude=kwargs.get("amplitude", 3.0), seed=seed)
    raise ValueError(f"Unknown noise_type={noise_type!r}")
