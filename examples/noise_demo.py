"""Plot white, pink, and Brownian noise on a harmonic signal."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
from src.noise import add_white_noise, add_pink_noise, add_brownian_noise, add_impulse_noise

OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

t = np.linspace(0, 20, 1000)
x = np.cos(2*np.pi*0.3*t)
series = {
    "clean": x,
    "white": add_white_noise(x, snr_db=15, seed=1),
    "pink": add_pink_noise(x, scale=0.15, seed=2),
    "brownian": add_brownian_noise(x, scale=0.15, seed=3),
    "impulse": add_impulse_noise(x, probability=0.015, amplitude=4.0, seed=4),
}

plt.figure(figsize=(10, 5))
for name, y in series.items():
    plt.plot(t, y, label=name, alpha=0.85)
plt.xlabel("time")
plt.ylabel("signal")
plt.title("Noise models for synthetic mechanics data")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "noise_demo.png", dpi=160)
print(f"Saved {OUT / 'noise_demo.png'}")
