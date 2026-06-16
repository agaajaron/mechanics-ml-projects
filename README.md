# Mechanics ML Projects: Harmonic Oscillator + Double Pendulum

This repo contains compact, reproducible Python examples for using machine learning methods in classical mechanics.

It focuses on two physics systems:

1. **Damped 1D Harmonic Oscillator**
   - Generates synthetic `x(t), v(t)` trajectories.
   - Adds configurable noise: white, pink, Brownian/red, impulse/glitch.
   - ML tasks:
     - **System identification**: infer natural frequency `omega0` and damping ratio `zeta`.
     - **Phase classification**: classify underdamped / critical / overdamped regimes.

2. **Double Pendulum**
   - Generates chaotic trajectories `[theta1, omega1, theta2, omega2]`.
   - Adds noise.
   - ML tasks:
     - **Forecasting**: predict next state from a history window.
     - **Anomaly detection**: inject a sudden kick and flag windows using forecasting error.

---

## Repository structure

```text
mechanics_ml_projects/
  README.md
  requirements.txt
  src/
    __init__.py
    noise.py
    harmonic_oscillator.py
    double_pendulum.py
  examples/
    noise_demo.py
    run_harmonic_oscillator_ml.py
    run_double_pendulum_ml.py
  outputs/
    generated plots and trained models appear here
```

---

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Run examples

### 1. Noise demo

```bash
python examples/noise_demo.py
```

Creates:

```text
outputs/noise_demo.png
```

### 2. Harmonic oscillator ML

```bash
python examples/run_harmonic_oscillator_ml.py
```

Runs:

- RandomForest regression for `[omega0, zeta]`
- RandomForest classification for damping phase
- Saves a clean vs noisy trajectory plot
- Saves trained models as `.joblib`

Outputs:

```text
outputs/harmonic_clean_vs_noisy.png
outputs/harmonic_regressor.joblib
outputs/harmonic_classifier.joblib
```

### 3. Double pendulum ML

```bash
python examples/run_double_pendulum_ml.py
```

Runs:

- MLP next-step forecasting from a history window
- Prediction-error anomaly detection
- Injected kick anomaly visualization

Outputs:

```text
outputs/double_pendulum_anomaly.png
outputs/double_pendulum_forecaster.joblib
```

---

## ML tasks included

### Harmonic oscillator

Physics equation:

```math
m \ddot{x} + c \dot{x} + kx = 0
```

Targets:

```math
\omega_0 = \sqrt{k/m}, \qquad \zeta = \frac{c}{2\sqrt{km}}
```

Classification labels:

- `underdamped`: `zeta < 1`
- `critical`: `zeta approximately 1`
- `overdamped`: `zeta > 1`

### Double pendulum

State vector:

```text
[theta1, omega1, theta2, omega2]
```

Forecasting problem:

```text
past window of states -> next state
```

Anomaly detection:

```text
train forecasting model on normal trajectories
compute prediction error
flag windows above a high-percentile threshold
```

---

## Noise models

The module `src/noise.py` supports:

- `white`: Gaussian noise with specified SNR in dB.
- `pink`: approximate 1/f noise using spectral shaping.
- `brown` / `brownian` / `red`: integrated white noise.
- `impulse` / `glitch`: sparse sudden jumps.

Example:

```python
from src.noise import apply_noise

noisy_signal = apply_noise(signal, noise_type="pink", scale=0.1, seed=42)
```

---

## Extension ideas

Good next extensions:

1. Add **2D harmonic oscillator** with coupled modes.
2. Add **LSTM/GRU/Transformer** sequence models for double-pendulum forecasting.
3. Add **physics-informed loss terms**, e.g. energy conservation penalty.
4. Add **surrogate modeling**: initial conditions -> trajectory statistics.
5. Add **quantum mechanics examples**:
   - particle in a box eigenstate classification,
   - harmonic oscillator eigenenergy regression,
   - TDSE wavepacket surrogate model,
   - noisy Rabi oscillation parameter inference.

---

## Notes for portfolio framing

This project demonstrates:

- synthetic scientific dataset generation,
- numerical simulation with SciPy,
- classical mechanics model-based data generation,
- ML regression, classification, forecasting, and anomaly detection,
- noise robustness testing,
- reproducible project structure.

