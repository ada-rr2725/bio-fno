"""
data.py

Generates paired (u0, uT) training data for the 1D viscous Burgers equation:

    du/dt + u du/dx = nu d2u/dx2

on x in [0, 2pi] with periodic boundaries.  Uses a pseudospectral solver
(FFT + RK4 time stepping) to produce sharp shocks at low viscosity.

Initial conditions are random draws from a GRF.  The solver marches each
one forward to time T and we save both as .pt tensors.

    python data.py
    python data.py --n_samples 500 --nu 0.002
"""

from __future__ import annotations

import argparse
import math
import os

import numpy as np
import torch


# ------------------------------------------------------------------
# GRF sampler for initial conditions
# ------------------------------------------------------------------

def sample_grf(
    N: int,
    alpha: float = 2.5,
    tau: float = 5.0,
    sigma: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample one realisation of a zero mean GRF on [0, 2pi].

    Covariance: C = sigma^2 (tau^2 I - Laplacian)^{-alpha}.
    Higher alpha gives smoother draws.
    """
    if rng is None:
        rng = np.random.default_rng()

    k = np.fft.rfftfreq(N, d=1.0 / N)           # wavenumbers 0..N//2

    # spectral amplitude ~ (tau^2 + k^2)^{-alpha/2}
    amplitude = sigma * (tau**2 + k**2) ** (-alpha / 2)
    amplitude[0] = 0.0                          # zero mean

    # random Fourier coefficients
    phase = rng.uniform(0, 2 * np.pi, size=len(k))
    mag   = rng.standard_normal(size=len(k)) * amplitude
    coeffs = mag * np.exp(1j * phase)
    coeffs[0] = 0.0
    if N % 2 == 0:
        coeffs[-1] = coeffs[-1].real            # Nyquist is real

    u = np.fft.irfft(coeffs, n=N)
    # rescale so the field has O(1) amplitude
    u = u / (np.std(u) + 1e-8) * sigma
    return u


# ------------------------------------------------------------------
# Pseudospectral Burgers solver (RK4 + 2/3 dealiasing)
# ------------------------------------------------------------------

def solve_burgers(
    u0: np.ndarray,
    nu: float,
    T: float,
    dt: float = 1e-3,
) -> np.ndarray:
    """March u0 forward to time T with a pseudospectral RK4 scheme.

    Applies the 2/3 dealiasing rule on the quadratic term u*u_x.
    The timestep is tweaked slightly so we land exactly on T.
    """
    N = len(u0)

    k  = np.fft.rfftfreq(N, d=1.0 / N)       # wavenumbers for L = 2pi
    ik = 1j * k                                # d/dx multiplier
    k2 = k ** 2                                # diffusion operator

    # 2/3 dealiasing mask
    dealias = np.ones_like(k, dtype=np.float64)
    dealias[int(N / 3):] = 0.0

    n_steps = max(1, int(math.ceil(T / dt)))
    dt = T / n_steps                           # land exactly on T

    u_hat = np.fft.rfft(u0)

    def rhs(uh: np.ndarray) -> np.ndarray:
        """Fourier space RHS: nonlinear term + diffusion."""
        uh_d = uh * dealias
        u  = np.fft.irfft(uh_d, n=N)
        ux = np.fft.irfft(ik * uh_d, n=N)
        nonlinear = np.fft.rfft(-u * ux) * dealias
        return nonlinear - nu * k2 * uh

    # RK4 loop
    for _ in range(n_steps):
        k1 = dt * rhs(u_hat)
        k2_ = dt * rhs(u_hat + 0.5 * k1)
        k3 = dt * rhs(u_hat + 0.5 * k2_)
        k4 = dt * rhs(u_hat + k3)
        u_hat = u_hat + (k1 + 2.0 * k2_ + 2.0 * k3 + k4) / 6.0

    return np.fft.irfft(u_hat, n=N)


# ------------------------------------------------------------------
# Dataset generation
# ------------------------------------------------------------------

def generate_dataset(
    n_samples: int = 1000,
    N: int = 1024,
    nu: float = 1e-3,
    T: float = 1.0,
    seed: int = 42,
    out_dir: str = "data",
) -> str:
    """Build (u0, uT) pairs and dump them as a .pt file.

    Returns the path to the saved file.
    """
    rng = np.random.default_rng(seed)

    u0_all = np.zeros((n_samples, N), dtype=np.float64)
    uT_all = np.zeros((n_samples, N), dtype=np.float64)

    print(
        f"Generating {n_samples} Burgers simulations  "
        f"(N={N}, nu={nu:.1e}, T={T}) ..."
    )

    for i in range(n_samples):
        ic  = sample_grf(N, rng=rng)
        sol = solve_burgers(ic, nu=nu, T=T)

        # if the solver blew up, redraw with a smaller timestep
        if not np.all(np.isfinite(sol)):
            print(f"  sample {i} diverged, redrawing ...")
            ic  = sample_grf(N, rng=rng)
            sol = solve_burgers(ic, nu=nu, T=T, dt=5e-4)

        u0_all[i] = ic
        uT_all[i] = sol

        if (i + 1) % 100 == 0 or i == 0:
            print(f"  [{i + 1:>5}/{n_samples}]")

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"burgers_{n_samples}.pt")
    torch.save(
        {
            "u0": torch.from_numpy(u0_all).float(),
            "uT": torch.from_numpy(uT_all).float(),
            "nu": nu,
            "T": T,
            "N": N,
        },
        path,
    )
    size_mb = os.path.getsize(path) / 1e6
    print(f"Saved {path}  ({size_mb:.1f} MB)")
    return path


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate 1D Burgers data")
    parser.add_argument("--n_samples", type=int, default=1000)
    parser.add_argument("--N", type=int, default=1024, help="spatial grid points")
    parser.add_argument("--nu", type=float, default=1e-3, help="viscosity")
    parser.add_argument("--T", type=float, default=1.0, help="final time")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="data")
    args = parser.parse_args()
    generate_dataset(**vars(args))
