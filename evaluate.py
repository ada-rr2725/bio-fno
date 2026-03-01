"""
evaluate.py

Loads the standard FNO and Bio FNO checkpoints, picks a smooth ("subsonic")
and a sharp shock ("supersonic") sample from the validation set, and plots
them side by side so you can see how the TV penalty cleans up the ringing.

    python evaluate.py
    python evaluate.py --data_path data/burgers_1000.pt
"""

from __future__ import annotations

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from model import BioFNO


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def load_model(
    ckpt_path: str,
    device: torch.device,
    **model_kwargs,
) -> BioFNO:
    """Build a BioFNO and load weights from a checkpoint."""
    model = BioFNO(**model_kwargs).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def plot_comparison(
    uT_true: np.ndarray,
    pred_std: np.ndarray,
    pred_bio: np.ndarray,
    idx: int,
    save_path: str,
    label: str,
) -> None:
    """Two panel figure: full domain on the left, zoomed shock on the right."""
    N = uT_true.shape[0]
    x = np.linspace(0, 2 * np.pi, N, endpoint=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # full domain
    ax = axes[0]
    ax.plot(x, uT_true, "k-",  lw=2.0, label="Ground Truth", zorder=3)
    ax.plot(x, pred_std, "r--", lw=1.4, alpha=0.85, label="Standard FNO")
    ax.plot(x, pred_bio, "b-",  lw=1.4, alpha=0.85, label="Bio FNO (TV)")
    ax.set_xlabel("x")
    ax.set_ylabel("u(x, T)")
    ax.set_title(f"{label}, full domain (sample #{idx})")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    # zoom around the steepest gradient
    ax = axes[1]
    grad = np.abs(np.gradient(uT_true))
    shock_center = int(np.argmax(grad))
    win = N // 10                                # +/- 10% of domain
    lo = max(0, shock_center - win)
    hi = min(N, shock_center + win)

    ax.plot(x[lo:hi], uT_true[lo:hi], "k-",  lw=2.0, label="Ground Truth", zorder=3)
    ax.plot(x[lo:hi], pred_std[lo:hi], "r--", lw=1.4, alpha=0.85, label="Standard FNO")
    ax.plot(x[lo:hi], pred_bio[lo:hi], "b-",  lw=1.4, alpha=0.85, label="Bio FNO (TV)")
    ax.fill_between(
        x[lo:hi], pred_std[lo:hi], pred_bio[lo:hi],
        alpha=0.15, color="green", label="Improvement",
    )
    ax.set_xlabel("x")
    ax.set_title(f"{label}, shock zoom")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"  Saved {save_path}")
    plt.close(fig)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = torch.load(args.data_path, map_location="cpu", weights_only=False)
    u0, uT = data["u0"], data["uT"]
    n_train = int(0.8 * u0.shape[0])
    u0_val = u0[n_train:]
    uT_val = uT[n_train:]

    mkw = dict(modes=args.modes, width=args.width, n_layers=args.n_layers)
    model_std = load_model(args.ckpt_std, device, **mkw)
    model_bio = load_model(args.ckpt_bio, device, **mkw)

    os.makedirs("figures", exist_ok=True)

    with torch.no_grad():
        pred_std = model_std(u0_val.to(device)).cpu().numpy()
        pred_bio = model_bio(u0_val.to(device)).cpu().numpy()
    uT_np = uT_val.numpy()

    # pick the smoothest (subsonic) and sharpest (supersonic) samples
    max_jumps = np.max(np.abs(np.diff(uT_np, axis=1)), axis=1)
    idx_sub = int(np.argmin(max_jumps))
    idx_sup = int(np.argmax(max_jumps))

    for idx, label, fname in [
        (idx_sub, "Subsonic (smooth)",  "subsonic_comparison.png"),
        (idx_sup, "Supersonic (shock)", "supersonic_comparison.png"),
    ]:
        plot_comparison(
            uT_np[idx], pred_std[idx], pred_bio[idx],
            idx=idx, save_path=f"figures/{fname}", label=label,
        )

    # aggregate metrics over the whole validation set
    mse_std = float(np.mean((pred_std - uT_np) ** 2))
    mse_bio = float(np.mean((pred_bio - uT_np) ** 2))
    tv_std  = float(np.mean(np.abs(np.diff(pred_std, axis=1))))
    tv_bio  = float(np.mean(np.abs(np.diff(pred_bio, axis=1))))

    print("\n----------------------------------------------")
    print("         Validation Set Metrics")
    print("----------------------------------------------")
    print(f"  {'':20s} {'Standard':>12s}  {'Bio FNO':>12s}")
    print(f"  {'MSE':20s} {mse_std:12.4e}  {mse_bio:12.4e}")
    print(f"  {'Mean TV':20s} {tv_std:12.4e}  {tv_bio:12.4e}")
    print("----------------------------------------------\n")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Evaluate and plot Bio FNO results")
    p.add_argument("--data_path", default="data/burgers_1000.pt")
    p.add_argument("--ckpt_std",  default="checkpoints/fno_standard.pt")
    p.add_argument("--ckpt_bio",  default="checkpoints/fno_bio.pt")
    p.add_argument("--modes",     type=int, default=16)
    p.add_argument("--width",     type=int, default=64)
    p.add_argument("--n_layers",  type=int, default=4)
    main(p.parse_args())
