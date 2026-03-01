"""
train.py

Trains two copies of the model from the same initialisation so we can
do a fair comparison:

  1. Standard FNO     (plain MSE loss)
  2. Bio FNO          (MSE + TV regularisation)

Best checkpoints go into checkpoints/.

    python data.py            # generate data first
    python train.py
    python train.py --epochs 200 --tv_weight 0.02
"""

from __future__ import annotations

import argparse
import copy
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import BioFNO


# ------------------------------------------------------------------
# Bio loss = MSE + lambda * Total Variation
# ------------------------------------------------------------------

class BioLoss(nn.Module):
    """MSE plus a TV penalty that acts like lateral inhibition.

    The TV term penalises big jumps between neighbouring grid points,
    which is exactly the sort of ringing you get from Gibbs artefacts
    near shocks.  Set tv_weight=0 for a plain MSE baseline.
    """

    def __init__(self, tv_weight: float = 0.01):
        super().__init__()
        self.tv_weight = tv_weight
        self.mse = nn.MSELoss()

    @staticmethod
    def total_variation(u: torch.Tensor) -> torch.Tensor:
        """mean |u[i+1] - u[i]| along the spatial dimension."""
        return torch.mean(torch.abs(u[:, 1:] - u[:, :-1]))

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> tuple[torch.Tensor, float, float]:
        mse_val = self.mse(pred, target)
        tv_val  = self.total_variation(pred)
        loss    = mse_val + self.tv_weight * tv_val
        return loss, mse_val.item(), tv_val.item()


# ------------------------------------------------------------------
# Training and validation loops
# ------------------------------------------------------------------

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimiser: torch.optim.Optimizer,
    loss_fn: BioLoss,
    device: torch.device,
) -> tuple[float, float, float]:
    model.train()
    sum_loss = sum_mse = sum_tv = 0.0
    n = 0
    for u0, uT in loader:
        u0, uT = u0.to(device), uT.to(device)
        pred = model(u0)
        loss, mse_v, tv_v = loss_fn(pred, uT)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        bs = u0.size(0)
        sum_loss += loss.item() * bs
        sum_mse  += mse_v * bs
        sum_tv   += tv_v * bs
        n += bs
    return sum_loss / n, sum_mse / n, sum_tv / n


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: BioLoss,
    device: torch.device,
) -> tuple[float, float, float]:
    model.eval()
    sum_loss = sum_mse = sum_tv = 0.0
    n = 0
    for u0, uT in loader:
        u0, uT = u0.to(device), uT.to(device)
        pred = model(u0)
        loss, mse_v, tv_v = loss_fn(pred, uT)
        bs = u0.size(0)
        sum_loss += loss.item() * bs
        sum_mse  += mse_v * bs
        sum_tv   += tv_v * bs
        n += bs
    return sum_loss / n, sum_mse / n, sum_tv / n


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # load data
    data = torch.load(args.data_path, map_location="cpu", weights_only=False)
    u0, uT = data["u0"], data["uT"]
    n_total  = u0.shape[0]
    n_train  = int(0.8 * n_total)

    train_ds = TensorDataset(u0[:n_train], uT[:n_train])
    val_ds   = TensorDataset(u0[n_train:], uT[n_train:])
    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_dl   = DataLoader(val_ds,   batch_size=args.batch_size)

    print(f"Samples  train: {n_train}  |  val: {n_total - n_train}")
    print(f"Grid N={data['N']}   nu={data['nu']:.1e}   T={data['T']}\n")

    # two identical models, same init so the comparison is fair
    model_std = BioFNO(
        modes=args.modes, width=args.width, n_layers=args.n_layers,
    ).to(device)
    model_bio = copy.deepcopy(model_std)

    opt_std = torch.optim.Adam(model_std.parameters(), lr=args.lr)
    opt_bio = torch.optim.Adam(model_bio.parameters(), lr=args.lr)

    sched_std = torch.optim.lr_scheduler.CosineAnnealingLR(opt_std, args.epochs)
    sched_bio = torch.optim.lr_scheduler.CosineAnnealingLR(opt_bio, args.epochs)

    loss_std = BioLoss(tv_weight=0.0)              # plain MSE
    loss_bio = BioLoss(tv_weight=args.tv_weight)   # MSE + TV

    os.makedirs("checkpoints", exist_ok=True)

    # training loop
    best_mse_std = best_mse_bio = float("inf")
    log_every = max(1, args.epochs // 20)

    header = (
        f"{'Epoch':>6s}  │  {'Std MSE':>10s}  │  "
        f"{'Bio MSE':>10s}  {'Bio TV':>10s}"
    )
    print(header)
    print("-" * len(header))

    for epoch in range(1, args.epochs + 1):
        train_one_epoch(model_std, train_dl, opt_std, loss_std, device)
        train_one_epoch(model_bio, train_dl, opt_bio, loss_bio, device)

        _, vm_s, _ = evaluate(model_std, val_dl, loss_std, device)
        _, vm_b, vv_b = evaluate(model_bio, val_dl, loss_bio, device)

        sched_std.step()
        sched_bio.step()

        # save best checkpoint
        if vm_s < best_mse_std:
            best_mse_std = vm_s
            torch.save(model_std.state_dict(), "checkpoints/fno_standard.pt")
        if vm_b < best_mse_bio:
            best_mse_bio = vm_b
            torch.save(model_bio.state_dict(), "checkpoints/fno_bio.pt")

        # log
        if epoch % log_every == 0 or epoch == 1:
            print(
                f"{epoch:>6d}  │  {vm_s:10.3e}  │  "
                f"{vm_b:10.3e}  {vv_b:10.3e}"
            )

    print(f"\nBest val MSE   Standard: {best_mse_std:.3e}"
          f"  |  Bio FNO: {best_mse_bio:.3e}")
    print("Checkpoints saved in checkpoints/\n")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train standard FNO and Bio FNO")
    p.add_argument("--data_path",  default="data/burgers_1000.pt")
    p.add_argument("--epochs",     type=int,   default=100)
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--modes",      type=int,   default=16)
    p.add_argument("--width",      type=int,   default=64)
    p.add_argument("--n_layers",   type=int,   default=4)
    p.add_argument("--tv_weight",  type=float, default=0.01,
                   help="TV (lateral inhibition) weight")
    main(p.parse_args())
