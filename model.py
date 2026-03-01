"""
model.py

1D Fourier Neural Operator built from scratch in PyTorch (no neuralop
dependency).  Spectral convolutions handle the global, smooth part of the
solution, and a wide Conv1d at the end (the "local specialist") cleans
up the shock edges that the Fourier layers tend to smear out.

    u0(x)  ->  Lift (1 -> W)
           ->  [SpectralConv1d + Conv1d -> GELU] x L
           ->  Project (W -> 1)
           ->  LocalSpecialist (Conv1d k=15)
           ->  uT(x)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------
# Spectral convolution layer
# ------------------------------------------------------------------

class SpectralConv1d(nn.Module):
    """Learnable convolution in Fourier space.

    Keeps only the lowest `modes` coefficients and applies a complex
    linear map across channels.  Everything above the cutoff is zeroed.
    """

    def __init__(self, in_channels: int, out_channels: int, modes: int):
        super().__init__()
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.modes = modes

        scale = 1.0 / (in_channels * out_channels)
        self.weight = nn.Parameter(
            scale * torch.randn(in_channels, out_channels, modes,
                                dtype=torch.cfloat)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, C_in, N) -> (B, C_out, N)"""
        B, C, N = x.shape
        x_ft = torch.fft.rfft(x, dim=-1)

        out_ft = torch.zeros(
            B, self.out_channels, N // 2 + 1,
            dtype=torch.cfloat, device=x.device,
        )
        # einsum contracts over C_in for the retained modes
        out_ft[:, :, :self.modes] = torch.einsum(
            "bcm, com -> bom",
            x_ft[:, :, :self.modes],
            self.weight,
        )
        return torch.fft.irfft(out_ft, n=N, dim=-1)


# ------------------------------------------------------------------
# Single Fourier block: spectral path + pointwise path, summed, GELU
# ------------------------------------------------------------------

class FourierBlock(nn.Module):
    """One layer of the FNO trunk.  Spectral conv and a 1x1 conv are
    summed then passed through GELU."""

    def __init__(self, width: int, modes: int):
        super().__init__()
        self.spectral = SpectralConv1d(width, width, modes)
        self.local    = nn.Conv1d(width, width, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.spectral(x) + self.local(x))


# ------------------------------------------------------------------
# Full Bio FNO model
# ------------------------------------------------------------------

class BioFNO(nn.Module):
    """FNO with an extra Conv1d at the output for edge sharpening.

    Args:
        modes    : Fourier modes kept per layer  (default 16)
        width    : hidden channel width           (default 64)
        n_layers : how many Fourier blocks        (default 4)
    """

    def __init__(
        self,
        modes: int = 16,
        width: int = 64,
        n_layers: int = 4,
    ):
        super().__init__()

        self.lift = nn.Conv1d(1, width, kernel_size=1)       # lifting

        self.blocks = nn.ModuleList(
            [FourierBlock(width, modes) for _ in range(n_layers)]
        )

        self.project = nn.Conv1d(width, 1, kernel_size=1)    # projection

        # Local specialist: wide kernel in physical space for edge
        # refinement.  k=15 covers ~1.5% of a 1024 point grid, which
        # is roughly the width of a shock transition zone.
        self.local_specialist = nn.Conv1d(
            1, 1, kernel_size=15, padding=7, bias=True,
        )
        # start near identity so it doesn't wreck early training
        nn.init.dirac_(self.local_specialist.weight)
        nn.init.zeros_(self.local_specialist.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N) or (B, 1, N) -> (B, N)"""
        if x.dim() == 2:
            x = x.unsqueeze(1)

        h = self.lift(x)
        for block in self.blocks:
            h = block(h)
        h = self.project(h)

        # local specialist does the edge cleanup in physical space
        h = self.local_specialist(h)

        return h.squeeze(1)


# ------------------------------------------------------------------
# Quick smoke test
# ------------------------------------------------------------------

if __name__ == "__main__":
    net = BioFNO(modes=16, width=64, n_layers=4)
    x = torch.randn(4, 1024)
    y = net(x)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"Input  {tuple(x.shape)}  ->  Output {tuple(y.shape)}")
    print(f"Parameters: {n_params:,}")
