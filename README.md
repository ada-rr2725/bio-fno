# Bio FNO

Fourier Neural Operator with a lateral inhibition inspired loss for shock capturing in the 1D Burgers equation.

---

## Why this exists

### Gibbs phenomenon

Spectral methods (Fourier, Chebyshev) work brilliantly on smooth functions,
but as soon as you throw in a discontinuity like a shock wave, you get this
annoying oscillatory overshoot near the jump.  That's the
[Gibbs phenomenon](https://en.wikipedia.org/wiki/Gibbs_phenomenon).  Fourier
Neural Operators pick up the same bad habit from their spectral convolution
layers: they can't represent sharp edges without ringing.

### Lateral inhibition

Biological nervous systems solved a version of this ages ago.  In the retina
and somatosensory cortex, a process called
[lateral inhibition](https://en.wikipedia.org/wiki/Lateral_inhibition)
sharpens edges by having each neuron suppress its neighbours when it fires.
You end up with crisp boundaries and no ringing.

### Total variation as the mathematical equivalent

Total Variation (TV) regularisation does essentially the same thing:

$$
\mathcal{L}_{\text{TV}}(u) \;=\; \frac{1}{N}\sum_{i=1}^{N-1} \lvert u_{i+1} - u_i \rvert
$$

Penalising the sum of absolute differences between neighbouring points
discourages the parasitic oscillations that Gibbs ringing introduces.  It's
the same idea as lateral inhibition, just expressed as a loss term.

### The loss function

$$
\mathcal{L} \;=\; \underbrace{\text{MSE}(u_{\text{pred}},\, u_{\text{true}})}_{\text{accuracy}}
\;+\; \lambda\;\underbrace{\mathcal{L}_{\text{TV}}(u_{\text{pred}})}_{\text{lateral inhibition}}
$$

$\lambda = 0.01$ by default.

---

## Architecture

```
u0(x)  ->  Lift (Conv1d 1 -> W)
       ->  [SpectralConv1d + Conv1d -> sum -> GELU] x L
       ->  Project (Conv1d W -> 1)
       ->  Local Specialist (Conv1d 1 -> 1, kernel=15)
       ->  uT(x)
```

| Component | What it does |
|---|---|
| **SpectralConv1d** | Learns global, low frequency dynamics in Fourier space |
| **Pointwise Conv1d** | Channel mixing, captures stuff the spectral path misses |
| **Local Specialist** | Wide physical space kernel that sharpens shock edges, a bit like a retinal ganglion cell |

---

## Project structure

```
Bio-FNO/
├── data.py          # PDE solver (pseudospectral RK4) and dataset generation
├── model.py         # BioFNO architecture, pure PyTorch
├── train.py         # Trains standard FNO vs Bio FNO side by side
├── evaluate.py      # Loads checkpoints, plots subsonic/supersonic comparisons
├── requirements.txt
└── README.md
```

---

## Getting started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate training data

```bash
python data.py                                # 1000 simulations, nu=1e-3
python data.py --n_samples 2000 --nu 5e-4     # more samples, sharper shocks
```

This solves the 1D Burgers equation

$$\frac{\partial u}{\partial t} + u\,\frac{\partial u}{\partial x} = \nu\,\frac{\partial^2 u}{\partial x^2}$$

on $[0, 2\pi]$ with periodic boundaries, using a pseudospectral method
with RK4 time stepping.  Each sample maps a random GRF initial condition
$u_0(x)$ to the solution at $T = 1$.  Output goes to `data/` as `.pt`
tensors.

### 3. Train both models

```bash
python train.py                       # 100 epochs, lambda_TV = 0.01
python train.py --epochs 200 --tv_weight 0.02
```

Both models start from identical weights so the only variable is the loss:

| Variant | Loss |
|---|---|
| Standard FNO | MSE |
| Bio FNO | MSE + 0.01 x TV |

Best checkpoints are written to `checkpoints/`.

### 4. Evaluate and plot

```bash
python evaluate.py
```

Produces two figures in `figures/`:

Each figure has the full domain on the left and a zoomed view of the shock
on the right.  The green shaded area shows where Bio FNO improves over the
baseline.

---

## Results

**Subsonic (smooth)** — low gradient test case:

![Subsonic comparison](figures/subsonic_comparison.png)

**Supersonic (shock)** — sharp shock where Gibbs ringing is most visible:

![Supersonic comparison](figures/supersonic_comparison.png)

| Metric | Standard FNO | Bio FNO |
|---|---|---|
| Val MSE | baseline | comparable |
| Shock region TV | higher (ringing) | **lower** (cleaner) |

There's a small accuracy trade off on very smooth regions, but the
oscillatory artefacts near discontinuities are noticeably reduced, which is
what matters for shock dominated problems.

---

## References

1. Z. Li *et al.*, "Fourier Neural Operator for Parametric Partial Differential
   Equations," ICLR 2021.
2. L. I. Rudin, S. Osher, E. Fatemi, "Nonlinear Total Variation Based Noise
   Removal Algorithms," Physica D, 1992.
3. G. von Békésy, *Sensory Inhibition*, Princeton University Press, 1967
   (lateral inhibition in the auditory and somatosensory systems).

---

## Licence

MIT
