# Inverse PINN for the 1D Heat Equation

Finding the thermal diffusivity **α** of a rod from scattered temperature measurements, using a Physics-Informed Neural Network (PINN) built with [DeepXDE](https://github.com/lululxvi/deepxde).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AdityaWarrier2006/PINN-1D-Heat-Fourier_Law/blob/main/Notebooks/quickstart_IPINN.ipynb)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## The problem

Heat flow in a 1D rod follows the heat equation (from Fourier's law):

$$\frac{\partial T}{\partial t} = \alpha \frac{\partial^2 T}{\partial x^2}, \qquad x \in [0, 1],\; t \in [0, 20]$$

| Setting | Value |
|---|---|
| Boundary condition | Both ends held at T = 100 |
| Initial condition | T(x, 0) = 25 + 75·(e<sup>−150x</sup> + e<sup>−150(1−x)</sup>) |
| Training data | 1,000 points sampled at random from a synthetic solution |
| True α | 0.01 |
| Starting guess for α | 0.001 |

The network learns the temperature field T(x, t) and the unknown α together, by fitting the measured points while also obeying the PDE, boundary and initial conditions.

## Results

| Run | Learned α | Error vs. true α (0.01) |
|---|---|---|
| `quickstart_IPINN.ipynb` | 0.00994 | 0.6 % |
| `1D_heat_ipinn.ipynb` | 0.00975 | 2.5 % |

<!-- Add your loss curve and a predicted-vs-true temperature plot here, e.g.
![Loss history](images/loss.png)
-->

## Quick start

**Easiest:** click the *Open in Colab* badge above and run all cells.

**On your own machine:**

```bash
git clone https://github.com/AdityaWarrier2006/PINN-1D-Heat-Fourier_Law.git
cd PINN-1D-Heat-Fourier_Law
pip install -r requirements.txt
python train_inverse_PINN.py --iters 15000 --lr 0.001
```

Options for `train_inverse_PINN.py`:

| Flag | Default | Meaning |
|---|---|---|
| `--lr` | 0.001 | Adam learning rate |
| `--iters` | 15000 | Adam iterations (L-BFGS fine-tuning runs after) |
| `--save-path` | `./models/my_ipinn_model` | Where the trained model is saved |

## Method

1. **Network:** fully connected, 4 hidden layers × 50 neurons, tanh activation, output scaled to the 25–100 temperature range.
2. **Loss weights:** PDE 1, boundary 1, initial 1, data 100.
3. **Training:** Adam for 15,000 iterations, then L-BFGS fine-tuning. α is trained as an extra variable.

## Repository layout

```
├── 1D_Heat_Synthetic_Data.mat   # synthetic temperature data (x, t, T)
├── get_data.py                  # loads the .mat file and samples 1,000 points
├── define_system.py             # PDE, geometry, boundary and initial conditions
├── train_inverse_PINN.py        # trains the network and learns α
└── Notebooks/
    ├── quickstart_IPINN.ipynb       # runs the scripts above in Colab
    ├── 1D_heat_ipinn.ipynb          # full step-by-step inverse problem
    ├── 1D_heat_forward_pinn.ipynb   # forward problem (α known)
    └── check_pde_residuals.ipynb    # checks how well the data satisfies the PDE
```

## Roadmap

- [ ] Adaptive loss weights
- [ ] Results under different noise levels

## License

MIT, see [LICENSE](LICENSE).
