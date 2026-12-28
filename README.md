<p align="center">
  <img src="assets/banner.svg" alt="ANN Methods for Dynamic Equations on Time Scales" width="100%"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12+-3b5bdb?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/NumPy-2.x-0ca678?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Matplotlib-3.10+-e8590c?style=for-the-badge&logo=plotly&logoColor=white" alt="Matplotlib"/>
  <img src="https://img.shields.io/badge/Time%20Scales-Delta%20Calculus-ae3ec9?style=for-the-badge" alt="Time Scales"/>
  <img src="https://img.shields.io/badge/License-MIT-f59f00?style=for-the-badge" alt="MIT License"/>
</p>

---

<p><img src="assets/section-overview.svg" alt="Overview & Key Highlights" width="100%"/></p>

Official Python implementation, archived training logs, publication-ready figures, and animated motion plots for:

> **Artificial Neural Network Methods for Dynamic Equations on Time Scales: A Delta-Derivative Backpropagation Approach**  
> *Mahammad Khuddush, Svetlin G. Georgiev, and Praveen Agarwal*

### Key Contributions
| Component | Description | Key Result |
| :--- | :--- | :--- |
| **Time-Scale Activations** | Unipolar sigmoid, bipolar sigmoid, and $\tanh_\alpha$ built from generalized exponentials $e_p(\tau,\tau_0)$ | Unifies $\mathbb{R}$, $2^{\mathbb{N}_0}$, triangular, and quadratic time scales |
| **Harmonic Backpropagation** | Full-batch $\Delta$-derivative backpropagation on $\mathbb{T}=\{1/11,\dots,1/2,1\}$ with bounded $\tanh$ continuation | Reaches $\overline{E} \le 0.01$ in **2,008 epochs** ($0.364\text{ s}$, $\beta=0.1$) |
| **Generalized Monomial IVPs** | Exact trial solutions $\phi_T(\xi,\lambda) = \sum_{j=0}^{n-1}\phi_j h_j(\xi,\xi_0) + h_n(\xi,\xi_0)\aleph(\xi,\lambda)$ | Automatically satisfies 1st-, 2nd-, and $n$th-order initial conditions |
| **Hybrid Population Model** | Continuous decay ($d=0.5$) on $[2k,2k+1]$ + discrete reproduction jumps ($r=0.5$) across 6 seasons | Pooled **RMSE $4.773\times 10^{-3}$**, **MAE $4.287\times 10^{-3}$**, **max $7.416\times 10^{-3}$** |

---

<p><img src="assets/section-animations.svg" alt="Animated Motion Plots" width="100%"/></p>

### 1. Harmonic Time-Scale ANN Backpropagation (2,008 Epochs)
Live evolution of the mean half-squared error $\overline{E}$, network approximation $s_1(\xi)$ vs. target $u(\xi)=\xi$, and input/output weight trajectories $(m_j, d_j)$:

<p align="center">
  <img src="animations/harmonic_training.gif" alt="Harmonic Time-Scale Backpropagation Animation" width="100%"/>
</p>

### 2. Hybrid Time-Scale Population Dynamics (6 Seasons + Reproduction Jumps)
Season-by-season ANN convergence on $\mathbb{T} = \bigcup_{k=0}^{5}[2k, 2k+1]$ with continuous exponential decay, discrete reproduction jumps $A_{k+1} = 1.5\,\phi_{T,k}(1)$, and scaled state error $10^3(\phi_{\text{ANN}} - \phi_{\text{exact}})$:

<p align="center">
  <img src="animations/population_hybrid.gif" alt="Hybrid Population Dynamics Animation" width="100%"/>
</p>

### 3. Time-Scale Exponential Activation Functions
Continuous ($\mathbb{R}$) vs. discrete ($2^{\mathbb{N}_0}$, triangular, quadratic) activation curves as the reference point $\tau_0$ sweeps across the domain:

<p align="center">
  <img src="animations/timescale_activations.gif" alt="Time-Scale Activation Functions Animation" width="100%"/>
</p>

---

<p><img src="assets/section-plots.svg" alt="Publication Static Figures" width="100%"/></p>

All vector PDF figures used in the manuscript live in [`Plots/`](Plots/). Below are inline previews of the core static figures:

| Harmonic Training Error & Output (`Plots/ES.pdf`) | Harmonic Weight Evolution (`Plots/MD.pdf`) |
| :---: | :---: |
| <img src="assets/previews/ES.png" width="100%"/> | <img src="assets/previews/MD.png" width="100%"/> |

| Hybrid Population Fit (`Plots/ff1.pdf`) | Input Weight Convergence (`Plots/ff2.pdf`) |
| :---: | :---: |
| <img src="assets/previews/ff1.png" width="100%"/> | <img src="assets/previews/ff2.png" width="100%"/> |

| Absolute State Error (`Plots/ff5.pdf`) | Differential Residual (`Plots/ff6.pdf`) |
| :---: | :---: |
| <img src="assets/previews/ff5.png" width="100%"/> | <img src="assets/previews/ff6.png" width="100%"/> |

---

<p><img src="assets/section-reproduce.svg" alt="Reproducing the Experiments" width="100%"/></p>

### Installation
```bash
git clone https://github.com/Khuddush89/ann-dynamic-equations-time-scales.git
cd ann-dynamic-equations-time-scales
pip install -r requirements.txt
```

### Verify Archived Results (No Retraining)
```bash
python verify.py
```
Checks all discrete activation products, every logged harmonic gradient step and stopping criterion, directional differences, central-difference population gradients, endpoint propagations, final losses, and pooled error metrics.

### Full Reproduction (Training, Static Plots & Animations)
```bash
python harmonic.py > logs/timing.txt
python population.py >> logs/timing.txt
python verify.py > logs/verification.txt
python First.py && python Second.py && python Third.py
python figures.py
python animations.py
```

### Repository Structure
```text
├── harmonic.py         # Harmonic time-scale ANN backpropagation (Section 3.2)
├── population.py       # Hybrid time-scale 6-season population model (Section 5)
├── verify.py           # Exact verification suite against archived CSV logs
├── figures.py          # Generates publication vector figures (Figs. 4–15)
├── animations.py       # Generates colorful GitHub GIF motion plots
├── First.py            # Schematic diagram: basic feedforward block (Fig. 1)
├── Second.py           # Schematic diagram: 3-4-2 feedforward ANN (Fig. 2)
├── Third.py            # Schematic diagram: 1-3-1 layered ANN (Fig. 3)
├── Plots/              # Publication static figures (PDF & PNG)
├── animations/         # Animated motion plots (GIF)
├── assets/             # SVG banners, headings & README PNG previews
├── logs/               # Archived CSV training logs, timing & verification
└── requirements.txt    # Python dependencies
```

---

<p><img src="assets/section-citation.svg" alt="Citation & License" width="100%"/></p>

```bibtex
@article{khuddush2026ann_timescales,
  author  = {Khuddush, Mahammad and Georgiev, Svetlin G. and Agarwal, Praveen},
  title   = {Artificial Neural Network Methods for Dynamic Equations on Time Scales: A Delta-Derivative Backpropagation Approach},
  year    = {2026},
  note    = {Code and data: https://github.com/Khuddush89/ann-dynamic-equations-time-scales}
}
```

Released under the [MIT License](LICENSE).
