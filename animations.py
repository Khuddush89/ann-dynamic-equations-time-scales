"""Generate colorful animated motion plots (GIFs) for the GitHub repository."""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import harmonic as h
import population as p

os.makedirs("animations", exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": "#fbfcff",
    "figure.facecolor": "#ffffff",
})

PALETTE = {
    "indigo": "#3b5bdb",
    "coral": "#e8590c",
    "teal": "#0ca678",
    "magenta": "#ae3ec9",
    "gold": "#f59f00",
    "crimson": "#e03131",
    "slate": "#343a40",
}


def make_harmonic_gif():
    H = np.loadtxt("logs/harmonic.csv", delimiter=",", skiprows=1)
    epochs = H[:, 0]
    mean_err = H[:, 2]
    # Sample frames densely at start, smoothly through 2008, plus hold frames
    idx = np.unique(np.r_[
        np.arange(0, 40, 2),
        np.arange(40, 200, 10),
        np.linspace(200, len(H) - 1, 35, dtype=int),
        np.full(8, len(H) - 1, dtype=int),
    ])
    # Preserve hold frames at end
    idx = np.r_[np.unique(idx[:-8]), np.full(8, len(H) - 1, dtype=int)]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.2, 3.8), layout="constrained")
    fig.suptitle(
        "Harmonic Time-Scale ANN Backpropagation (2,008 Epochs, $\\beta = 0.1$)",
        fontsize=13, fontweight="bold", color="#1e293b",
    )

    # Panel 1: Mean half-squared error
    ax1.set_yscale("log")
    ax1.set_xlim(0, 2080)
    ax1.set_ylim(7e-3, 1.0)
    ax1.axhline(0.01, color=PALETTE["crimson"], ls="--", lw=1.3, label="Tolerance (0.01)")
    ax1.set_xlabel("Epoch", fontweight="bold")
    ax1.set_ylabel("Mean half-squared error", fontweight="bold")
    ax1.set_title("Loss Convergence", fontweight="bold", color=PALETTE["indigo"])
    ax1.grid(alpha=0.22)
    line_err, = ax1.plot([], [], color=PALETTE["indigo"], lw=2.3, label="$\\overline{E}$")
    dot_err, = ax1.plot([], [], "o", color=PALETTE["coral"], ms=7, zorder=5)
    ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

    # Panel 2: Target vs ANN output on harmonic grid
    ax2.plot(h.T, h.T, "o-", color=PALETTE["indigo"], lw=2.0, mfc="white", ms=6, label="Target $u(\\xi)=\\xi$")
    line_pred, = ax2.plot([], [], "s--", color=PALETTE["coral"], lw=2.0, ms=5.5, label="ANN $s_1(\\xi)$")
    ax2.set_xlim(0.04, 1.06)
    ax2.set_ylim(-0.95, 1.08)
    ax2.set_xlabel("$\\xi \\in \\mathbb{T}$", fontweight="bold")
    ax2.set_ylabel("Output", fontweight="bold")
    ax2.set_title("Approximation on Harmonic $\\mathbb{T}$", fontweight="bold", color=PALETTE["coral"])
    ax2.grid(alpha=0.22)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    txt_ep = ax2.text(
        0.97, 0.06, "", transform=ax2.transAxes, ha="right", va="bottom",
        fontsize=9.5, fontweight="bold", color="#1e293b",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#eef2ff", edgecolor="#3b5bdb", lw=1),
    )

    # Panel 3: Weight trajectories
    ax3.set_xlim(0, 2080)
    ax3.set_ylim(-1.38, 0.78)
    ax3.axhline(0, color="#adb5bd", lw=0.9, ls=":")
    ax3.set_xlabel("Epoch", fontweight="bold")
    ax3.set_ylabel("Weight value", fontweight="bold")
    ax3.set_title("Weight Trajectories ($m_j, d_j$)", fontweight="bold", color=PALETTE["teal"])
    ax3.grid(alpha=0.22)
    w_colors = [PALETTE["indigo"], PALETTE["coral"], PALETTE["teal"]]
    m_lines = [ax3.plot([], [], "-", color=w_colors[j], lw=1.9, label=f"$m_{j+1}$")[0] for j in range(3)]
    d_lines = [ax3.plot([], [], "--", color=w_colors[j], lw=1.9, label=f"$d_{j+1}$")[0] for j in range(3)]
    ax3.legend(frameon=False, fontsize=8, ncol=2, loc="lower left")

    def update(frame_idx):
        k = int(idx[frame_idx])
        line_err.set_data(epochs[:k+1], mean_err[:k+1])
        dot_err.set_data([epochs[k]], [mean_err[k]])
        preds = h.evaluate(H[k, 3:])[2]
        line_pred.set_data(h.T, preds)
        txt_ep.set_text(f"Epoch {int(epochs[k]):4d}\nLoss = {mean_err[k]:.5f}")
        for j in range(3):
            m_lines[j].set_data(epochs[:k+1], H[:k+1, 3 + j])
            d_lines[j].set_data(epochs[:k+1], H[:k+1, 6 + j])
        return [line_err, dot_err, line_pred, txt_ep, *m_lines, *d_lines]

    anim = FuncAnimation(fig, update, frames=len(idx), interval=95, blit=False)
    anim.save("animations/harmonic_training.gif", writer=PillowWriter(fps=11), dpi=115)
    plt.close(fig)
    print("Saved animations/harmonic_training.gif")


def make_population_gif():
    pop = np.loadtxt("logs/population.csv", delimiter=",", skiprows=1)
    P = [np.loadtxt(f"logs/population_{k}.csv", delimiter=",", skiprows=1) for k in range(6)]
    x_dense = np.linspace(0, 1, 201)
    seg_colors = ["#3b5bdb", "#0ca678", "#f59f00", "#e8590c", "#ae3ec9", "#e03131"]

    # Build frame schedule: for each segment k=0..5, animate training epochs, then show jump
    ep_steps = [0, 5, 20, 80, 300, 1000, 3000]
    frames = []
    for k in range(6):
        for ep in ep_steps:
            frames.append((k, ep, False))
        if k < 5:
            frames.append((k, 3000, True))
    # Hold final frame
    for _ in range(10):
        frames.append((5, 3000, False))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11.2, 5.2), gridspec_kw={"height_ratios": [2.2, 1.0]}, layout="constrained"
    )
    fig.suptitle(
        "Hybrid Time-Scale Population Dynamics: Continuous Decay + Discrete Reproduction Jumps",
        fontsize=12.5, fontweight="bold", color="#1e293b",
    )

    def update(f_i):
        cur_k, cur_ep, show_jump = frames[f_i]
        ax1.clear()
        ax2.clear()
        ax1.set_xlim(-0.35, 11.4)
        ax1.set_ylim(0.32, 1.08)
        ax1.set_xticks(range(12))
        ax1.set_ylabel("Population $\\phi(\\xi)$", fontweight="bold")
        ax1.grid(alpha=0.22)

        ax2.set_xlim(-0.35, 11.4)
        ax2.set_ylim(-3.5, 8.8)
        ax2.axhline(0, color="#adb5bd", lw=0.9, ls=":")
        ax2.set_xticks(range(12))
        ax2.set_xlabel("Hybrid Time Scale $\\xi \\in \\bigcup_{k=0}^{5}[2k, 2k+1]$", fontweight="bold")
        ax2.set_ylabel("$10^3(\\phi_{\\mathrm{ANN}}-\\phi_{\\mathrm{exact}})$", fontweight="bold")
        ax2.grid(alpha=0.22)

        # Draw faint exact reference across all 6 seasons
        for k in range(6):
            t = 2 * k + x_dense
            ref = p.exact_phi(t)
            ax1.plot(t, ref, "-", color="#cbd5e1", lw=2.0, zorder=1)

        # Draw completed + active segments
        for k in range(cur_k + 1):
            t = 2 * k + x_dense
            ref = p.exact_phi(t)
            ep = 3000 if k < cur_k else cur_ep
            y, _ = p.state(x_dense, P[k][ep], pop[k, 1])
            ax1.plot(t, ref, "-", color="#1e293b", lw=2.1, label="Exact" if k == 0 else None, zorder=2)
            ax1.plot(
                t, y, "--", color=seg_colors[k], lw=2.2,
                label="ANN (per season)" if k == 0 else None, zorder=3,
            )
            ax1.plot(t[::40], y[::40], "s", color=seg_colors[k], mfc="white", ms=4.5, zorder=4)
            ax2.plot(t, 1000 * (y - ref), color=seg_colors[k], lw=2.0)

            # Draw jump arrow for completed transitions
            if k < cur_k or (k == cur_k and show_jump and k < 5):
                y_end = pop[k, 2]
                y_next = pop[k + 1, 1]
                ax1.annotate(
                    "", xy=(2 * k + 2, y_next), xytext=(2 * k + 1, y_end),
                    arrowprops=dict(arrowstyle="->", color=PALETTE["coral"], lw=1.7, ls=":"),
                )
                ax1.text(
                    2 * k + 1.5, 0.5 * (y_end + y_next) + 0.045, "$\\times 1.5$",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=PALETTE["coral"],
                )

        badge = f"Season $k={cur_k}$ ($[{2*cur_k},{2*cur_k+1}]$)  |  Epoch {cur_ep:4d}"
        if show_jump:
            badge += "  |  Jump $A_{k+1} = 1.5\\,\\phi_{T,k}(1)$"
        ax1.text(
            0.99, 0.94, badge, transform=ax1.transAxes, ha="right", va="top",
            fontsize=9.5, fontweight="bold", color="#1e293b",
            bbox=dict(boxstyle="round,pad=0.32", facecolor="#fff4e6", edgecolor=PALETTE["coral"], lw=1),
        )
        ax1.legend(frameon=False, loc="lower left", fontsize=9)

    anim = FuncAnimation(fig, update, frames=len(frames), interval=130, blit=False)
    anim.save("animations/population_hybrid.gif", writer=PillowWriter(fps=8), dpi=115)
    plt.close(fig)
    print("Saved animations/population_hybrid.gif")


def make_activations_gif():
    x_cont = np.linspace(-6, 6, 301)
    m = np.arange(11)
    grids = [2.0 ** m, m * (m + 1) / 2.0, m * m]
    betas = [2.0, 0.5, 0.5]
    titles = [
        "Unipolar Sigmoid ($\\mathbb{T}=2^{\\mathbb{N}_0}$)",
        "Bipolar Sigmoid (Triangular $\\mathbb{T}$)",
        "Hyperbolic Tangent $\\tanh_\\alpha$ (Quadratic $\\mathbb{T}$)",
    ]
    colors = [PALETTE["indigo"], PALETTE["teal"], PALETTE["magenta"]]
    tau0_vals = np.linspace(-2.0, 2.0, 36)
    tau0_vals = np.r_[tau0_vals, tau0_vals[::-1][1:]]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.7), layout="constrained")
    fig.suptitle(
        "Time-Scale Exponential Activation Functions: Continuous ($\\mathbb{R}$) vs. Discrete Graininess",
        fontsize=12.5, fontweight="bold", color="#1e293b",
    )

    def act(j, y):
        return [y / (1 + y), (y - 1) / (y + 1), (y * y - 1) / (y * y + 1)][j]

    # Precompute discrete E arrays
    E_base = [np.r_[1.0, np.cumprod(1.0 + betas[j] * np.diff(grids[j]))] for j in range(3)]

    def update(f_i):
        t0 = tau0_vals[f_i]
        disc_idx = int(np.clip(np.round((t0 + 2.0) / 4.0 * 4), 0, 4))
        for j, ax in enumerate(axes):
            ax.clear()
            s = np.exp(x_cont - t0)
            ax.plot(x_cont, act(j, s), "-", color=colors[j], lw=2.4, label=f"Continuous ($\\tau_0={t0:+.1f}$)")
            E = E_base[j] / E_base[j][disc_idx]
            # Map discrete index m in [0..10] onto [-5..5] visually or plot twin-style: plot m-5 for clean overlay
            ax.plot(
                m - 5, act(j, E), "o--", color=PALETTE["coral"], mfc="white", ms=5.5, lw=1.5,
                label=f"Discrete ($\\tau_0={int(grids[j][disc_idx])}$)",
            )
            ax.set_xlim(-6, 6)
            ax.set_ylim(-1.12 if j > 0 else -0.08, 1.12)
            ax.set_title(titles[j], fontweight="bold", color=colors[j], fontsize=10.5)
            ax.set_xlabel("$\\tau$ (cont.) / $m-5$ (disc.)", fontweight="bold", fontsize=9)
            if j == 0:
                ax.set_ylabel("Activation output", fontweight="bold")
            ax.grid(alpha=0.22)
            ax.legend(frameon=False, fontsize=8, loc="lower right")

    anim = FuncAnimation(fig, update, frames=len(tau0_vals), interval=90, blit=False)
    anim.save("animations/timescale_activations.gif", writer=PillowWriter(fps=10), dpi=110)
    plt.close(fig)
    print("Saved animations/timescale_activations.gif")


if __name__ == "__main__":
    make_harmonic_gif()
    make_population_gif()
    make_activations_gif()
