"""Generate educational figures for the SSM learning notes.

Styling follows a validated categorical palette (slots 1-3 clear the
all-pairs CVD and normal-vision floors in light mode), a single-hue blue
sequential ramp for magnitude, thin marks, and hairline recessive chrome.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from numpy.linalg import eigvals

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(OUT, exist_ok=True)

# --- palette -----------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

S1 = "#2a78d6"   # categorical slot 1 (blue)
S2 = "#eb6834"   # categorical slot 2 (orange)
S3 = "#1baf7a"   # categorical slot 3 (aqua)

# blue sequential ramp, steps 100 -> 700
RAMP = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
        "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
        "#184f95", "#104281", "#0d366b"]
BLUES = LinearSegmentedColormap.from_list("ssm_blues", RAMP)
# ordinal ramp: nearest-surface step must still clear 2:1 -> start at 250
ORDINAL = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 10.5,
    "text.color": INK,
    "axes.labelcolor": INK_2,
    "axes.titlesize": 11.5,
    "axes.titleweight": "semibold",
    "axes.titlecolor": INK,
    "axes.titlepad": 10,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.alpha": 1.0,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.labelcolor": INK_2,
    "ytick.labelcolor": INK_2,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 9.5,
    "legend.labelcolor": INK_2,
    "lines.linewidth": 2.0,
    "lines.markersize": 5,
})


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    print("wrote", path)


def label_end(ax, x, y, text, color, dx=0.0, dy=0.0, ha="left", va="center"):
    """Selective direct label at a series endpoint."""
    ax.annotate(text, xy=(x, y), xytext=(x + dx, y + dy),
                color=color, fontsize=9.5, fontweight="semibold",
                ha=ha, va=va)


def fig01():
    t = np.linspace(0, 8, 400)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    series = [
        (0.3, S1, r"slow forget  $\lambda=-0.3$"),
        (1.0, S2, r"medium  $\lambda=-1$"),
        (3.0, S3, r"fast forget  $\lambda=-3$"),
    ]
    for a, c, label in series:
        ax.plot(t, np.exp(-a * t), color=c, label=label)
    for a, c, label in series:
        ax.plot(0, 1.0, "o", color=c, mec=SURFACE, mew=2, zorder=5)
    ax.set_xlabel("lag $t$")
    ax.set_ylabel(r"impulse response $k(t)$")
    ax.set_title("Continuous SSM memory: how a past spike fades")
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 1.05)
    ax.legend()
    save(fig, "fig01_impulse_response.png")


def fig02():
    t = np.linspace(0, 8, 400)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    k = np.exp(-0.25 * t) * np.cos(2.5 * t)
    ax.plot(t, k, color=S1)
    ax.plot(t, np.exp(-0.25 * t), color=MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.plot(t, -np.exp(-0.25 * t), color=MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.axhline(0, color=AXIS, lw=0.8)
    label_end(ax, 6.2, np.exp(-0.25 * 6.2) + 0.06, "decay envelope", MUTED)
    ax.set_xlabel("lag $t$")
    ax.set_ylabel(r"$k(t)=e^{\alpha t}\cos(\omega t)$")
    ax.set_title("Complex eigenvalues: decaying oscillation (ringing memory)")
    ax.set_xlim(0, 8)
    save(fig, "fig02_oscillatory_kernel.png")


def fig03():
    a, Delta = 1.0, 0.4
    t_c = np.linspace(0, 6, 500)
    k_c = np.exp(-a * t_c)
    ks = np.arange(0, int(6 / Delta) + 1)
    k_d = np.exp(-a * Delta * ks)
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(t_c, k_c, color=S1, label=r"continuous  $e^{-at}$")
    markers, stems, base = ax.stem(
        ks * Delta, k_d, basefmt=" ", label=rf"ZOH samples  $\Delta={Delta}$")
    plt.setp(stems, color=S2, linewidth=1.4)
    plt.setp(markers, color=S2, markersize=5,
             markeredgecolor=SURFACE, markeredgewidth=1.5)
    ax.set_xlabel("time")
    ax.set_ylabel("memory of a unit spike")
    ax.set_title("Discretization samples the continuous fade at token steps")
    ax.set_xlim(-0.15, 6)
    ax.set_ylim(0, 1.05)
    ax.legend()
    save(fig, "fig03_discretization.png")


def fig04():
    L = 200
    m = np.arange(L)
    lams = -np.array([0.02, 0.08, 0.25, 1.0, 3.0])
    weights = np.array([0.35, 0.25, 0.2, 0.12, 0.08])
    modes = np.exp(np.outer(m, lams)) * weights
    K = modes.sum(axis=1)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    # modes are ordered by decay rate -> ordinal ramp, not categorical hues
    for i in range(len(lams)):
        ax.plot(m, modes[:, i], color=ORDINAL[i], lw=1.5,
                label=rf"mode  $\lambda={lams[i]}$")
    ax.plot(m, K, color=INK, lw=2.4, label=r"sum = full kernel $K_m$")
    label_end(ax, 150, modes[150, 0] + 0.012, "slowest mode survives", ORDINAL[0])
    ax.set_xlabel("lag $m$ (tokens)")
    ax.set_ylabel("weight")
    ax.set_title("Diagonal SSM kernel = sum of geometric modes")
    ax.legend(fontsize=8.5, ncol=2)
    ax.set_xlim(0, L)
    ax.set_ylim(0, None)
    save(fig, "fig04_multiscale_kernel.png")


def zoh_diag(lam, B, delta):
    Abar = np.exp(lam * delta)
    Bbar = np.where(
        np.abs(lam) < 1e-8,
        B * delta,
        B * (np.expm1(lam * delta) / lam),
    )
    return Abar, Bbar


def fig05():
    rng = np.random.default_rng(0)
    N, L, delta = 8, 256, 0.05
    lam = -np.linspace(0.1, 2.0, N)
    B = rng.normal(size=N)
    C = rng.normal(size=N)
    Abar, Bbar = zoh_diag(lam, B, delta)
    u = rng.normal(size=L)
    x = np.zeros(N)
    ys = []
    for uk in u:
        x = Abar * x + Bbar * uk
        ys.append(C @ x)
    y_scan = np.array(ys)
    K = np.zeros(L)
    v = Bbar.copy()
    for m in range(L):
        K[m] = C @ v
        v = Abar * v
    n = 1
    while n < 2 * L:
        n *= 2
    y_fft = np.fft.irfft(np.fft.rfft(K, n) * np.fft.rfft(u, n), n)[:L]
    err = np.abs(y_scan - y_fft)
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.4))
    axes[0].plot(y_scan[:80], color=S1, label="recurrent scan")
    axes[0].plot(y_fft[:80], color=S2, lw=1.6, ls=(0, (5, 3)),
                 label="FFT convolution")
    axes[0].set_title("LTI identity: scan output equals FFT($K$) $*$ $u$")
    axes[0].set_ylabel("$y$")
    axes[0].set_xlim(0, 79)
    axes[0].legend()
    axes[1].semilogy(err, color=S1, lw=1.4)
    axes[1].set_xlabel("time index $k$")
    axes[1].set_ylabel(r"$|$scan $-$ fft$|$")
    axes[1].set_title(f"Absolute error stays at machine precision "
                      f"(max = {err.max():.1e})")
    axes[1].set_xlim(0, L - 1)
    save(fig, "fig05_scan_vs_fft.png")


def fig06():
    rng = np.random.default_rng(1)
    L = 120
    t = np.arange(L)
    u = 0.15 * rng.normal(size=L)
    spike_pos = [20, 55, 90]
    for p in spike_pos:
        u[p] += 3.0
    lam = -np.array([0.3, 0.8, 1.5])
    B = np.ones(3)
    C = np.array([0.5, 0.3, 0.2])
    Abar, Bbar = zoh_diag(lam, B, 0.2)
    x = np.zeros(3)
    y_lti = []
    for uk in u:
        x = Abar * x + Bbar * uk
        y_lti.append(C @ x)
    y_lti = np.array(y_lti)
    x = np.zeros(3)
    y_sel = []
    for uk in u:
        delta_k = 0.05 + 0.6 * (abs(uk) > 1.0)
        Abar_k = np.exp(lam * delta_k)
        Bbar_k = np.where(
            np.abs(lam) < 1e-8,
            B * delta_k,
            B * (np.expm1(lam * delta_k) / lam),
        )
        x = Abar_k * x + Bbar_k * uk
        y_sel.append(C @ x)
    y_sel = np.array(y_sel)
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.6), sharex=True)
    for ax in axes:
        for p in spike_pos:
            ax.axvline(p, color=GRID, lw=6, zorder=0)
    axes[0].plot(t, u, color=INK_2, lw=1.2)
    axes[0].set_ylabel("input $u$")
    axes[0].set_title("Selective copying intuition: spikes buried in noise")
    axes[1].plot(t, y_lti, color=S1)
    axes[1].set_ylabel("LTI $y$")
    axes[1].set_title(r"Fixed $\Delta$: spikes blurred into the noise floor")
    axes[2].plot(t, y_sel, color=S2)
    axes[2].set_ylabel("selective $y$")
    axes[2].set_xlabel("token index")
    axes[2].set_title(r"Selective $\Delta(u)$: reacts hard at spikes, stays calm between")
    axes[2].set_xlim(0, L - 1)
    save(fig, "fig06_selective_vs_lti.png")


def fig07():
    Lvals = np.array([512, 1024, 2048, 4096, 8192, 16384, 32768], dtype=float)
    attn = Lvals ** 2
    ssm = Lvals * 64
    a_rel, s_rel = attn / attn[0], ssm / ssm[0]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.loglog(Lvals, a_rel, "o-", color=S1, mec=SURFACE, mew=1.5,
              label=r"Attention  $\sim L^2$")
    ax.loglog(Lvals, s_rel, "s-", color=S2, mec=SURFACE, mew=1.5,
              label=r"SSM scan  $\sim L\cdot N$")
    label_end(ax, Lvals[-1], a_rel[-1] * 1.6, f"{a_rel[-1]:.0f}$\\times$", S1,
              ha="right")
    label_end(ax, Lvals[-1], s_rel[-1] * 1.6, f"{s_rel[-1]:.0f}$\\times$", S2,
              ha="right")
    ax.set_xlabel("sequence length $L$")
    ax.set_ylabel("relative compute (vs $L=512$)")
    ax.set_title("Long context: quadratic vs linear growth")
    ax.legend(loc="upper left")
    save(fig, "fig07_complexity.png")


def fig08():
    L = np.array([1, 2, 4, 8, 16, 32, 64, 128], dtype=np.int64) * 1024
    layers, d = 32, 4096
    kv = 2 * layers * L.astype(np.float64) * d * 2          # FP16 KV-cache
    ssm = np.full(L.shape, layers * d * 16 * 2, dtype=float)  # N=16 state
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.loglog(L / 1024, kv / 1024 ** 3, "o-", color=S1, mec=SURFACE, mew=1.5,
              label="Transformer KV-cache")
    ax.loglog(L / 1024, ssm / 1024 ** 3, "s-", color=S2, mec=SURFACE, mew=1.5,
              label="SSM state ($N=16$)")
    label_end(ax, 118, kv[-1] / 1024 ** 3 * 0.42,
              f"{kv[-1] / 1024 ** 3:.0f} GB", S1, ha="right", va="top")
    label_end(ax, 118, ssm[-1] / 1024 ** 3 * 2.6,
              f"{ssm[-1] / 1024 ** 2:.0f} MB  — flat", S2,
              ha="right", va="bottom")
    ax.set_xlabel("context length (thousands of tokens)")
    ax.set_ylabel("decode memory (GB, schematic FP16)")
    ax.set_title("Decode memory: KV grows with $L$; SSM state does not")
    ax.legend(loc="upper left")
    save(fig, "fig08_memory_growth.png")


def _panel(ax, x, y, w, h, text, face, fg=INK, fs=9.5):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=face,
                               edgecolor=SURFACE, lw=2.0, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=fg, zorder=3)


def fig09():
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    ax.set_xlim(0.5, 9.7)
    ax.set_ylim(1.15, 5.75)
    ax.axis("off")
    ax.grid(False)
    boxes = [
        (1.0, 4.4, 2.2, 1.05, "Registers\nfastest, tiny", ORDINAL[2], "#ffffff"),
        (3.9, 4.4, 2.4, 1.05, "SRAM / shared\non-SM scratch", ORDINAL[1], INK),
        (7.0, 4.4, 2.0, 1.05, "L2 cache", ORDINAL[0], INK),
        (2.5, 2.1, 5.0, 1.35, "HBM (GPU RAM)\nlarge, ~100x slower", "#f0efec", INK),
    ]
    for x, y, w, h, text, c, fg in boxes:
        _panel(ax, x, y, w, h, text, c, fg=fg)
    ax.annotate("", xy=(5.0, 4.3), xytext=(5.0, 3.55),
                arrowprops=dict(arrowstyle="<->", lw=1.2, color=MUTED))
    ax.text(5.2, 3.92, "every HBM round-trip costs ~100x an SRAM access",
            fontsize=9, color=INK_2, va="center")
    ax.text(5.0, 1.5, "Fused kernels keep the SSM state on-chip for the whole "
                      "sequence:\nload once, scan, write once.",
            ha="center", fontsize=9.5, color=INK_2)
    ax.set_title("GPU memory hierarchy: why the fused Mamba scan exists",
                 pad=12, loc="left")
    save(fig, "fig09_gpu_hierarchy.png")


def fig10():
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    ax.set_xlim(-0.6, 9.4)
    ax.set_ylim(-0.6, 4.9)
    ax.axis("off")
    ax.grid(False)

    def node(x, y, face, text, fg=INK, r=0.3):
        ax.add_patch(plt.Circle((x, y), r, facecolor=face, edgecolor=SURFACE,
                                lw=2.0, zorder=3))
        ax.text(x, y, text, ha="center", va="center", fontsize=8.5,
                color=fg, zorder=4)

    for i in range(8):
        node(i, 0, ORDINAL[0], f"P{i+1}", r=0.29)
    for i, x in enumerate([0.5, 2.5, 4.5, 6.5]):
        ax.plot([2 * i, x], [0.29, 1.21], color=AXIS, lw=1.0, zorder=1)
        ax.plot([2 * i + 1, x], [0.29, 1.21], color=AXIS, lw=1.0, zorder=1)
        node(x, 1.5, ORDINAL[1], r"$\otimes$", r=0.29)
    for x, kids in [(1.5, [0.5, 2.5]), (5.5, [4.5, 6.5])]:
        for k in kids:
            ax.plot([k, x], [1.79, 2.71], color=AXIS, lw=1.0, zorder=1)
        node(x, 3.0, ORDINAL[2], r"$\otimes$", fg="#ffffff", r=0.29)
    for k in [1.5, 5.5]:
        ax.plot([k, 3.5], [3.29, 3.91], color=AXIS, lw=1.0, zorder=1)
    node(3.5, 4.2, ORDINAL[3], r"$\otimes$", fg="#ffffff", r=0.31)
    ax.text(7.6, 3.6, "depth  $\\sim \\log L$\nwork  $\\sim L$",
            fontsize=10, color=INK_2, va="center")
    ax.text(7.6, 0.0, "per-token\naffine maps", fontsize=9, color=MUTED,
            va="center")
    ax.set_title("Parallel associative scan (Blelloch prefix tree)",
                 pad=8, loc="left")
    save(fig, "fig10_parallel_scan.png")


def hippo_legt(N):
    A = np.zeros((N, N))
    for n in range(N):
        for k in range(N):
            if n > k:
                A[n, k] = -np.sqrt((2 * n + 1) * (2 * k + 1))
            elif n == k:
                A[n, k] = -(n + 1)
    return A


def fig11():
    ev = eigvals(hippo_legt(32))
    fig, ax = plt.subplots(figsize=(6.5, 5.0))
    ax.axvspan(ax.get_xlim()[0], 0, color=GRID, alpha=0.45, zorder=0)
    ax.scatter(ev.real, ev.imag, s=46, facecolor=S1, edgecolors=SURFACE,
               linewidths=1.5, zorder=3)
    ax.axvline(0, color=AXIS, lw=1.0)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel(r"$\mathrm{Re}(\lambda)$")
    ax.set_ylabel(r"$\mathrm{Im}(\lambda)$")
    ax.set_title("HiPPO-LegT eigenvalues ($N=32$):\nevery pole in the stable "
                 "left half-plane")
    ax.text(0.02, 0.03, "stable region", transform=ax.transAxes,
            fontsize=9, color=MUTED)
    ax.set_aspect("equal", adjustable="datalim")
    save(fig, "fig11_hippo_eigs.png")


def fig12():
    fig, ax = plt.subplots(figsize=(7.6, 3.9))
    ax.set_xlim(0.0, 11.2)
    ax.set_ylim(0.3, 3.25)
    ax.axis("off")
    ax.grid(False)
    # emphasis pattern: the selective SSM is the point; everything else recedes
    stages = [
        (0.2, 1.5, 1.5, 1.05, "Input\n$u$", "#f0efec", INK),
        (2.0, 1.5, 1.6, 1.05, "Linear\nexpand", "#e6edf5", INK),
        (3.9, 1.5, 1.5, 1.05, "Conv1d\nlocal", "#e6edf5", INK),
        (5.7, 1.5, 1.8, 1.05, "Selective\nSSM", S1, "#ffffff"),
        (7.8, 1.5, 1.4, 1.05, "Gate\nSiLU", "#e6edf5", INK),
        (9.5, 1.5, 1.5, 1.05, "Project\n+ resid", "#f0efec", INK),
    ]
    for x, y, w, h, t, c, fg in stages:
        _panel(ax, x, y, w, h, t, c, fg=fg)
    for x0, x1 in [(1.7, 2.0), (3.6, 3.9), (5.4, 5.7), (7.5, 7.8), (9.2, 9.5)]:
        ax.annotate("", xy=(x1, 2.02), xytext=(x0, 2.02),
                    arrowprops=dict(arrowstyle="->", lw=1.3, color=MUTED))
    ax.text(6.6, 2.85, "long-range, content-aware memory", ha="center",
            fontsize=9, color=S1, fontweight="semibold")
    ax.text(6.0, 0.55, "One Mamba block, stacked dozens of times",
            ha="center", fontsize=10, color=INK_2)
    ax.set_title("Inside a Mamba layer", pad=8, loc="left")
    save(fig, "fig12_mamba_block.png")


def fig13():
    a_vals = np.linspace(0.2, 3.0, 200)
    d_vals = np.linspace(0.02, 0.5, 200)
    A, D = np.meshgrid(a_vals, d_vals)
    H = np.log(2) / (A * D)
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    im = ax.pcolormesh(a_vals, d_vals, H, shading="auto", cmap=BLUES,
                       norm="log")
    cs = ax.contour(a_vals, d_vals, H, levels=[2, 10, 50, 200],
                    colors=[SURFACE], linewidths=0.9)
    ax.clabel(cs, fmt="%d steps", fontsize=8.5, colors=[SURFACE])
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("half-life (steps)", color=INK_2)
    cb.outline.set_edgecolor(AXIS)
    ax.grid(False)
    ax.set_xlabel(r"decay rate $a$   (where $A=-a$)")
    ax.set_ylabel(r"step size $\Delta$")
    ax.set_title(r"Scalar ZOH half-life  $m_{1/2}=\ln 2/(a\Delta)$")
    save(fig, "fig13_halflife.png")


def fig14():
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.set_xlim(0.1, 9.9)
    ax.set_ylim(0.3, 5.65)
    ax.axis("off")
    ax.grid(False)
    items = [
        (0.3, 4.1, 2.8, 1.3, "Long document\n/ code repo", "#f0efec", INK),
        (3.5, 4.1, 3.0, 1.3, "Hybrid LM\n(fused GPU kernels)", "#e6edf5", INK),
        (6.9, 4.1, 2.8, 1.3, "API / IDE\ncompletion", "#f0efec", INK),
        (0.3, 1.5, 2.8, 1.3, "Prefill\n(prompt encode)", "#e6edf5", INK),
        (3.5, 1.5, 3.0, 1.3, "State cache\n$O(N)$, not $O(L)$", S1, "#ffffff"),
        (6.9, 1.5, 2.8, 1.3, "Decode loop\nflat tokens/s", "#e6edf5", INK),
    ]
    for x, y, w, h, t, c, fg in items:
        _panel(ax, x, y, w, h, t, c, fg=fg)
    for y in (4.75, 2.15):
        for x0, x1 in [(3.1, 3.5), (6.5, 6.9)]:
            ax.annotate("", xy=(x1, y), xytext=(x0, y),
                        arrowprops=dict(arrowstyle="->", lw=1.3, color=MUTED))
    ax.annotate("", xy=(1.7, 2.85), xytext=(1.7, 4.05),
                arrowprops=dict(arrowstyle="->", lw=1.3, color=MUTED))
    ax.text(5.0, 0.6, "The economic win: many concurrent long sessions "
                      "without per-user KV growth",
            ha="center", fontsize=9.5, color=INK_2)
    ax.set_title("Serving path: long context in, flat state out",
                 pad=10, loc="left")
    save(fig, "fig14_industry_pipeline.png")


if __name__ == "__main__":
    for fn in [
        fig01, fig02, fig03, fig04, fig05, fig06, fig07,
        fig08, fig09, fig10, fig11, fig12, fig13, fig14,
    ]:
        fn()
    print("done")
