"""Generate publication-matched conceptual diagrams for Sections 3 and 4."""
import pathlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

out_dir = pathlib.Path("artifacts/file_generation/ttl=63d/intermediate")
out_dir.mkdir(parents=True, exist_ok=True)

NAVY = "#1b4965"
TEAL = "#1b6b5c"
TERRA = "#b84a39"
SLATE = "#5b6770"
LIGHT_BG = "#f7f9fa"

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "mathtext.fontset": "cm",
    "pdf.fonttype": 42,
})

def gauss2d(X, Y, mu, cov):
    inv = np.linalg.inv(cov)
    dx = X - mu[0]
    dy = Y - mu[1]
    q = inv[0, 0] * dx**2 + (inv[0, 1] + inv[1, 0]) * dx * dy + inv[1, 1] * dy**2
    return np.exp(-0.5 * q) / (2 * np.pi * np.sqrt(np.linalg.det(cov)))

# =========================================================================
# Figure 1: Global MFM proposal schematic
# =========================================================================
fig, ax = plt.subplots(figsize=(8.6, 2.75), layout="constrained")
ax.set_xlim(-0.2, 10.2)
ax.set_ylim(-2.15, 2.35)
ax.axis("off")

# Reference density (left, centered at (1.9, 0.0))
xr = np.linspace(0.0, 3.8, 160)
yr = np.linspace(-1.9, 1.9, 160)
XR, YR = np.meshgrid(xr, yr)
ZR = gauss2d(XR, YR, [1.9, 0.0], np.diag([0.55, 0.55]))
ax.contourf(XR, YR, ZR, levels=np.linspace(0.03, ZR.max(), 6), colors=["#edf2f4", "#dde7ec", "#cad9e2", "#b5cbd8", "#9ebcd0"], alpha=0.85, zorder=1)
ax.contour(XR, YR, ZR, levels=np.linspace(0.04, ZR.max(), 5), colors=[SLATE], linewidths=0.65, alpha=0.65, zorder=2)

# Illustrative reference samples
rng = np.random.default_rng(7)
ref_pts = rng.normal([1.9, 0.0], 0.65, size=(28, 2))
ax.scatter(ref_pts[:, 0], ref_pts[:, 1], s=10, color=SLATE, alpha=0.35, edgecolors="none", zorder=2)

# Target density (right, 2 separated modes at (7.3, 0.72) and (8.6, -0.68))
xt = np.linspace(5.6, 10.1, 180)
yt = np.linspace(-1.9, 1.9, 180)
XT, YT = np.meshgrid(xt, yt)
ZT = 0.5 * gauss2d(XT, YT, [7.25, 0.72], np.diag([0.22, 0.22])) + 0.5 * gauss2d(XT, YT, [8.65, -0.68], np.diag([0.24, 0.24]))
ax.contourf(XT, YT, ZT, levels=np.linspace(0.03, ZT.max(), 6), colors=["#e8f3f0", "#cfe7e1", "#b2d9cf", "#90c8ba", "#6db6a4"], alpha=0.85, zorder=1)
ax.contour(XT, YT, ZT, levels=np.linspace(0.04, ZT.max(), 5), colors=[TEAL], linewidths=0.65, alpha=0.65, zorder=2)

tgt_pts1 = rng.normal([7.25, 0.72], 0.36, size=(16, 2))
tgt_pts2 = rng.normal([8.65, -0.68], 0.38, size=(16, 2))
tgt_pts = np.vstack([tgt_pts1, tgt_pts2])
ax.scatter(tgt_pts[:, 0], tgt_pts[:, 1], s=10, color=TEAL, alpha=0.35, edgecolors="none", zorder=2)

# Key points: x (current), z (pullback), z' (latent RW proposal), y (pushforward)
px = np.array([7.32, 0.76])
pz = np.array([2.20, 0.58])
pzp = np.array([1.72, -0.66])
py = np.array([8.58, -0.62])

for pt, col, lbl, offset in [
    (px, TEAL, r"Current $x$", (0.14, 0.30)),
    (pz, NAVY, r"$z = T^{-1}(x)$", (-0.85, 0.26)),
    (pzp, NAVY, r"$z'$", (-0.34, -0.26)),
    (py, TEAL, r"Proposal $y = T(z')$", (-0.35, -0.45)),
]:
    ax.scatter(pt[0], pt[1], s=42, color=col, edgecolor="white", linewidth=1.0, zorder=6)
    ax.text(pt[0] + offset[0], pt[1] + offset[1], lbl, fontsize=9, fontweight="bold", color=col, zorder=7)

# Arrows: Inverse ODE (x -> z), Latent RW (z -> z'), Forward ODE (z' -> y)
arr_inv = FancyArrowPatch(px, pz, connectionstyle="arc3,rad=0.18", arrowstyle="-|>", mutation_scale=13, lw=1.6, color=NAVY, zorder=5)
arr_rw  = FancyArrowPatch(pz, pzp, connectionstyle="arc3,rad=0.18", arrowstyle="-|>", mutation_scale=11, lw=1.4, linestyle="--", color=TERRA, zorder=5)
arr_fwd = FancyArrowPatch(pzp, py, connectionstyle="arc3,rad=0.16", arrowstyle="-|>", mutation_scale=13, lw=1.6, color=NAVY, zorder=5)
ax.add_patch(arr_inv)
ax.add_patch(arr_rw)
ax.add_patch(arr_fwd)

# Labels on arrows
ax.text(4.78, 1.38, r"Inverse ODE ($1 \to 0$)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=NAVY)
ax.text(4.78, -1.52, r"Forward ODE ($0 \to 1$)", ha="center", va="top", fontsize=9.2, fontweight="bold", color=NAVY)
ax.text(1.02, -0.10, "Latent random walk\n" + r"$z' \sim \mathcal{N}(z, s^2 I_d)$", ha="center", va="center", fontsize=8.0, color=TERRA,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor=TERRA, alpha=0.9, lw=0.7), zorder=7)

# Space titles & bottom note
ax.text(1.9, 2.08, r"Gaussian reference $p_0$ ($t = 0$)", ha="center", va="center", fontsize=10, fontweight="bold", color=NAVY)
ax.text(7.95, 2.08, r"Target distribution $\pi_\beta$ ($t = 1$)", ha="center", va="center", fontsize=10, fontweight="bold", color=TEAL)
ax.text(5.0, -2.02, r"Both ODE solves accumulate $\log|\det DT|$ for the Metropolis--Hastings accept/reject step (Eq. 3).",
        ha="center", va="center", fontsize=8.3, color="#333333", style="italic")

fig.savefig(out_dir / "mfm_proposal.pdf", bbox_inches="tight")
plt.close(fig)

# =========================================================================
# Figure 2: IID vs OT pairing of identical 12-point batches
# =========================================================================
rng2 = np.random.default_rng(42)
n_pts = 12
z_batch = rng2.normal(0.0, 0.95, size=(n_pts, 2))
y_batch = np.vstack([
    rng2.normal([-1.85, 0.85], 0.42, size=(n_pts // 2, 2)),
    rng2.normal([1.85, -0.85], 0.42, size=(n_pts // 2, 2)),
])
# Shuffle y_batch for an illustrative independent pairing
perm_iid = rng2.permutation(n_pts)
y_iid = y_batch[perm_iid]
cost_mat = cdist(z_batch, y_iid, metric="sqeuclidean")
_, cols_ot = linear_sum_assignment(cost_mat)

cost_iid = float(np.sum((z_batch - y_iid) ** 2))
cost_ot  = float(np.sum((z_batch - y_iid[cols_ot]) ** 2))

fig, axs = plt.subplots(1, 2, figsize=(8.6, 3.15), sharex=True, sharey=True, layout="constrained")
xg = np.linspace(-3.3, 3.3, 140)
yg = np.linspace(-2.3, 2.3, 140)
XG, YG = np.meshgrid(xg, yg)
Z_ref = gauss2d(XG, YG, [0.0, 0.0], np.eye(2))
Z_tgt = 0.5 * gauss2d(XG, YG, [-1.85, 0.85], np.diag([0.28, 0.28])) + 0.5 * gauss2d(XG, YG, [1.85, -0.85], np.diag([0.28, 0.28]))

configs = [
    (axs[0], np.arange(n_pts), f"IID pairing\nSquared-distance cost $C_{{\\mathrm{{id}}}} = {cost_iid:.1f}$", NAVY),
    (axs[1], cols_ot,          f"OT pairing\nSquared-distance cost $C_{{\\tau^\\star}} = {cost_ot:.1f}$", TEAL),
]

for ax, perm, title, line_col in configs:
    ax.contour(XG, YG, Z_ref, levels=4, colors=[SLATE], linewidths=0.6, alpha=0.45, zorder=1)
    ax.contourf(XG, YG, Z_tgt, levels=np.linspace(0.03, Z_tgt.max(), 5), colors=["#edf6f4", "#d3eae4", "#b2dcd2", "#8bcbb9"], alpha=0.7, zorder=1)
    ax.contour(XG, YG, Z_tgt, levels=4, colors=[TEAL], linewidths=0.6, alpha=0.55, zorder=2)
    for i in range(n_pts):
        zi = z_batch[i]
        yi = y_iid[perm[i]]
        ax.plot([zi[0], yi[0]], [zi[1], yi[1]], color=line_col, lw=1.25, alpha=0.78, zorder=3)
    ax.scatter(z_batch[:, 0], z_batch[:, 1], s=34, facecolors="white", edgecolors="#222222", linewidths=1.1, zorder=5, label=r"Reference draws $z_i \sim p_0$")
    ax.scatter(y_iid[:, 0], y_iid[:, 1], s=36, marker="D", color=TERRA, edgecolors="white", linewidths=0.7, zorder=6, label=r"Target-side particles $y_j$")
    ax.set_title(title, fontsize=9.5, fontweight="bold", color=line_col, pad=6)
    ax.set_xlim(-3.2, 3.2)
    ax.set_ylim(-2.25, 2.25)
    ax.set_xticks([-3, 0, 3])
    ax.set_yticks([-2, 0, 2])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#666666")
    ax.spines["bottom"].set_color("#666666")
    ax.grid(alpha=0.18, linestyle=":")

handles, labels = axs[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.07), fontsize=8.8)
fig.savefig(out_dir / "ot_pairing.pdf", bbox_inches="tight")
plt.close(fig)
print(f"Generated mfm_proposal.pdf and ot_pairing.pdf (C_iid={cost_iid:.1f}, C_ot={cost_ot:.1f}).")
