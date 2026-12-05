"""Draw the final report's results figure (report Figure 2); reads no player data and runs no models.

Panel (a): 2025 test score S and games-played MAE for the five frozen models.
Panel (b): the three declared paired contrasts with athlete- and destination-school-cluster
95% intervals. Every value is copied from docs/regular_season_rate_stage6_evaluation.md.
Requires matplotlib for figure authoring only (see docs/final_report_figures.md).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory as blend

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output-dir", type=Path, default=Path("outputs/final_report/figures"))
args = parser.parse_args()

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "font.size": 7.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "xtick.labelsize": 7,
    "pdf.fonttype": 42,
})

INK, MUTED, GRID = "#1F2937", "#6B7280", "#E5E7EB"
GRU, TREE, PERS = "#1F4E79", "#C2410C", "#9CA3AF"

# ---- (a) 2025 test score S --------------------------------------------------------
# (label, mean S over three seeds for GRUs, colour, filled?, games-played MAE)
models = [
    ("GRU (primary)", 0.7000, GRU, True, 2.62),
    ("GRU + destination", 0.6968, GRU, False, 2.67),
    ("Tree (secondary)", 0.7104, TREE, True, 3.03),
    ("Tree + destination", 0.7057, TREE, False, 3.03),
    ("Persistence", 0.8470, PERS, True, 3.24),
]
XA = (0.665, 0.865)          # full range so persistence sits on the same scale

# ---- (b) paired differences, athlete- and destination-school-cluster 95% CIs ------
contrasts = [
    ("GRU $-$ tree", -0.0104, (-0.0355, 0.0099), (-0.0334, 0.0123)),
    ("Dest. $-$ player, GRU", -0.0032, (-0.0184, 0.0116), (-0.0159, 0.0100)),
    ("Dest. $-$ player, tree", -0.0046, (-0.0221, 0.0128), (-0.0220, 0.0144)),
]

fig = plt.figure(figsize=(5.5, 1.5))
BOT, H = 0.25, 0.62
axa = fig.add_axes([0.162, BOT, 0.282, H])
axb = fig.add_axes([0.765, BOT, 0.200, H])
TOP = BOT + H + 0.075            # baseline of the header row
COL_S, COL_GP = 0.474, 0.537     # right-hand number columns of panel (a), figure coords

# panel (a)
n = len(models)
ya = lambda i: n - 1 - i
for i, (label, s, col, filled, gp) in enumerate(models):
    y = ya(i)
    axa.axhline(y, color=GRID, lw=0.6, zorder=0)
    axa.scatter([s], [y], s=26, zorder=3, lw=1.1, edgecolor=col,
                facecolor=col if filled else "white")
    tr = blend(fig.transFigure, axa.transData)
    fig.text(0.153, y, label, ha="right", va="center", color=INK, transform=tr)
    fig.text(COL_S, y, f"{s:.3f}", ha="center", va="center", color=INK, fontsize=7, transform=tr)
    fig.text(COL_GP, y, f"{gp:.2f}", ha="center", va="center", color=INK, fontsize=7, transform=tr)
fig.text(COL_S, TOP, "$S$", ha="center", va="center", color=MUTED, fontsize=7)
fig.text(COL_GP, TOP, "GP MAE", ha="center", va="center", color=MUTED, fontsize=6.5)
axa.set_xlim(*XA)
axa.set_ylim(-0.5, n - 0.5)
axa.set_yticks([])
axa.set_xticks([0.68, 0.72, 0.76, 0.80, 0.84])
axa.set_xticklabels(["0.68", "0.72", "0.76", "0.80", "0.84"])
axa.set_xlabel("2025 test score $S$ (lower is better)", labelpad=2, color=INK)
fig.text(0.005, TOP, "(a)", ha="left", va="center", fontsize=8, fontweight="bold")

# panel (b)
m = len(contrasts)
for i, (label, d, ath, dst) in enumerate(contrasts):
    y = m - 1 - i
    axb.axhline(y, color=GRID, lw=0.6, zorder=0)
    for dy, (lo, hi), marker in ((0.14, ath, "o"), (-0.14, dst, "s")):
        axb.plot([lo, hi], [y + dy] * 2, color=INK, lw=0.9, solid_capstyle="butt", zorder=2)
        axb.scatter([d], [y + dy], s=15 if marker == "o" else 13, marker=marker, zorder=3,
                    lw=0.9, edgecolor=INK, facecolor=INK if marker == "o" else "white")
    tr = blend(fig.transFigure, axb.transData)
    fig.text(0.755, y + 0.2, label, ha="right", va="center", color=INK, transform=tr)
    fig.text(0.755, y - 0.22, (r"$\Delta S$ = " + f"{d:.4f}").replace("-", "$-$"),
             ha="right", va="center", color=MUTED, fontsize=6.5, transform=tr)
axb.axvline(0, color=MUTED, lw=0.7, ls=(0, (3, 2)), zorder=1)
axb.set_xlim(-0.04, 0.02)
axb.set_ylim(-0.5, m - 0.5)
axb.set_yticks([])
axb.set_xticks([-0.04, -0.02, 0, 0.02])
axb.set_xticklabels(["$-$0.04", "$-$0.02", "0", "+0.02"])
axb.set_xlabel(r"$\Delta S$ (negative favors first model)", labelpad=2, color=INK)
fig.text(0.585, TOP, "(b)", ha="left", va="center", fontsize=8, fontweight="bold")

for ax in (axa, axb):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.tick_params(axis="x", colors=INK, pad=1.5)

# legend for (b), in the header row
lx = 0.618
fig.text(lx, TOP, "95% intervals:", ha="left", va="center", color=MUTED, fontsize=6.5)
fig.lines.append(plt.Line2D([lx + 0.108], [TOP], marker="o", ms=3.4, color=INK,
                            transform=fig.transFigure, figure=fig))
fig.text(lx + 0.118, TOP, "athlete clusters", ha="left", va="center", color=INK, fontsize=6.5)
fig.lines.append(plt.Line2D([lx + 0.240], [TOP], marker="s", ms=3.2, mfc="white", mec=INK,
                            mew=0.9, transform=fig.transFigure, figure=fig))
fig.text(lx + 0.250, TOP, "school clusters", ha="left", va="center", color=INK, fontsize=6.5)

args.output_dir.mkdir(parents=True, exist_ok=True)
for extension in ("pdf", "png"):
    path = args.output_dir / f"report_results_figure.{extension}"
    fig.savefig(path, dpi=300)
    print(path)
