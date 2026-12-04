"""Draw report Figures 1 and 2; reads no player data and runs no models.

Requires matplotlib for figure authoring only (not a training dependency).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


INK = "#182B40"
MUTED = "#526477"
BLUE = "#245DA8"
TEAL = "#14786F"
GOLD = "#966017"
LINE = "#D7DFE7"
PALE_BLUE = "#EDF3FC"
PALE_TEAL = "#EAF5F2"
PALE_GOLD = "#FCF4E6"


def canvas(height):
    fig, ax = plt.subplots(figsize=(12, height))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set(xlim=(0, 12), ylim=(0, height))
    ax.axis("off")
    return fig, ax


def text(ax, x, y, value, size=11, color=INK, weight="normal", ha="left", va="center"):
    return ax.text(x, y, value, fontsize=size, color=color, weight=weight,
                   ha=ha, va=va, linespacing=1.45)


def panel(ax, y, letter, title):
    text(ax, 0.4, y, letter, size=12, color=BLUE, weight="bold")
    text(ax, 0.73, y, title, size=13, weight="bold")


def box(ax, x, y, width, height, title, body="", fill=PALE_BLUE, edge=LINE,
        title_size=11, body_size=10, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), width, height,
                               boxstyle="round,pad=0.015,rounding_size=0.08",
                               facecolor=fill, edgecolor=edge, linewidth=1,
                               linestyle="--" if dashed else "-"))
    if body:
        text(ax, x + width / 2, y + height - 0.27, title,
             size=title_size, weight="bold", ha="center")
        text(ax, x + width / 2, y + (height - 0.4) / 2, body,
             size=body_size, ha="center")
    else:
        text(ax, x + width / 2, y + height / 2, title,
             size=title_size, weight="bold", ha="center")


def arrow(ax, start, end, color=MUTED, dashed=False, style="arc3"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=12,
                                linewidth=1.25, color=color, connectionstyle=style,
                                linestyle="--" if dashed else "-"))


def figure_one():
    fig, ax = canvas(8.2)
    panel(ax, 7.83, "A", "Forecast the first season after transfer")
    for x, label in [(0.45, "Season t - 3"), (1.9, "Season t - 2"), (3.35, "Season t - 1")]:
        box(ax, x, 6.6, 1.3, 0.8, label, "Player history", body_size=9)
    text(ax, 2.55, 6.27, "Count, yards, games played, per-game rates + observation masks",
         size=9, ha="center", color=MUTED)
    arrow(ax, (4.72, 7), (5.5, 7))
    box(ax, 5.55, 6.6, 1.65, 0.8, "Forecast", "QB / RB / WR / TE")
    arrow(ax, (7.22, 7), (7.8, 7))
    box(ax, 7.85, 6.43, 3.7, 1.14, "First-season regular-season rates",
        "Count / game  +  yards / game\nGames played: auxiliary output", fill=PALE_TEAL)
    text(ax, 0.45, 5.99, "Sources: CFBD player/team statistics + audited official participation.",
         size=10, color=MUTED)
    text(ax, 0.45, 5.71, "Cutoff: August 1, 00:00 UTC of season t. Destination inputs use season t - 1.",
         size=10, color=MUTED)
    ax.plot([0.45, 11.55], [5.46, 5.46], color=LINE, lw=1)

    panel(ax, 5.15, "B", "Select chronologically; evaluate the frozen models once")
    columns = [(3.25, "2021"), (4.95, "2022"), (6.65, "2023"),
               (8.35, "2024"), (10.05, "2025")]
    for x, year in columns:
        text(ax, x + 0.75, 4.8, year, size=11, weight="bold", ha="center")
    rows = [(4.05, "Development fold 1", 2, 2),
            (3.25, "Development fold 2", 3, 3),
            (2.45, "Final refit + test", 4, 4)]
    for y, label, training_cells, heldout in rows:
        text(ax, 0.45, y + 0.26, label, size=10, weight="bold")
        for index, (x, _) in enumerate(columns):
            if index < training_cells:
                box(ax, x, y, 1.5, 0.52, "Train", fill=PALE_BLUE, title_size=10)
            elif index == heldout:
                is_test = label.startswith("Final")
                box(ax, x, y, 1.5, 0.52, "Test" if is_test else "Validate",
                    fill=PALE_GOLD if is_test else PALE_TEAL,
                    edge=GOLD if is_test else TEAL, title_size=10)
    text(ax, 0.45, 2.08, "Each fold fits preprocessing, pretraining and duration selection within its training boundary.",
         size=10, color=MUTED)
    ax.plot([0.45, 11.55], [1.81, 1.81], color=LINE, lw=1)

    panel(ax, 1.48, "C", "2025 predictions and audited scoring coverage")
    box(ax, 0.45, 0.38, 2.35, 0.8, "592 candidates", "All receive predictions", title_size=14)
    arrow(ax, (2.82, 0.78), (3.28, 0.78))
    box(ax, 3.35, 0.38, 2.8, 0.8, "432 scored (73.0%)", "Complete rates; verified GP > 0",
        fill=PALE_TEAL, title_size=14)
    text(ax, 6.55, 0.94, "159 unknown GP  +  1 verified GP = 0", size=11, weight="bold")
    text(ax, 6.55, 0.57, "Undefined rates excluded; unknown participation stays unknown.",
         size=9, color=MUTED)
    return fig


def figure_two():
    fig, ax = canvas(8.5)
    panel(ax, 8.12, "A", "Learn player representations, then adapt to transfers")
    box(ax, 0.45, 6.45, 3.15, 1.2, "1  Same-school pretraining",
        "2014-2024 next-season outcomes\n12,774 complete rate pairs", fill=PALE_BLUE)
    arrow(ax, (3.65, 7.05), (4.2, 7.05), color=BLUE)
    box(ax, 4.25, 6.45, 3.3, 1.2, "Transfer player weights only",
        "GRU + position encoding\n+ missing-history representation", fill=PALE_BLUE)
    arrow(ax, (7.6, 7.05), (8.15, 7.05), color=BLUE)
    box(ax, 8.2, 6.45, 3.35, 1.2, "2  Transfer fine-tuning",
        "2021-2024 transfer outcomes\n894 rate pairs; 897 GP labels", fill=PALE_TEAL)
    text(ax, 0.45, 6.12, "Counts show the final refit corpus. Development folds use only their permitted earlier outcomes.",
         size=10, color=MUTED)
    text(ax, 0.45, 5.8, "Initialize fusion, output heads and any destination encoder afresh; fine-tune the full network.",
         size=10, color=MUTED)
    ax.plot([0.45, 11.55], [5.5, 5.5], color=LINE, lw=1)

    panel(ax, 5.15, "B", "Transfer forecasting network")
    box(ax, 0.45, 3.61, 2.45, 1.02, "Three calendar seasons",
        "5 values / season + masks\nRoster flags + season offset", body_size=9.5)
    arrow(ax, (2.93, 4.12), (3.4, 4.12))
    box(ax, 3.45, 3.61, 2.15, 1.02, "Player representation",
        "GRU (48 hidden units)\n+ learned position encoding", body_size=9.2)
    text(ax, 3.45, 3.27, "No observed history: learned vector", size=8.5, color=MUTED)
    arrow(ax, (5.63, 4.12), (6.2, 4.12))
    box(ax, 6.25, 3.61, 1.85, 1.02, "Fusion MLP",
        "48 units + ReLU", fill=PALE_TEAL)
    arrow(ax, (8.13, 4.12), (8.6, 4.12))
    box(ax, 8.65, 3.61, 2.9, 1.02, "Position-specific head",
        "Select QB / RB / WR / TE", fill=PALE_TEAL)

    box(ax, 0.45, 1.82, 3.2, 1.02, "Optional destination branch",
        "Prior-season team production\n6 values + observation masks", fill=PALE_GOLD,
        edge=GOLD, dashed=True)
    arrow(ax, (3.68, 2.33), (4.1, 2.33), color=GOLD, dashed=True)
    box(ax, 4.15, 1.82, 1.8, 1.02, "Destination MLP",
        "48 units + ReLU", fill=PALE_GOLD, edge=GOLD,
        dashed=True, title_size=10, body_size=9)
    arrow(ax, (5.98, 2.33), (7.175, 3.58), color=GOLD, dashed=True,
          style="angle,angleA=0,angleB=90,rad=10")
    text(ax, 6.25, 2.01, "Concatenate when enabled", size=9, color=GOLD)
    arrow(ax, (10.1, 3.58), (10.1, 2.98), color=TEAL)
    box(ax, 8.65, 1.82, 2.9, 1.12, "Three predictions",
        "Count / game     Yards / game\nGames played (auxiliary)", fill=PALE_TEAL, body_size=9.5)
    text(ax, 0.45, 1.43, "Primary model: player-only. Destination comparison adds the dashed branch during transfer fine-tuning.",
         size=10, color=MUTED)
    ax.plot([0.45, 11.55], [1.16, 1.16], color=LINE, lw=1)
    text(ax, 0.45, 0.83, "Training", size=10, weight="bold")
    text(ax, 1.55, 0.83, "Masked Huber on standardized count/game, yards/game and log(1 + GP); weights 0.5 / 0.5 / 0.1.",
         size=9.3)
    text(ax, 0.45, 0.43, "Evaluation", size=10, weight="bold")
    text(ax, 1.55, 0.43, "Position- and target-balanced normalized rate MAE; GP is a secondary diagnostic.", size=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/final_report/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42,
                         "svg.fonttype": "none", "font.size": 10})
    for name, draw in [("figure_1_task_and_evaluation", figure_one),
                       ("figure_2_model_and_pretraining", figure_two)]:
        fig = draw()
        fig.canvas.draw()
        bounds = fig.bbox
        for ax in fig.axes:
            for label in ax.texts:
                extent = label.get_window_extent(fig.canvas.get_renderer())
                if not bounds.contains(extent.x0, extent.y0) or not bounds.contains(extent.x1, extent.y1):
                    raise ValueError(f"Text extends beyond canvas: {label.get_text()}")
        for extension in ("svg", "pdf", "png"):
            path = args.output_dir / f"{name}.{extension}"
            fig.savefig(path, dpi=220, facecolor="white")
            print(path)
        plt.close(fig)


if __name__ == "__main__":
    main()
