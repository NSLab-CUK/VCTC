"""Draw the exact 4-by-4 conditional-reference example used in the paper.

Run from the project root: python simulation/plot_mechanism.py
The 36 configurations are enumerated, never simulated or hand-entered.
"""
from __future__ import annotations

import sys
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(HERE / ".matplotlib_cache"))
DEPS = HERE / "_deps"
if DEPS.exists():
    sys.path.insert(0, str(DEPS))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle

from vctc import enumerated_moments, moments_from_matrix


def plot_example(output_dir: Path) -> None:
    s = np.arange(1, 5, dtype=float)
    t = s + 0.5
    K = (s[:, None] < t[None, :]).astype(float)
    mean, variance = moments_from_matrix(K, 2, 2)
    enum_mean, enum_var, values = enumerated_moments(K, 2, 2)
    np.testing.assert_allclose((mean, variance), (enum_mean, enum_var), atol=1e-13)
    counts = np.bincount(values.astype(int), minlength=5)
    assert counts.sum() == 36

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    navy, orange, pale_gray = "#24618A", "#C57936", "#E5E9ED"
    fig = plt.figure(figsize=(16 / 2.54, 13.2 / 2.54), layout=None)
    grid = fig.add_gridspec(2, 2, height_ratios=[1.08, 0.88],
                           left=0.10, right=0.98, bottom=0.11, top=0.93,
                           hspace=0.65, wspace=0.30)
    setups = [([0, 1], [2, 3], navy, "A  Early u, late v"),
              ([2, 3], [0, 1], orange, "B  Late u, early v")]
    for col, (selected_rows, selected_cols, color, title) in enumerate(setups):
        ax = fig.add_subplot(grid[0, col])
        ax.imshow(K, cmap=ListedColormap(["white", pale_gray]),
                  vmin=0, vmax=1, interpolation="nearest")
        closure = int(K[np.ix_(selected_rows, selected_cols)].sum())
        for row in range(4):
            for column in range(4):
                selected = row in selected_rows and column in selected_cols
                if selected:
                    ax.add_patch(Rectangle((column - 0.5, row - 0.5), 1, 1,
                                           facecolor=color, edgecolor="white", linewidth=0.6))
                ax.text(column, row, str(int(K[row, column])), ha="center", va="center",
                        color="white" if selected else "#414A54", fontsize=8.5)
        ax.set_xticks(np.arange(4), [f"{v:g}" + ("*" if i in selected_cols else "")
                                   for i, v in enumerate(t)])
        ax.set_yticks(np.arange(4), [f"{v:g}" + ("*" if i in selected_rows else "")
                                   for i, v in enumerate(s)])
        ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax.grid(which="minor", color="#B8C1CA", linewidth=0.55)
        ax.tick_params(which="both", length=0)
        ax.set_xlabel(r"Outgoing time $t_j$", labelpad=3)
        ax.set_ylabel(r"Incoming time $s_i$", labelpad=3)
        ax.set_title(f"{title}:  C = {closure}", pad=8, loc="left", weight="bold")
        for spine in ax.spines.values():
            spine.set_color("#B8C1CA")
            spine.set_linewidth(0.55)
    fig.text(0.54, 0.474, "* Selected u or v position; colored cells are the selected event pairs.",
             ha="center", va="center", fontsize=7, color="#414A54")

    ax = fig.add_subplot(grid[1, :])
    x = np.arange(5)
    bars = ax.bar(x, counts / 36, width=0.62, color="#7B9CB5",
                  edgecolor="white", linewidth=0.7)
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.012,
                f"{count}/36", ha="center", va="bottom", fontsize=7.5)
    ax.axvline(mean, color="#273746", linestyle=(0, (4, 3)), linewidth=1.2)
    ax.text(mean - 0.08, 0.435, r"$\mu=5/2$", ha="right", va="center", fontsize=8,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.2})
    ax.set_title("C  Exact conditional distribution over 36 configurations", loc="left",
                 pad=8, weight="bold")
    ax.text(0.98, 0.95, r"$a=b=2$" + "\n" + r"$\mathrm{Var}_0(C)=35/36$",
             transform=ax.transAxes, ha="right", va="top", fontsize=8)
    ax.set_xlabel(r"Closure count $C=x^{\mathsf{T}}Ky$", labelpad=3)
    ax.set_ylabel("Reference probability", labelpad=5)
    ax.set_xticks(x)
    ax.set_ylim(0, 0.49)
    ax.set_xlim(-0.55, 4.55)
    ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4])
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#A7B2BB")
    ax.tick_params(axis="both", color="#A7B2BB", length=3)
    ax.yaxis.grid(True, color="#E5E9ED", linewidth=0.6)
    ax.set_axisbelow(True)

    output_dir.mkdir(parents=True, exist_ok=True)
    # Preserve the specified 16 cm width rather than shrinking via tight_bbox.
    fig.savefig(output_dir / "conditional_example.pdf")
    fig.savefig(output_dir / "conditional_example.png", dpi=600)
    plt.close(fig)
    print(f"Configurations={len(values)}, counts={counts.tolist()}")
    print(f"Mean={mean:.15g}, variance={variance:.15g}")
    print(f"Wrote {output_dir / 'conditional_example.pdf'}")


if __name__ == "__main__":
    plot_example(HERE.parent / "paper" / "figures")
