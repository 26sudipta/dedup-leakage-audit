"""T37: Fig. 2, the check against true inflation.

From the project root, after code/scripts/exhibits.py:
    python code/scripts/t37_fig2.py [--cells results/tables/exhibits_cells.csv]

x: true inflation I; y: the check, Δtest; dashed line y = x; colour: easy, random or hard planted leaks;
star: natural duplicates (CIFAR-10's ciFAIR-merged twins, brain-MRI twins in E3); marker shape: learner;
panels: CIFAR-10 and brain MRI on the same scales, symmetric-log (linear within +-1 point) so the
CIFAR-10 points stay readable beside brain MRI's 13-point check; 95% intervals on every point, in points of accuracy.
A point above the line means the check overstates inflation, below it understates.
Fine-tuned points appear once exhibits.py has them; a partial cell is drawn hollow and the figure is
marked as a preview. Writes figures/final/fig2.pdf and figures/drafts/fig2.png.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/scripts"))
import figstyle as fs  # noqa: E402
from figstyle import plt  # noqa: E402

PANELS = [("CIFAR-10", "e1_cifar10", "e1_cifar10_natural"), ("Brain MRI", "e1_brain_mri", "e3_brain_mri")]
LEARNERS = ["1nn", "linear", "ft_std"]
LABEL_OFFSET = {"1nn": (3, 2), "linear": (-12, 3), "ft_std": (3, -7)}
PANEL_OFFSET = {("Brain MRI", "ft_std"): (-24, -2), ("Brain MRI", "linear"): (-25, 0)}  # inside the frame, clear of other points
LABEL_AT = {("CIFAR-10", "linear"): (-1.1, 0.9), ("CIFAR-10", "ft_std"): (-1.1, 2.6), ("CIFAR-10", "1nn"): (-1.0, -0.3),
            ("Brain MRI", "1nn"): (9.5, 2.6)}  # brain MRI's 1-NN star sits at the right edge
# CIFAR-10's three stars sit within 0.2 points of each other: labels go to empty space, with leader lines
LINTHRESH = 1.0  # symlog: linear within +-1 point, logarithmic beyond, the same on both axes and panels


def point(ax, r, colour, marker, size):
    x, y = 100 * r.I, 100 * r.delta_test
    xerr = [[x - 100 * r.I_lo], [100 * r.I_hi - x]]
    yerr = [[y - 100 * r.delta_test_lo], [100 * r.delta_test_hi - y]]
    hollow = r.status == "partial"
    ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=colour, elinewidth=0.6, alpha=0.8, zorder=2)
    ax.scatter(x, y, s=size, marker=marker, facecolor="white" if hollow else colour, edgecolor=colour,
               linewidth=0.7, zorder=3)


def make(cells):
    fs.setup()
    fig, axes = plt.subplots(1, 2, figsize=(fs.COLUMN_WIDTH, 1.9), sharex=True, sharey=True)
    for ax, (title, prefix, natural) in zip(axes, PANELS):
        for learner in LEARNERS:
            for diff in ["easy", "random", "hard"]:
                r = cells[(cells.config == f"{prefix}_{diff}") & (cells.learner == learner)]
                if len(r):
                    point(ax, r.iloc[0], fs.DIFFICULTY_COLOUR[diff], fs.LEARNER_MARKER[learner], 14)
            r = cells[(cells.config == natural) & (cells.learner == learner)]
            if len(r):
                point(ax, r.iloc[0], fs.NATURAL_COLOUR, "*", 40)
                xy = (100 * r.iloc[0].I, 100 * r.iloc[0].delta_test)
                label = fs.LEARNER_NAME[learner].replace("Linear probe", "Linear")
                if (title, learner) in LABEL_AT:
                    ax.annotate(label, xy, xytext=LABEL_AT[(title, learner)], textcoords="data", fontsize=6,
                                ha="center", va="center",
                                arrowprops=dict(arrowstyle="-", color="0.5", lw=0.4, shrinkA=1, shrinkB=3))
                else:
                    ax.annotate(label, xy, xytext=PANEL_OFFSET.get((title, learner), LABEL_OFFSET[learner]),
                                textcoords="offset points", fontsize=6)
        ax.set_title(title)
        ax.axhline(0, color="0.85", lw=0.5, zorder=0)
        ax.axvline(0, color="0.85", lw=0.5, zorder=0)
        ax.set_xlabel("True inflation $I$ (points)")
    shown = cells[cells.config.str.startswith(("e1_", "e3_brain_mri")) & cells.learner.isin(LEARNERS)]
    xs = 100 * shown[["I_lo", "I_hi", "delta_test_lo", "delta_test_hi"]].to_numpy().ravel()
    lim = (min(-1.5, xs.min() * 1.3), xs.max() * 1.3)
    for ax in axes:
        ax.plot(lim, lim, ls="--", color="0.4", lw=0.7, zorder=1)
        ax.set_xscale("symlog", linthresh=LINTHRESH, linscale=0.8)
        ax.set_yscale("symlog", linthresh=LINTHRESH, linscale=0.8)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ticks = [t for t in (-1, 0, 1, 2, 5, 10, 30) if lim[0] <= t <= lim[1]]
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_yticks(ticks, [f"{t:g}" for t in ticks])
        ax.minorticks_off()
        ax.set_aspect("equal")
    axes[0].set_ylabel("The check $\\Delta_{\\mathrm{test}}$ (points)")
    handles = [plt.Line2D([], [], ls="", marker="s", color=fs.DIFFICULTY_COLOUR[d], ms=3.5, label=f"{d} leaks")
               for d in ["easy", "random", "hard"]]
    handles += [plt.Line2D([], [], ls="", marker="*", color=fs.NATURAL_COLOUR, ms=5, label="natural twins")]
    handles += [plt.Line2D([], [], ls="", marker=fs.LEARNER_MARKER[l], mfc="none", mec="0.2", ms=3.5,
                           label=fs.LEARNER_NAME[l]) for l in LEARNERS]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.17), frameon=False,
               handletextpad=0.2, columnspacing=0.8)
    if "ft_std" not in set(shown.learner) or (shown.status == "partial").any():
        fig.text(0.99, 1.04, "PREVIEW: fine-tuned cells missing or partial", ha="right", va="top",
                 fontsize=5, color="#D55E00")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=str(ROOT / "results/tables/exhibits_cells.csv"))
    ap.add_argument("--root", default=str(ROOT), help="where figures/ is written")
    args = ap.parse_args()
    cells = pd.read_csv(args.cells)
    cells = cells[~cells.config.str.endswith("patient")]
    fs.save(make(cells), "fig2", Path(args.root))
    print("wrote figures/final/fig2.pdf and figures/drafts/fig2.png")


if __name__ == "__main__":
    main()
