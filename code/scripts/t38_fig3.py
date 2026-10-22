"""T38: Fig. 3, the leak benefit against shortcut strength.

From the project root, after code/scripts/exhibits.py:
    python code/scripts/t38_fig3.py [--cells results/tables/exhibits_cells.csv]

(a) CIFAR-10, random 10% leaks (E1 random = no tint, then E2a): leak benefit LB against the border-only
probe's balanced accuracy on the test images (the shortcut's strength), one line per learner, and each
learner's ceiling 1 - Acc(L, f-) dashed in the same colour (LB cannot exceed it). FT-std has three
levels (no tint, 0.8, 0.95), the cheap learners four. (b) PlantVillage: LB on colour photos and on
segmented leaves, paired dots per learner. 95% intervals on every point, in points of accuracy, the
same y-scale in both panels. Partial fine-tuned cells are drawn hollow and the figure is marked as a
preview. Writes figures/final/fig3.pdf and figures/drafts/fig3.png.
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/scripts"))
import figstyle as fs  # noqa: E402
from figstyle import plt  # noqa: E402

LEARNERS = ["1nn", "linear", "ft_std"]
# no tint is E1 random for the fine-tuned learner (registered as P5's no-tint cell); for the cheap
# learners e2a_cifar10_tintnone is the same design and gives the same numbers
TINT = {"1nn": ["e2a_cifar10_tintnone", "e2a_cifar10_tint0.6", "e2a_cifar10_tint0.8", "e2a_cifar10_tint0.95"],
        "linear": ["e2a_cifar10_tintnone", "e2a_cifar10_tint0.6", "e2a_cifar10_tint0.8", "e2a_cifar10_tint0.95"],
        "ft_std": ["e1_cifar10_random", "e2a_cifar10_tint0.8", "e2a_cifar10_tint0.95"]}
BORDER_CHANCE = 0.1
UNTINTED_PROBE = "e2a_cifar10_tintnone"  # E1 random's records carry no probe accuracy; the design is the same


def make(cells):
    fs.setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(fs.COLUMN_WIDTH, 1.85), sharey=True,
                               gridspec_kw={"width_ratios": [1.7, 1]})
    probe = cells.set_index("config").tint_probe_accuracy.dropna().groupby(level=0).first()
    preview = False
    for learner in LEARNERS:
        rows = []
        for name in TINT[learner]:
            r = cells[(cells.config == name) & (cells.learner == learner)]
            if len(r):
                r = r.iloc[0]
                x = probe.get(UNTINTED_PROBE if name == "e1_cifar10_random" else name)
                rows.append((x, r))
                preview |= r.status == "partial"
        if not rows:
            preview = True
            continue
        c, m = fs.LEARNER_COLOUR[learner], fs.LEARNER_MARKER[learner]
        xs = [x for x, _ in rows]
        lb = [100 * r.LB for _, r in rows]
        a.plot(xs, lb, color=c, lw=0.9, zorder=2)
        a.plot(xs, [100 * (1 - r.acc_L_minus) for _, r in rows], color=c, ls="--", lw=0.7, zorder=1)
        for x, r in rows:
            a.errorbar(x, 100 * r.LB, yerr=[[100 * (r.LB - r.LB_lo)], [100 * (r.LB_hi - r.LB)]], fmt="none",
                       ecolor=c, elinewidth=0.6, zorder=2)
            a.scatter(x, 100 * r.LB, marker=m, s=12, color=c if r.status != "partial" else "white",
                      edgecolor=c, linewidth=0.7, zorder=3)
    a.axvline(BORDER_CHANCE, color="0.8", lw=0.5, ls=":")
    a.text(BORDER_CHANCE + 0.01, 0.02, "chance", transform=a.get_xaxis_transform(), fontsize=6, color="0.5")
    a.set_xlim(0, 1)
    a.set_xlabel("Shortcut strength (border-only accuracy)")
    a.set_ylabel("Leak benefit $LB$ (points)")
    a.set_title("(a) CIFAR-10, border tint")
    a.axhline(0, color="0.85", lw=0.5, zorder=0)

    variants = [("e2b_plantvillage_color", "colour"), ("e2b_plantvillage_segmented", "segmented")]
    offset = {"1nn": -0.12, "linear": 0.0, "ft_std": 0.12}
    for learner in LEARNERS:
        pts = []
        for i, (name, _) in enumerate(variants):
            r = cells[(cells.config == name) & (cells.learner == learner)]
            if len(r):
                pts.append((i + offset[learner], r.iloc[0]))
        if len(pts) < 2:
            preview = True
            continue
        c, m = fs.LEARNER_COLOUR[learner], fs.LEARNER_MARKER[learner]
        b.plot([x for x, _ in pts], [100 * r.LB for _, r in pts], color=c, lw=0.7, zorder=2)
        for x, r in pts:
            b.errorbar(x, 100 * r.LB, yerr=[[100 * (r.LB - r.LB_lo)], [100 * (r.LB_hi - r.LB)]], fmt="none",
                       ecolor=c, elinewidth=0.6, zorder=2)
            b.scatter(x, 100 * r.LB, marker=m, s=12, color=c if r.status != "partial" else "white",
                      edgecolor=c, linewidth=0.7, zorder=3)
            preview |= r.status == "partial"
    b.set_xticks([0, 1], [v for _, v in variants])
    b.set_xlim(-0.5, 1.5)
    b.set_title("(b) PlantVillage")
    b.axhline(0, color="0.85", lw=0.5, zorder=0)

    handles = [plt.Line2D([], [], color=fs.LEARNER_COLOUR[l], marker=fs.LEARNER_MARKER[l], ms=3,
                          label=fs.LEARNER_NAME[l]) for l in LEARNERS]
    handles.append(plt.Line2D([], [], color="0.3", ls="--", lw=0.7, label=r"ceiling $1-\mathrm{Acc}(L, f^-)$"))
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.2), frameon=False,
               handletextpad=0.3, columnspacing=0.8)
    if preview:
        fig.text(0.99, 1.04, "PREVIEW: fine-tuned cells missing or partial", ha="right", va="top",
                 fontsize=5, color="#D55E00")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=str(ROOT / "results/tables/exhibits_cells.csv"))
    ap.add_argument("--root", default=str(ROOT), help="where figures/ is written")
    args = ap.parse_args()
    fs.save(make(pd.read_csv(args.cells)), "fig3", Path(args.root))
    print("wrote figures/final/fig3.pdf and figures/drafts/fig3.png")


if __name__ == "__main__":
    main()
