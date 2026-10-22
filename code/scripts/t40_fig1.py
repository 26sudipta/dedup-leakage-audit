"""T40: Fig. 1, the measurement grid, redrawn from section 3 of the 6-page plan as a vector figure.

From the project root:
    python code/scripts/t40_fig1.py

Rows are models (f+ keeps the leak, f- has it removed; both train on the same amount of data), columns
are test images (leaked L, share w; clean C). The usual check compares the two columns within the top
row; true inflation compares the two rows. Layout and words follow the plan's draft.
Writes figures/final/fig1.pdf and figures/drafts/fig1.png.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/scripts"))
import figstyle as fs  # noqa: E402
from figstyle import plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

CHECK = "#0072B2"
GREY = "0.45"


def box(ax, x, y, w, h, text, face="white", edge="0.55", size=6.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.05",
                                fc=face, ec=edge, lw=0.6))
    ax.text(x, y, text, ha="center", va="center", fontsize=size)


def arrow(ax, a, b, colour, lw, label, label_xy, size=6, bold=False):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>", mutation_scale=6, color=colour, lw=lw,
                                 shrinkA=0, shrinkB=0))
    ax.text(*label_xy, label, ha="center", va="center", fontsize=size, color=colour,
            fontweight="bold" if bold else "normal")


def make():
    fs.setup()
    fig, ax = plt.subplots(figsize=(fs.COLUMN_WIDTH, 2.25))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.6)
    ax.axis("off")
    ax.text(0.05, 6.45, "The check compares subsets; true inflation compares models", fontsize=6.8,
            fontweight="bold", va="top")
    ax.text(0.05, 6.0, "Both models train on the same amount of data; only the leaking images differ",
            fontsize=5.3, color=GREY, va="top")
    xl, xc, yt, yb, bw, bh = 5.0, 8.55, 4.2, 2.5, 2.1, 0.7
    ax.text(xl, 4.75, "Leaked test images (share $w$)", ha="center", va="bottom", fontsize=6, fontweight="bold")
    ax.text(xc, 4.75, "Clean test images", ha="center", va="bottom", fontsize=6, fontweight="bold")
    ax.text(0.05, yt + 0.12, "$f^+$ keeps the leak", fontsize=6, fontweight="bold", va="bottom")
    ax.text(0.05, yt - 0.05, "with the leaking images", fontsize=5, color=GREY, va="top")
    ax.text(0.05, yb + 0.12, "$f^-$ leak removed", fontsize=6, fontweight="bold", va="bottom")
    ax.text(0.05, yb - 0.05, "same size, without them", fontsize=5, color=GREY, va="top")
    box(ax, xl, yt, bw, bh, r"$\mathrm{Acc}(L, f^+)$")
    box(ax, xc, yt, bw, bh, r"$\mathrm{Acc}(C, f^+)$")
    box(ax, xl, yb, bw, bh, r"$\mathrm{Acc}(L, f^-)$")
    box(ax, xc, yb, bw, bh, r"$\mathrm{Acc}(C, f^-)$")
    arrow(ax, (xl + bw / 2 + 0.05, yt), (xc - bw / 2 - 0.05, yt), CHECK, 1.4, "check", ((xl + xc) / 2, yt + 0.28), 6, True)
    arrow(ax, (xl + bw / 2 + 0.05, yb), (xc - bw / 2 - 0.05, yb), "0.6", 0.6, "$D$", ((xl + xc) / 2, yb + 0.22))
    arrow(ax, (xl, yt - bh / 2 - 0.05), (xl, yb + bh / 2 + 0.05), "0.6", 0.6, "$LB$", (xl - 0.35, (yt + yb) / 2))
    arrow(ax, (xc, yt - bh / 2 - 0.05), (xc, yb + bh / 2 + 0.05), "0.6", 0.6, "$S$", (xc + 0.3, (yt + yb) / 2))
    ax.add_patch(FancyBboxPatch((0.05, 0.1), 9.9, 1.45, boxstyle="round,pad=0,rounding_size=0.08",
                                fc="#F2F2F2", ec="0.75", lw=0.5))
    ax.text(0.3, 1.22, r"$\Delta_{\mathrm{test}} = I + w\cdot D - S$,  where  $I = w\cdot LB + (1-w)\cdot S$",
            fontsize=6.3, va="center")
    ax.text(0.3, 0.78, r"$\Delta_{\mathrm{test}}$, the usual check: $w\times(\mathrm{Acc}(L, f^+) - \mathrm{Acc}(C, f^+))$. "
            r"$I$: true inflation.", fontsize=5.6, va="center")
    ax.text(0.3, 0.42, r"$LB$: leak benefit. $S$: spillover. $D$: difficulty gap. "
            r"The check is exact only if $w\cdot D = S$.", fontsize=5.6, va="center")
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT), help="where figures/ is written")
    args = ap.parse_args()
    fs.save(make(), "fig1", Path(args.root))
    print("wrote figures/final/fig1.pdf and figures/drafts/fig1.png")


if __name__ == "__main__":
    main()
