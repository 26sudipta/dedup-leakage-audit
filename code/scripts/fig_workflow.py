"""Workflow figure (Fig. 2 of the paper), drawn as SVG (22 Oct 2026).

From the project root:
    python code/scripts/fig_workflow.py

One column of steps, beige for ordinary steps, purple for the paired f+/f- comparison and the
quantities computed from it, a dashed box around the two training runs, sans-serif font. What each
step says, checked against Section IV and the result files:
  - datasets: CIFAR-10 and brain MRI use their official splits; PlantVillage holds out 20% of leaves;
  - twins: the two thresholds, mirror images, and leaves on PlantVillage (no twin search there);
  - leak conditions: the 10% planted leaks, natural twins and the two shortcut designs (P5, P6);
  - training: the learners, and 'settings' next to seed and data order (Section IV, Statistics);
  - quantities: the identity that gives the check's error, the point of the paper;
  - tests: cluster bootstrap with its 2,000 resamples, Holm over P1-P7, TOST at +-2 points for P7;
  - verification: what the independent scripts cover (the 197 FT-std and FT-mem runs, and P1-P7).
Writes figures/final/fig_workflow.svg and .pdf, and figures/drafts/fig_workflow.png. Needs rsvg-convert
(librsvg2-bin) for the PDF and PNG. Text widths are measured with Liberation Sans, the font librsvg
uses in place of Helvetica and Arial, and the script stops if a line does not fit inside its box.
"""
import argparse
import re
import subprocess
from pathlib import Path

from PIL import ImageFont

ROOT = Path(__file__).resolve().parents[2]
FONT_DIR = Path("/usr/share/fonts/truetype/liberation")

PLAIN = dict(face="#F1EFE8", edge="#5F5E5A", title="#2C2C2A", body="#5F5E5A")
PAIRED = dict(face="#EEEDFE", edge="#534AB7", title="#3C3489", body="#534AB7")
LINE, GROUP = "#444441", "#888780"

W = 380                      # viewBox width; 3.5 in in the paper, so 1 unit is about 0.66 pt
CX, BOX_W = 190, 300         # main column of steps
F_CX, F_W = (96, 284), 140   # the two training runs
TITLE, BODY, NOTE = 13, 11, 10.5
PAD = 10                     # least free space left and right of a line inside its box
GAP = 16                     # arrow between two steps

# {i:x} italic, {^:x} superscript, {_:x} subscript
F_PLUS, F_MINUS = "{i:f}{^:+}", "{i:f}{^:−}"
DTEST = "Δ{_:test}"
STEPS_TOP = [
    ("Prepare datasets", ["CIFAR-10 with ciFAIR, brain MRI, PlantVillage",
                          "Official splits; PlantVillage holds out 20% of leaves"], PLAIN),
    ("Detect twins", ["Correlation on 64×64 thumbnails, mirrors included",
                      "Cut-off 0.95 on CIFAR-10, 0.98 on brain MRI",
                      "PlantVillage: photos of the same leaf"], PLAIN),
    ("Build leak conditions", ["Planted: 10% of test images, easy, random or hard",
                               "Natural twins; border-tint and background shortcuts"], PLAIN),
]
TRAIN = [(f"Train {F_PLUS}", ["with the leak"]), (f"Train {F_MINUS}", ["no leak, same size"])]
TRAIN_NOTES = ["Same seed, data order and settings",
               "1-NN, linear probe, FT-std, FT-mem"]
STEPS_BOTTOM = [
    ("Score subsets", [f"Accuracy of {F_PLUS} and {F_MINUS} on {{i:L}}, {{i:C}} and {{i:L}} ∪ {{i:C}}"], PLAIN),
    ("Compute quantities", [f"{DTEST}, {{i:I}}, {{i:LB}}, {{i:D}}, {{i:S}}",
                            f"Error of the check: {DTEST} − {{i:I}} = {{i:wD}} − {{i:S}}"], PAIRED),
    ("Test statistically", ["Cluster bootstrap, 2,000 resamples; Holm over P1–P7",
                            "P7: TOST equivalence within ±2 points"], PLAIN),
    ("Verify independently", ["Separate scripts recheck all 197 FT-std and FT-mem",
                              "runs from their predictions and redo P1–P7"], PLAIN),
]

TOKEN = re.compile(r"\{([i^_]):([^}]*)\}")


def plain(s):
    return TOKEN.sub(lambda m: m.group(2), s)


def tspans(s):
    out, pos = [], 0
    for m in TOKEN.finditer(s):
        out.append(s[pos:m.start()])
        kind, inner = m.groups()
        if kind == "i":
            out.append(f'<tspan font-style="italic">{inner}</tspan>')
        else:
            shift, dx = ("super", ' dx="1"') if kind == "^" else ("sub", "")
            out.append(f'<tspan{dx} baseline-shift="{shift}" font-size="80%">{inner}</tspan>')
        pos = m.end()
    out.append(s[pos:])
    return "".join(out)


def check_fits(s, size, room, bold=False):
    font = ImageFont.truetype(str(FONT_DIR / ("LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf")),
                              size * 10)
    w = font.getlength(plain(s)) / 10
    if w > room - 2 * PAD:
        raise SystemExit(f"does not fit ({w:.0f} > {room - 2 * PAD}): {plain(s)!r}")


def text(x, y, s, size, color, bold=False):
    weight = ' font-weight="bold"' if bold else ""
    return (f'<text x="{x}" y="{y:g}" font-size="{size}"{weight} fill="{color}" text-anchor="middle" '
            f'dominant-baseline="central">{tspans(s)}</text>')


def box(out, cx, w, top, title, lines, style):
    h = 31 + 13.5 * len(lines)
    out.append(f'<rect x="{cx - w / 2:g}" y="{top:g}" width="{w}" height="{h:g}" rx="4" fill="{style["face"]}" '
               f'stroke="{style["edge"]}" stroke-width="1"/>')
    check_fits(title, TITLE, w, bold=True)
    out.append(text(cx, top + 15.5, title, TITLE, style["title"], bold=True))
    for i, line in enumerate(lines):
        check_fits(line, BODY, w)
        out.append(text(cx, top + 32 + 13.5 * i, line, BODY, style["body"]))
    return top + h


def path(out, d, arrow=True):
    end = ' marker-end="url(#arrow)"' if arrow else ""
    out.append(f'<path d="{d}" fill="none" stroke="{LINE}" stroke-width="1.5"{end}/>')


def column(out, steps, y):
    for i, (title, lines, style) in enumerate(steps):
        if i:
            path(out, f"M{CX} {y:g} V{y + GAP - 2:g}")
            y += GAP
        y = box(out, CX, BOX_W, y, title, lines, style)
    return y


def make():
    out = []
    y = column(out, STEPS_TOP, 10)
    # fork into the two training runs, inside the dashed box
    split, group_top = y + 11, y + 19
    f_top = group_top + 13
    path(out, f"M{CX} {y:g} V{split:g} H{F_CX[0]} V{f_top - 2:g}")
    path(out, f"M{CX} {split:g} H{F_CX[1]} V{f_top - 2:g}")
    f_bottom = max(box(out, cx, F_W, f_top, title, lines, PAIRED) for cx, (title, lines) in zip(F_CX, TRAIN))
    note_y = f_bottom + 13
    for i, note in enumerate(TRAIN_NOTES):
        check_fits(note, NOTE, F_CX[1] - F_CX[0])  # must sit between the two vertical lines
        out.append(text(CX, note_y + 13 * i, note, NOTE, PLAIN["body"]))
    group_bottom = note_y + 13 * (len(TRAIN_NOTES) - 1) + 11
    gx0, gx1 = F_CX[0] - F_W / 2 - 14, F_CX[1] + F_W / 2 + 14
    out.insert(0, f'<rect x="{gx0:g}" y="{group_top:g}" width="{gx1 - gx0:g}" height="{group_bottom - group_top:g}" '
                  f'rx="4" fill="none" stroke="{GROUP}" stroke-width="1" stroke-dasharray="5 4"/>')
    # merge into the scoring step
    join, y = group_bottom + 10, group_bottom + 26
    path(out, f"M{F_CX[0]} {f_bottom:g} V{join:g} H{CX} V{y - 2:g}")
    path(out, f"M{F_CX[1]} {f_bottom:g} V{join:g} H{CX}", arrow=False)
    height = column(out, STEPS_BOTTOM, y) + 10
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{2 * W}" height="{2 * height:g}" '
            f'viewBox="0 0 {W} {height:g}" font-family="Helvetica, Arial, sans-serif">\n'
            '<title>Workflow of the leakage audit</title>\n'
            '<desc>Prepare datasets, detect twins, build leak conditions, train f+ and f- with paired seeds, '
            'score subsets, compute quantities, test statistically, verify independently.</desc>\n'
            '<defs>\n<marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto">\n<path d="M0 0L10 5L0 10z" fill="{LINE}"/>\n</marker>\n</defs>\n'
            f'<rect x="0" y="0" width="{W}" height="{height:g}" fill="#FFFFFF"/>\n')
    return head + "\n".join(out) + "\n</svg>\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT), help="where figures/ is written")
    args = ap.parse_args()
    root = Path(args.root)
    svg = root / "figures/final/fig_workflow.svg"
    svg.write_text(make(), encoding="utf-8")
    subprocess.run(["rsvg-convert", "-f", "pdf", "-o", str(svg.with_suffix(".pdf")), str(svg)], check=True)
    subprocess.run(["rsvg-convert", "-f", "png", "-w", "1100", "-b", "white", "-o",
                    str(root / "figures/drafts/fig_workflow.png"), str(svg)], check=True)
    print("wrote figures/final/fig_workflow.svg, fig_workflow.pdf and figures/drafts/fig_workflow.png")


if __name__ == "__main__":
    main()
