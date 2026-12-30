"""T39: Table II, the brain-MRI case study, with the verdict row from the registered signatures.

From the project root, after code/scripts/exhibits.py:
    python code/scripts/t39_table2.py [DIR ...] [--cells results/tables/exhibits_cells.csv]

Rows: learners (1-NN, linear probe, FT-std, FT-mem) on E3 (official split, mirror-aware twin groups).
Columns: Δtest, I, LB, D, S and Acc(L, f-), each with its 95% interval. Footer: twin rate, twin label
agreement, border-only accuracy, and the anchor's check (P7's statistic). Verdict row: each of the four
explanations judged exactly as the OSF registration's Inference criteria say (descriptive, outside the
Holm family; more than one can hold):
  "below/above zero": the 95% interval lies wholly below/above 0;
  "near zero": the 90% interval lies inside +-2 points;
  "near 1": the lower end of the 95% interval is at or above 97%.
  Supported when every part of the signature holds; ruled out when any part clearly fails (a "below
  zero" interval wholly above 0 or the reverse, a "near zero" 90% interval wholly outside +-2 points,
  a "near 1" interval ending below 97%, or no leaked image with a twin of another label); otherwise
  unclear. A verdict that needs a learner with no complete records reads "pending".
The twins explanation needs FT-std's f+ accuracy on the leaked images whose training twin has another
label minus Acc(C, f+), bootstrapped like everything else over those images and the clean ones.
Writes paper/tables/table2.tex and results/tables/t39_table2.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
sys.path.insert(0, str(ROOT / "code/scripts"))
import exhibits  # noqa: E402
from leakage import runner  # noqa: E402

CELL = "e3_brain_mri"
LEARNERS = ["1nn", "linear", "ft_std", "ft_mem"]
NAME = {"1nn": "1-NN", "linear": "Linear probe", "ft_std": "FT-std", "ft_mem": "FT-mem"}
COLUMNS = [("delta_test", r"$\dtest$"), ("I", r"$I$"), ("LB", r"$LB$"), ("D", r"$D$"), ("S", r"$S$"),
           ("acc_L_minus", r"$\Acc(L, \fm)$")]
MARGIN, NEAR_ONE = 0.02, 0.97
MISMATCH = ROOT / "results/tables/t25_twin_label_mismatches.csv"
TABLES = ROOT / "results/tables"


def below_zero(r, k):
    return "holds" if r[f"{k}_hi"] < 0 else "fails" if r[f"{k}_lo"] > 0 else "open"


def above_zero(r, k):
    return "holds" if r[f"{k}_lo"] > 0 else "fails" if r[f"{k}_hi"] < 0 else "open"


def near_zero(r, k):
    lo, hi = r[f"{k}_lo90"], r[f"{k}_hi90"]
    return "holds" if -MARGIN < lo and hi < MARGIN else "fails" if lo > MARGIN or hi < -MARGIN else "open"


def near_one(r, k):
    return "holds" if r[f"{k}_lo"] >= NEAR_ONE else "fails" if r[f"{k}_hi"] < NEAR_ONE else "open"


def verdict(parts):
    """parts: list of 'holds' / 'fails' / 'open' / 'pending'."""
    if "fails" in parts:
        return "ruled out"
    if "pending" in parts:
        return "pending"
    return "supported" if all(p == "holds" for p in parts) else "unclear"


def mismatch_gap(dirs, n_boot=exhibits.N_BOOT):
    """FT-std: Acc(mismatched leaked images, f+) - Acc(C, f+), with its 95% interval; None if not complete."""
    recs, missing = exhibits.load(dirs, CELL, "ft_std")
    if not recs or missing:
        return None
    bad = set(pd.read_csv(MISMATCH).path)
    mask = lambda r: np.array([p in bad for p in r["test"]["path"]])  # noqa: E731
    keep = lambda r: mask(r) | ~np.asarray(r["test"]["leaked"], bool)  # noqa: E731
    assert mask(recs[0]).sum() == len(bad) and all(np.asarray(recs[0]["test"]["leaked"])[mask(recs[0])]), \
        "every mismatched image is a leaked E3 test image"
    b = exhibits.boot(exhibits.replicates(recs, mask=mask, keep=keep), n_boot)
    d = b.draws["acc_L_plus"] - b.draws["acc_C_plus"]
    lo, hi = exhibits.interval(d, 0.95)
    return {"gap": b.estimate["acc_L_plus"] - b.estimate["acc_C_plus"], "gap_lo": lo, "gap_hi": hi,
            "n_mismatch": len(bad), "nan_draws": int(np.isnan(d).sum())}


def verdicts(rows, gap):
    """{explanation: (verdict, [(part, state)])} from complete learner rows (dict learner -> row)."""
    def part(learner, test, k):
        r = rows.get(learner)
        return "pending" if r is None else test(r, k)
    n_bad = len(pd.read_csv(MISMATCH))
    twins = ["holds" if n_bad else "fails"]
    twins.append("pending" if gap is None else
                 "holds" if gap["gap_hi"] < 0 else "fails" if gap["gap_lo"] > 0 else "open")
    sig = {
        "Leaked images are harder": [("D below zero, FT-std", part("ft_std", below_zero, "D")),
                                     ("LB above zero, FT-std", part("ft_std", above_zero, "LB"))],
        "The 12-epoch recipe does not memorize": [("LB near zero, FT-std", part("ft_std", near_zero, "LB")),
                                                  ("LB above zero, FT-mem", part("ft_mem", above_zero, "LB")),
                                                  ("LB above zero, 1-NN", part("1nn", above_zero, "LB"))],
        "Shortcuts already solve the task": [("Acc(L, f-) near 1, FT-std", part("ft_std", near_one, "acc_L_minus"))]
        + [(f"LB near zero, {NAME[l]}", part(l, near_zero, "LB")) for l in LEARNERS],
        "Twins carry different labels": [("a leaked image has a twin with another label", twins[0]),
                                         ("FT-std f+ on those minus Acc(C, f+) below zero", twins[1])],
    }
    return {k: (verdict([s for _, s in v]), v) for k, v in sig.items()}


def fmt(v, lo, hi, pct=False):
    return f"{100 * v:+.1f}" if not pct else f"{100 * v:.1f}", f"[{100 * lo:.1f}, {100 * hi:.1f}]"


def latex(rows, partial, verdict_rows, footer):
    out = [r"% Generated by code/scripts/t39_table2.py; do not edit by hand.",
           r"\begin{table}[t]", r"\centering",
           r"\caption{On brain MRI the leak did raise accuracy, and the check overstates the rise because the "
           r"leaked images are easier ($D>0$). E3 on the official split (points of accuracy, "
           r"mean over seeds with 95\% intervals; twin groups include mirror images).}",
           r"\label{tab:case}", r"\scriptsize", r"\setlength{\tabcolsep}{2.2pt}", r"\renewcommand{\arraystretch}{1.15}",
           # Full grid at the column's width, so it lines up with the notes below: the five terms share the width
           # left over by the learner names and the accuracy column.
           r"\begin{tabularx}{\columnwidth}{|l|" + r">{\raggedleft\arraybackslash}X|" * (len(COLUMNS) - 1) + "r|}",
           r"\hline",
           "Learner & " + " & ".join(h for _, h in COLUMNS) + r" \\ \hline"]
    for l in LEARNERS:
        r = rows.get(l) or partial.get(l)
        if r is None:
            out.append(NAME[l] + " & " + " & ".join(["--"] * len(COLUMNS)) + r" \\ \hline")
            continue
        est, ci = zip(*[fmt(r[k], r[f"{k}_lo"], r[f"{k}_hi"], pct=k.startswith("acc")) for k, _ in COLUMNS])
        est, ci = [[s.replace("-", "$-$") for s in x] for x in (est, ci)]  # a true minus sign, not a hyphen
        mark = "" if l in rows else r"$^\dagger$"
        out.append(r"\multirow{2}{*}{" + NAME[l] + mark + "} & " + " & ".join(est) + r" \\")  # estimate over its interval
        out.append(" & " + " & ".join(rf"{{\fontsize{{6}}{{7}}\selectfont {c}}}" for c in ci) + r" \\ \hline")
    out.append(r"\end{tabularx}")
    # The verdicts sit below the table, outside its borders, above the other notes.
    verdicts = (r"\textbf{Verdicts (registered signatures):} "
                + "; ".join(f"{k.lower()}: \\emph{{{v}}}" for k, v in verdict_rows) + ".")
    out.append(r"\par\smallskip\parbox{\columnwidth}{\scriptsize " + verdicts + r"\par " + footer
               + (r" $^\dagger$Preview: not every registered seed is in." if partial else "") + "}")
    out.append(r"\end{table}")
    return "\n".join(out) + "\n"


def footer_text(rows):
    lab = pd.read_csv(TABLES / "t25_twin_labels.csv")
    agree = lab[lab.quantity == "twin label agreement"].value.iloc[0]
    probes = pd.read_csv(TABLES / "t25_probes.csv")
    border = probes[probes.probe.str.startswith("border-only")].balanced_accuracy.iloc[0]
    leaked = int(lab[lab.quantity == "leaked test images"].value.iloc[0])
    mism = int(lab[lab.quantity.str.strip() == "some training twin has another label"].value.iloc[0])
    text = (f"Twins: {leaked:,} of the 1,600 test images ({100 * leaked / 1600:.1f}\\%) have one in training "
            f"at NCC $\\ge$ 0.98, counting mirror images. Label agreement among twins is {agree:.3f}; "
            f"just {mism} of the {leaked:,} leaked images have a twin with another label. "
            f"Border-only balanced accuracy: {border:.3f} (chance 0.25).")
    r = rows.get("ft_std")
    if r is not None and "anchor_full_delta_test" in r and not pd.isna(r["anchor_full_delta_test"]):
        e, c = fmt(r["anchor_full_delta_test"], r["anchor_full_delta_test_lo"], r["anchor_full_delta_test_hi"])
        text += f" The anchor's check (FT-std trained on all 5,600 images, its 460 leaked images): {e} {c}."
        if "full_delta_test" in r and not pd.isna(r["full_delta_test"]):
            e, c = fmt(r["full_delta_test"], r["full_delta_test_lo"], r["full_delta_test_hi"])
            text += f" The same model scored on all {leaked:,} twins (exploratory): {e} {c}."
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*", help="results folders holding runs/ (default: the results folder)")
    ap.add_argument("--cells", default=str(ROOT / "results/tables/exhibits_cells.csv"))
    ap.add_argument("--out-tex", default=str(ROOT / "paper/tables/table2.tex"))
    ap.add_argument("--out-csv", default=str(TABLES / "t39_table2.csv"))
    args = ap.parse_args()
    cells = pd.read_csv(args.cells)
    e3 = cells[cells.config == CELL]
    rows = {r.learner: r._asdict() for r in e3.itertuples() if r.status == "complete"}
    partial = {r.learner: r._asdict() for r in e3.itertuples() if r.status != "complete"}
    gap = mismatch_gap(args.dirs or [runner.results_dir()])
    v = verdicts(rows, gap)
    out = []
    for k, (verd, parts) in v.items():
        print(f"{k}: {verd}")
        for name, state in parts:
            print(f"    {name}: {state}")
            out.append({"explanation": k, "verdict": verd, "part": name, "state": state})
    if gap:
        print(f"FT-std f+ on mismatched twins minus clean: {100 * gap['gap']:+.1f} "
              f"[{100 * gap['gap_lo']:.1f}, {100 * gap['gap_hi']:.1f}] ({gap['n_mismatch']} images)")
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(args.out_csv, index=False)
    Path(args.out_tex).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_tex).write_text(latex(rows, partial, [(k, vv[0]) for k, vv in v.items()], footer_text(rows)))
    print(f"wrote {args.out_tex} and {args.out_csv}")


if __name__ == "__main__":
    main()
