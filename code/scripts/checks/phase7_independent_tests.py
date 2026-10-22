"""Phase 7 recheck (21 Oct 2026): P1-P7 written again from the OSF registration text alone, with no project code.

    python code/scripts/checks/phase7_independent_tests.py MERGED_DIR . N_BOOT SEED [SEED ...]

Cluster bootstrap over test-image groups crossed with seeds, one-sided p as (1 + wrong-side draws) / (1 + B),
TOST at +-2 points for P7, Holm over seven. Its random draws differ from the registered script's, so intervals
and p-values agree only up to bootstrap noise; the registered numbers are t36_primary_tests.py's. Used to
confirm the T36 outcomes (20,000 resamples) and their stability over 20 other bootstrap seeds (exploratory)."""
import json, glob, sys
import numpy as np, pandas as pd
R, ROOT, B = sys.argv[1], sys.argv[2], int(sys.argv[3]); SEEDS = [int(s) for s in sys.argv[4:]]
recs = {}
for f in glob.glob(f"{R}/runs/*ft_std*.json"):
    d = json.load(open(f)); recs[(d["config"]["name"], d["seed"])] = d
anc = pd.read_csv(f"{ROOT}/results/tables/t18_flagged_test.csv").set_index("test_path").ncc_lanczos >= 0.98
TESTS = [("P1", ["e1_cifar10_hard"], "err", "below"), ("P2", ["e1_cifar10_easy"], "err", "above"),
         ("P3", ["e1_brain_mri_hard"], "err", "below"), ("P4", ["e1_brain_mri_easy"], "err", "above"),
         ("P5", ["e1_cifar10_random", "e2a_cifar10_tint0.95"], "LB", "above"),
         ("P6", ["e2b_plantvillage_segmented", "e2b_plantvillage_color"], "LB", "above"),
         ("P7", ["e3_brain_mri"], "full", "tost")]
def arrays(cell, s, kind):
    d = recs[(cell, s)]; y = np.array(d["test"]["label"])
    if kind == "full":
        f = (np.array(d["pred"]["full"]) == y).astype(float)
        L = np.array([anc[p] for p in d["test"]["path"]], float)
        return f, f, L, d["test"]["group_id"]
    return ((np.array(d["pred"]["plus"]) == y).astype(float), (np.array(d["pred"]["minus"]) == y).astype(float),
            np.array(d["test"]["leaked"], float), d["test"]["group_id"])
def index(kind, W, p, m, L):
    """W: (b, N) image weights. Returns (b,) values of the index; nan if no leaked or no clean weight."""
    C = 1 - L
    wl, wc, wa = W @ L, W @ C, W.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        if kind == "LB":
            v = (W @ (p * L) - W @ (m * L)) / wl
        elif kind == "err":      # Δtest − I = Acc(all, f−) − Acc(C, f+)
            v = W @ m / wa - W @ (p * C) / wc
        else:                    # Δtest of the full model
            v = W @ p / wa - W @ (p * C) / wc
    v[(wl == 0) | (wc == 0)] = np.nan
    return v
def run(seed):
    rng = np.random.default_rng(seed); out = []
    for test, cells, kind, side in TESTS:
        seeds = sorted(s for (c, s) in recs if c == cells[0])
        per = [[arrays(c, s, kind) for s in seeds] for c in cells]
        allg = sorted(set(g for r in per[0] for g in r[3]))
        gi = {g: i for i, g in enumerate(allg)}
        idx = [np.array([gi[g] for g in r[3]]) for r in per[0]]
        # point estimate: mean over seeds of the per-seed index (all weights 1)
        pts = [np.mean([index(kind, np.ones((1, len(r[0]))), r[0], r[1], r[2])[0] for r in cell]) for cell in per]
        point = pts[0] - pts[1] if len(cells) == 2 else pts[0]
        draws = []
        for b0 in range(0, B, 250):
            b = min(250, B - b0)
            counts = rng.multinomial(len(allg), np.full(len(allg), 1 / len(allg)), size=b).astype(float)
            pick = rng.integers(0, len(seeds), (b, len(seeds)))
            vals = []
            for cell in per:
                per_seed = np.stack([index(kind, counts[:, idx[j]], *cell[j][:3]) for j in range(len(seeds))], 1)
                vals.append(np.nanmean(np.take_along_axis(per_seed, pick, 1), 1))
            draws.append(vals[0] - vals[1] if len(cells) == 2 else vals[0])
        dr = np.concatenate(draws); dr = dr[~np.isnan(dr)]
        if side == "tost":
            p = max((1 + (dr <= -0.02).sum()) / (1 + len(dr)), (1 + (dr >= 0.02).sum()) / (1 + len(dr)))
        elif side == "below":
            p = (1 + (dr >= 0).sum()) / (1 + len(dr))
        else:
            p = (1 + (dr <= 0).sum()) / (1 + len(dr))
        lo, hi = np.percentile(dr, [2.5, 97.5])
        out.append(dict(test=test, est=100 * point, lo95=100 * lo, hi95=100 * hi, p=p))
    df = pd.DataFrame(out)
    order = np.argsort(df.p.values); adj = np.empty(7); run_max = 0
    for k, i in enumerate(order):
        run_max = max(run_max, min(1, (7 - k) * df.p.values[i])); adj[i] = run_max
    df["p_holm"] = adj
    df["outcome"] = [("equivalent" if r.p_holm < .05 else "not replicated" if (r.lo95 > 2 or r.hi95 < -2) else "inconclusive")
                     if r.test == "P7" else ("pass" if r.p_holm < .05 else "fail") for r in df.itertuples()]
    return df
for s in SEEDS:
    df = run(s)
    print(f"--- bootstrap seed {s}, {B} resamples")
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
