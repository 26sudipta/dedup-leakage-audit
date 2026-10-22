"""Phase 7 recheck (21 Oct 2026): every Phase 6 record, checked without the project's leakage package.

    python code/scripts/checks/phase7_verify_records.py MERGED_DIR .

MERGED_DIR is the folder made by `phase6.py merge` (it holds runs/). Recomputes every stored estimand from
the per-image predictions, checks the identity, the provenance (commit 094d9d4, code hash, T4, no dry run),
the registered seeds, that no model appears twice, fixed test sets across seeds, P5/P6 pairing and the
anchor's 460 images. Prints PROBLEMS: 0 when everything holds. Not part of the registered analysis."""
import json, glob, sys, collections
import numpy as np, pandas as pd
R, ROOT = sys.argv[1], sys.argv[2]
recs = {}
for f in sorted(glob.glob(f"{R}/runs/*.json")):
    d = json.load(open(f))
    recs[(d["config"]["name"], d["learner"], d["seed"])] = d
problems = []
def acc(c, m):
    return c[m].mean()
n_models = 0
for (name, learner, seed), d in recs.items():
    y = np.array(d["test"]["label"]); L = np.array(d["test"]["leaked"], bool); C = ~L
    p = np.array(d["pred"]["plus"]) == y; m = np.array(d["pred"]["minus"]) == y
    e = d["estimands"]
    mine = dict(w=L.mean(), acc_all_plus=p.mean(), acc_all_minus=m.mean(), acc_L_plus=acc(p, L), acc_L_minus=acc(m, L),
                acc_C_plus=acc(p, C), acc_C_minus=acc(m, C))
    mine["delta_test"] = mine["acc_all_plus"] - mine["acc_C_plus"]
    mine["I"] = mine["acc_all_plus"] - mine["acc_all_minus"]
    mine["LB"] = mine["acc_L_plus"] - mine["acc_L_minus"]
    mine["S"] = mine["acc_C_plus"] - mine["acc_C_minus"]
    mine["D"] = mine["acc_L_minus"] - mine["acc_C_minus"]
    mine["wD"] = mine["w"] * mine["D"]
    mine["check_error"] = mine["delta_test"] - mine["I"]
    if "full" in d["pred"]:
        fu = np.array(d["pred"]["full"]) == y
        mine["delta_test_full"] = fu.mean() - acc(fu, C)
    for k, v in mine.items():
        if k not in e: problems.append(f"{name} {learner} s{seed}: {k} missing"); continue
        if abs(e[k] - v) > 1e-12: problems.append(f"{name} {learner} s{seed}: {k} stored {e[k]} mine {v}")
    gap = mine["delta_test"] - (mine["I"] + mine["wD"] - mine["S"])
    if abs(gap) > 1e-12: problems.append(f"{name} s{seed}: identity gap {gap}")
    for part in d["pred"]:
        n_models += 1
        if d["device"][part] != "Tesla T4": problems.append(f"{name} s{seed} {part}: device {d['device'][part]}")
        if len(d["pred"][part]) != len(y): problems.append(f"{name} s{seed} {part}: pred length")
    if d["git_commit"] != "094d9d4" or d["code_hash"] != "df1bc887aca8" or d["code_dirty"] or d["dry_run_fraction"] is not None or d["epochs_override"] is not None:
        problems.append(f"{name} s{seed}: provenance {d['git_commit']} {d['code_hash']} dirty={d['code_dirty']} dry={d['dry_run_fraction']} ep={d['epochs_override']}")
    if not (0 < L.sum() < len(L)): problems.append(f"{name} s{seed}: no leaked or no clean")
    if d["fingerprint"]["plus"] == d["fingerprint"]["minus"]: problems.append(f"{name} s{seed}: plus==minus fingerprint")
# seeds per cell
cells = collections.defaultdict(list)
for (name, learner, seed) in recs: cells[(name, learner)].append(seed)
for k, s in sorted(cells.items()):
    want = list(range(18)) if k[0] in ("e1_cifar10_random", "e2a_cifar10_tint0.95") else list(range(5))
    if sorted(s) != want: problems.append(f"{k}: seeds {sorted(s)}")
# all fingerprints unique across the whole set
fps = [fp for d in recs.values() for fp in d["fingerprint"].values()]
dup = [f for f, c in collections.Counter(fps).items() if c > 1]
if dup: problems.append(f"{len(dup)} duplicated model fingerprints")
# fixed test sets: identical paths/labels/groups across seeds for CIFAR-10 and brain MRI cells
for (name, learner), seeds in cells.items():
    if name.startswith("e2b"): continue
    base = recs[(name, learner, seeds[0])]["test"]
    for s in seeds[1:]:
        t = recs[(name, learner, s)]["test"]
        for k in ("path", "label", "group_id"):
            if t[k] != base[k]: problems.append(f"{name} s{s}: test {k} differs from s{seeds[0]}")
# pairing for P5 and P6, and E3 ft_std vs ft_mem
for a, b, n in [("e1_cifar10_random", "e2a_cifar10_tint0.95", 18), ("e2b_plantvillage_segmented", "e2b_plantvillage_color", 5)]:
    for s in range(n):
        ta, tb = recs[(a, "ft_std", s)]["test"], recs[(b, "ft_std", s)]["test"]
        for k in ("label", "group_id", "leaked"):
            if ta[k] != tb[k]: problems.append(f"{a}/{b} s{s}: {k} not paired")
# anchor set on E3
anc = pd.read_csv(f"{ROOT}/results/tables/t18_flagged_test.csv").set_index("test_path")
for s in range(5):
    paths = recs[("e3_brain_mri", "ft_std", s)]["test"]["path"]
    fl = np.array([anc.ncc_lanczos[p] >= 0.98 for p in paths])
    if fl.sum() != 460 or len(set(paths)) != 1600: problems.append(f"E3 s{s}: anchor {fl.sum()}")
print("records", len(recs), "models", n_models)
print("cells", {f"{k[0]}:{k[1]}": len(v) for k, v in sorted(cells.items())})
print("PROBLEMS:", len(problems)); print("\n".join(problems[:50]))
