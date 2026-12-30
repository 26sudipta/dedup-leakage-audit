"""Phase 6 (T30-T34): the fine-tuning work list, what is done, and a runner that fills one GPU session.

From the project root:
    python code/scripts/phase6.py designs                 # where the data are: results/tables/phase6_designs.json
    python code/scripts/phase6.py status [DIR ...]         # what is done (results folder, or these folders)
    python code/scripts/phase6.py needs --share cifar10    # datasets that share's remaining work needs
    python code/scripts/phase6.py run --share cifar10 --stop-at UNIX_TIME
    python code/scripts/phase6.py merge SRC [SRC ...] --into DIR

The work list follows the plan and T26 (19 Oct 2026): FT-std on 5 paired seeds (0-4) of every cell,
FT-mem too for E3, and 18 seeds (0-17) for the two cells P5 compares (E1 CIFAR-10 random and E2a
tint 0.95). Core comes first (T30-T32), then T33, the extra P5 seeds and T34.

`run` trains what is still to do, in that order, as long as each config's next models fit before
--stop-at (estimated from the T26 speeds on a T4), so a Kaggle or Colab session ends cleanly. Every
replicate must build the design in results/tables/phase6_designs.json (computed from the committed
caches), and every model must train on a T4. Finished models are never trained again, and a
model cut off mid-way resumes from its last epoch, in the same results folder.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
from leakage import learners, runner  # noqa: E402

BLOCKS = [  # (task, configs, learners, seeds), in the order they run
    ("T30", ["e1_cifar10_easy", "e1_cifar10_random", "e1_cifar10_hard", "e1_cifar10_natural"], ["ft_std"], range(5)),
    ("T31", ["e1_brain_mri_easy", "e1_brain_mri_random", "e1_brain_mri_hard"], ["ft_std"], range(5)),
    ("T32", ["e3_brain_mri"], ["ft_std", "ft_mem"], range(5)),
    ("T33", ["e2a_cifar10_tint0.8", "e2a_cifar10_tint0.95"], ["ft_std"], range(5)),
    ("P5", ["e1_cifar10_random", "e2a_cifar10_tint0.95"], ["ft_std"], range(5, 18)),
    ("T34", ["e2b_plantvillage_color", "e2b_plantvillage_segmented"], ["ft_std"], range(5)),
]
CORE = {"T30", "T31", "T32"}
# Two people run Phase 6, each on their own Kaggle account (19 Oct 2026), split by dataset so that no
# model is trained twice: about 25 GPU hours each, each doing their Core part first.
SHARES = {"cifar10": ["T30", "T33", "P5"], "brain_plantvillage": ["T31", "T32", "T34"]}
DESIGNS = ROOT / "results/tables/phase6_designs.json"
# Seconds per training image per epoch on a Colab T4, from the T26 pilot (each model's time includes one
# prediction pass): ResNet-50 at 224 px, 370 s for 4,143 images x 12 epochs; CIFAR ResNet-18, 775 s for
# 50,520 x 30. Training-set sizes from the Phase 4 runs. Used only to fit work into a session.
SECONDS_PER_IMAGE_EPOCH = {"resnet50": 370 / (4143 * 12), "resnet18_cifar": 775 / (50520 * 30)}
N_TRAIN = {"e1_cifar10": 50520, "e1_cifar10_natural": {"plus": 49520, "minus": 49520, "full": 50000},
           "e2a_cifar10": 50520, "e1_brain_mri": 4143, "e3_brain_mri": {"plus": 3983, "minus": 3983, "full": 5600},
           "e2b_plantvillage": 34235}
SAFETY = 1.2  # Kaggle's T4s and CPUs need not match Colab's


def config(name):
    return json.loads((ROOT / f"code/configs/{name}.json").read_text())


def work():
    """[(task, config name, learner, seed)] in run order; checks the list matches the configs."""
    assert sorted(sum(SHARES.values(), [])) == sorted(b[0] for b in BLOCKS), "the shares must split the tasks"
    items, seeds = [], {}
    for task, names, ls, ss in BLOCKS:
        for name in names:
            cfg = config(name)
            for learner in ls:
                assert learner in cfg["learners"], f"{name} has no {learner}"
                seeds.setdefault((name, learner), []).extend(ss)
                items += [(task, name, learner, s) for s in ss]
    for (name, learner), ss in seeds.items():
        assert sorted(ss) == sorted(config(name)["ft_seeds"]), f"{name} {learner}: seeds {ss} are not the config's"
    for p in sorted((ROOT / "code/configs").glob("*.json")):  # every fine-tuned cell is in the list
        cfg = json.loads(p.read_text())
        for learner in [l for l in cfg["learners"] if l.startswith("ft_")]:
            assert (cfg["name"].startswith("t26_") or cfg["name"].endswith("_d20")
                    or (cfg["name"], learner) in seeds), f"{p.name}: {learner} missing"
    return items


def minutes(name, learner, models):
    cfg = config(name)
    r = learners.recipe(learner, cfg["dataset"])
    n = N_TRAIN[next(k for k in sorted(N_TRAIN, key=len, reverse=True) if name.startswith(k))]
    images = sum(n[m] if isinstance(n, dict) else n for m in models)
    return images * r.epochs * SECONDS_PER_IMAGE_EPOCH[r.arch] / 60


def record_problems(rec, cfg, expected, chash):
    """Why a run record cannot count as a Phase 6 run (empty if it can)."""
    out = []
    if runner.replicate_config(rec["config"]) != runner.replicate_config(cfg):
        out.append("another config")
    if rec.get("dry_run_fraction") or rec.get("epochs_override"):
        out.append("a dry run")
    if rec.get("code_hash") != chash:
        out.append(f"other code ({rec.get('code_hash')})")
    if expected is not None and rec.get("design_digest") != expected:
        out.append("another design")
    if any("T4" not in d for d in rec.get("device", {}).values()):
        out.append(f"not a T4 ({sorted(set(rec['device'].values()))})")
    if set(rec.get("pred", {})) >= set(runner.models_of(cfg)):  # every model trained: the estimands must be there
        if "estimands" not in rec:
            out.append("no estimands (the identity check stopped it)")
        elif not abs(rec["estimands"].get("identity_gap", float("nan"))) < 1e-9:
            out.append("the identity does not hold")
    return out


def find(dirs, name, learner, seed):
    """The best record of one item over result folders: (record, folder), most models done first."""
    best = (None, None)
    for d in dirs:
        p = Path(d) / "runs" / f"{name}_{learner}_s{seed}.json"
        if p.exists():
            rec = json.loads(p.read_text())
            if best[0] is None or len(rec["pred"]) > len(best[0]["pred"]):
                best = (rec, d)
    return best


def state(dirs=None, tasks=None):
    """[(task, name, learner, seed, models still to do, problems)] for the work list."""
    dirs = dirs or [runner.results_dir()]
    expected = json.loads(DESIGNS.read_text()) if DESIGNS.exists() else {}
    chash = runner.code_hash()
    out = []
    for task, name, learner, seed in work():
        if tasks and task not in tasks:
            continue
        cfg = config(name)
        models = runner.models_of(cfg)
        rec, _ = find(dirs, name, learner, seed)
        todo, problems = models, []
        if rec is not None:
            problems = record_problems(rec, cfg, expected.get(name, {}).get(str(seed)), chash)
            todo = [m for m in models if m not in rec["pred"]]
        out.append((task, name, learner, seed, todo, problems))
    return out


def cmd_status(args):
    rows = state(args.dirs or None)
    print(f"{'task':5} {'models done':>12} {'GPU hours left':>15}  problems")
    for task in [b[0] for b in BLOCKS]:
        mine = [r for r in rows if r[0] == task]
        total = sum(len(runner.models_of(config(r[1]))) for r in mine)
        left = sum(len(r[4]) for r in mine)
        hours = sum(minutes(r[1], r[2], r[4]) for r in mine) / 60
        bad = [f"{r[1]} {r[2]} s{r[3]}: {', '.join(r[5])}" for r in mine if r[5]]
        print(f"{task:5} {total - left:>5} of {total:<5} {hours:>14.1f}  {len(bad) or ''}")
        for b in bad:
            print("      ", b)
    core = sum(minutes(r[1], r[2], r[4]) for r in rows if r[0] in CORE) / 60
    print(f"\nCore left: {core:.1f} GPU hours; all left: {sum(minutes(r[1], r[2], r[4]) for r in rows) / 60:.1f}"
          " (estimated from the T26 speeds)")
    return 1 if any(r[5] for r in rows) else 0


def cmd_needs(args):
    """Print the datasets the remaining work needs, one per line (the notebooks fetch only those)."""
    names = {r[1] for r in state(tasks=SHARES[args.share]) if r[4]}
    for ds in sorted({config(n)["dataset"] for n in names}):
        print(ds)


def cmd_designs(args):
    """Every Phase 6 replicate's design digest, built as fine-tuning builds it (no embeddings)."""
    t22 = json.loads((ROOT / "results/tables/t22_designs.json").read_text())
    out = {}
    for name in dict.fromkeys(r[1] for r in work()):
        cfg = config(name)
        df, _, emb, alpha, _, _ = runner.prepare(cfg, only_learners=["ft_std"])
        out[name] = {}
        for seed in sorted({r[3] for r in work() if r[1] == name}):
            d = runner.DESIGNS[cfg["design"]](df, cfg, seed, emb)
            runner.check_design(df, d, cfg)
            out[name][str(seed)] = digest = runner.design_digest(cfg, d, alpha)
            want = t22.get(name, {}).get(str(seed))
            assert want in (None, digest), f"{name} s{seed}: differs from the T22 design it must equal"
            print(name, seed, digest, "(matches T22)" if want else "", flush=True)
    DESIGNS.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("written", DESIGNS)


def cmd_run(args):
    import torch
    if args.device != "cpu":
        name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU"
        if "T4" not in name:
            raise SystemExit(f"this session has {name}; Phase 6 trains every model on a T4")
    expected = json.loads(DESIGNS.read_text())
    groups = {}  # (task, name, learner) -> pending seeds, in run order; per task, so Core runs before P5's extra seeds
    for task, name, learner, seed, todo, problems in state(tasks=SHARES[args.share]):
        if problems:
            raise SystemExit(f"{name} {learner} s{seed} cannot be resumed: {', '.join(problems)}")
        if todo:
            groups.setdefault((task, name, learner), []).append((seed, todo))
    for (task, name, learner), pending in groups.items():
        seeds, need = [], 0.0
        for seed, todo in pending:  # as many of this config's seeds as fit
            m = minutes(name, learner, todo) * 60 * SAFETY
            if time.time() + need + m > args.stop_at:
                break
            seeds.append(seed)
            need += m
        if not seeds:
            print(f"{task} {name} {learner}: the next seed does not fit in the time left; skipped", flush=True)
            continue
        print(f"\n== {task} {name} {learner}, seeds {seeds} (about {need / 3600:.1f} h)", flush=True)
        def done(p):
            e = json.loads(p.read_text())["estimands"]
            print(f"{p.stem}: Δtest={e['delta_test']:+.4f} I={e['I']:+.4f} LB={e['LB']:+.4f}", flush=True)
            push(f"{p.stem} ({args.share})")

        runner.run(config(name), only_learners=[learner], only_seeds=seeds, expected_designs=expected[name],
                   device=args.device, on_record=done)
    clean_checkpoints()
    push(f"end of session ({args.share})")


def push(message):
    """Commit the run records to the results folder's git branch and push them, if it is a clone.

    On Kaggle the results folder is a clone of this share's results branch (phase6/<share>), so
    every finished replicate reaches GitHub at once and the next session carries on from it.
    A failed push is retried, then reported; the records stay in the folder for the next push.
    """
    res = runner.results_dir()
    if not (res / ".git").exists():
        return

    def git(*a):
        r = subprocess.run(["git", "-C", str(res), *a], capture_output=True, text=True)
        return r.returncode, re.sub(r"x-access-token:[^@\s]*@", "x-access-token:***@", r.stdout + r.stderr)

    git("add", "-f", "runs", "run_log.csv")
    if git("diff", "--cached", "--quiet")[0] == 0:
        return
    git("commit", "-q", "-m", message)
    for wait in (0, 2, 4, 8, 16):
        time.sleep(wait)
        code, out = git("push", "-q", "origin", "HEAD")
        if code == 0:
            print("pushed to GitHub:", message, flush=True)
            return
        git("pull", "-q", "--rebase", "origin", git("branch", "--show-current")[1].strip())
    print(f"could not push to GitHub ({out.strip()[-300:]}); the records stay here and go with the next push",
          flush=True)


def clean_checkpoints():
    """Delete the checkpoints of finished models (they are only for resuming)."""
    ck_dir = runner.learners_checkpoint("x").parent
    for ck in sorted(ck_dir.glob("*.pt")):
        model_id = ck.stem
        run_id, m = model_id.rsplit("_", 1)
        p = runner.results_dir() / "runs" / f"{run_id}.json"
        if p.exists() and m in json.loads(p.read_text())["pred"]:
            ck.unlink()


def cmd_merge(args):
    """Copy the most complete record of every item from SRC folders into DIR (refusing conflicts)."""
    dest = Path(args.into)
    (dest / "runs").mkdir(parents=True, exist_ok=True)
    for _, name, learner, seed in work():
        recs = [(json.loads(p.read_text()), p) for d in args.srcs
                for p in [Path(d) / "runs" / f"{name}_{learner}_s{seed}.json"] if p.exists()]
        if not recs:
            continue
        for a, pa in recs:  # a model trained twice must have given the same predictions
            for b, pb in recs:
                for m in set(a["pred"]) & set(b["pred"]):
                    if a["pred"][m] != b["pred"][m]:
                        raise SystemExit(f"{pa} and {pb} disagree on model {m}; keep one and run again")
        rec, src = max(recs, key=lambda x: len(x[0]["pred"]))
        if src.resolve() != (dest / "runs" / src.name).resolve():
            shutil.copy2(src, dest / "runs" / src.name)
        for d in args.srcs:  # checkpoints of models still unfinished in the chosen record
            for ck in (Path(d) / "checkpoints").glob(f"{name}_{learner}_s{seed}_*.pt"):
                if ck.stem.rsplit("_", 1)[1] not in rec["pred"] and Path(d) == src.parent.parent:
                    (dest / "checkpoints").mkdir(exist_ok=True)
                    if ck.resolve() != (dest / "checkpoints" / ck.name).resolve():
                        shutil.copy2(ck, dest / "checkpoints" / ck.name)
    logs = [Path(d) / "run_log.csv" for d in args.srcs if (Path(d) / "run_log.csv").exists()]
    if logs and not (dest / "run_log.csv").exists():
        shutil.copy2(max(logs, key=lambda p: p.stat().st_size), dest / "run_log.csv")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("designs")
    s = sub.add_parser("status")
    s.add_argument("dirs", nargs="*")
    s = sub.add_parser("needs")
    s.add_argument("--share", choices=SHARES, required=True)
    s = sub.add_parser("run")
    s.add_argument("--share", choices=SHARES, required=True, help="whose part of the work list to run")
    s.add_argument("--stop-at", type=float, required=True, help="no model starts that would not end by then")
    s.add_argument("--device", default="cuda")
    s = sub.add_parser("merge")
    s.add_argument("srcs", nargs="+")
    s.add_argument("--into", required=True)
    args = ap.parse_args()
    sys.exit({"designs": cmd_designs, "status": cmd_status, "needs": cmd_needs, "run": cmd_run,
              "merge": cmd_merge}[args.cmd](args))


if __name__ == "__main__":
    main()
