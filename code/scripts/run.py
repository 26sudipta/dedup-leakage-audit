"""T17: run an experiment from its config.

Examples (from the project root):
    python code/scripts/run.py code/configs/e1_cifar10_hard.json
    python code/scripts/run.py code/configs/e1_cifar10_hard.json --learners 1nn linear
    python code/scripts/run.py code/configs/e1_cifar10_hard.json --dry-run 0.01 --epochs 1 --seeds 0
A dry run uses that share of each split, computes any missing embeddings on
the spot, trains on the CPU, and tags its run ids with "_dry". Writes results/runs/<run id>.json
and updates results/run_log.csv.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code/src"))
from leakage import runner  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--learners", nargs="*", help="run only these learners")
ap.add_argument("--seeds", nargs="*", type=int, help="run only these seeds")
ap.add_argument("--dry-run", type=float, metavar="FRACTION", help="use this share of each split")
ap.add_argument("--epochs", type=int, help="override the fine-tuning epochs (dry runs)")
ap.add_argument("--device", help="cuda or cpu; dry runs default to cpu (the laptop GPU is too small)")
args = ap.parse_args()

cfg = json.loads(Path(args.config).read_text())
for path in runner.run(cfg, fraction=args.dry_run, epochs=args.epochs, only_seeds=args.seeds,
                       compute_embeddings=bool(args.dry_run), only_learners=args.learners,
                       device=args.device or ("cpu" if args.dry_run else None)):
    rec = json.loads(path.read_text())
    e = rec["estimands"]
    print(f"{rec['run_id']}: w={e['w']:.3f} Δtest={e['delta_test']:+.4f} I={e['I']:+.4f} "
          f"LB={e['LB']:+.4f} S={e['S']:+.4f} D={e['D']:+.4f} identity gap={e['identity_gap']:.1e}")
