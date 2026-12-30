# Deduplication Is Not a Leakage Test: Planted-Leak Evidence from Image Classification Benchmarks

**Authors:** Sudipta Das, Md Abdullah, Aritra Mohajan, Md Rashedul Islam, and Samir Shahriar Chowdhury  
**Venue:** 2027 7th International Conference on Electrical Engineering and Information & Communication Technology (ICEEICT)  
**Pre-registration (OSF):** https://osf.io/rj3em

This repository accompanies the paper *Deduplication Is Not a Leakage Test: Planted-Leak Evidence from Image Classification Benchmarks*. It holds the package, the configuration of every experiment, the stored per-image predictions of every model the paper reports, the lists of leaked test images, the scripts that turn them into the paper's tables and figures, and the five-step audit checklist.

The datasets are not included. `data/DATASETS.md` gives the source, version and licence of each one (CIFAR-10 with the ciFAIR duplicate lists, the Brain Tumor MRI Dataset version 2, the figshare brain-tumour set used for patient IDs, and PlantVillage).

## Five-Step Audit Checklist

The usual deduplication check ($\Delta_{\mathrm{test}}$, removing leaked test images and re-scoring the same model) satisfies the exact identity

$$\Delta_{\mathrm{test}} = I + wD - S, \qquad I = w\,LB + (1 - w)\,S,$$

where $I$ is true inflation, $w$ is the leaked test share, $D$ is the difficulty gap between leaked and clean test images on a leak-free size-matched model $f^{-}$, $LB$ is the leak benefit on leaked images, and $S$ is spillover to clean images. An audit that keeps $\Delta_{\mathrm{test}}$ should also report what it leaves out:

1. **Train a size-matched model without the leak ($f^{-}$) as well, and report true inflation $I$ beside $\Delta_{\mathrm{test}}$.** On brain-tumour MRI the two differed by 4.6 percentage points ($\Delta_{\mathrm{test}} = +7.4$ vs. $I = +2.8$ for FT-std).
2. **Report how easy the leaked images are for that model ($D$) and the leaked share $w$.** The check is off by $\Delta_{\mathrm{test}} - I = wD - S$.
3. **Detect twins under mirroring as well as re-encoding.** On brain MRI, plain resizing without mirrors flags 460 of 1,600 test images; with mirror images counted, 1,084 have a training twin.
4. **Report $\mathrm{Acc}(L, f^{-})$.** Near 100%, a null check means the leak had nothing left to add under the ceiling $LB \le 1 - \mathrm{Acc}(L, f^{-})$, not that the benchmark is clean.
5. **Report how many twins carry different labels.**

## Layout

| Path | Contents |
| --- | --- |
| `code/src/leakage/` | The package: data loading, twin search, planted leaks, shortcuts, learners, estimands and the cluster bootstrap. |
| `code/configs/` | One JSON file per experiment cell (E1, E2a, E2b, E3), for the exploratory 20% CIFAR-10 dose (`*_d20.json`), and for the pilot. |
| `code/scripts/` | One script per step, named by task number (`t07` to `t40`); `phase6.py` runs the fine-tuning; `t36_primary_tests.py` runs the seven registered tests; `exhibits.py` and `t37`–`t40` make the tables and figures; `dose20_summary.py` and `p7_balanced_accuracy.py` run the two post-registration revision analyses. |
| `code/scripts/checks/` | Checks that do not import the package. They recompute every stored number of the fine-tuned models from the predictions and redo P1–P7 from the registration text. |
| `code/tests/` | Unit tests (`pytest`). |
| `code/notebooks/` | The Colab and Kaggle notebooks that ran the GPU work (with private repository tokens/URLs replaced by placeholders). |
| `data/interim/twins/` | Twin groups for CIFAR-10 (correlation 0.95) and brain MRI (0.98) on 64×64 thumbnails, mirror images included; each image path maps to its group. For the natural twins, a test image counts as leaked when its group also holds a training image. Each run record lists its own leaked test images. |
| `data/interim/difficulty/` | Per-image difficulty scores that pick the easy and hard planted leaks, one file per dataset and seed. |
| `results/records/finetune/` | 91 registered run records holding 197 fine-tuned models (FT-std, FT-mem), all trained on NVIDIA T4 GPUs, with the run logs. |
| `results/records/dose20/` | 10 post-registration exploratory run records holding 20 FT-std models for the 20% CIFAR-10 hard and easy planted-leak doses, trained on an NVIDIA T4 GPU. |
| `results/records/cheap/` | Run records of the cheap learners (1-NN and a linear probe on frozen DINOv2 embeddings), 10 draws per cell. |
| `results/records/pilot/` | The three-seed fine-tuning pilot that set the number of seeds. |
| `results/tables/` | Every aggregated table. The numbers in the paper come from these files. |
| `figures/final/` | The figures as they appear in the paper. |

Each run record is one JSON file per cell, learner and seed. It stores the config, the test set (`path`, `label`, `group_id` and a `leaked` flag for every test image), the per-image predictions of $f^{+}$ (`plus`), $f^{-}$ (`minus`) and, for the natural twins, the full-data model (`full`), the estimands, the device and the hash of the package that trained it.

## The paper's exhibits

| In the paper | Script | Output |
| --- | --- | --- |
| Fig. 1, the measurement grid | `t40_fig1.py` | `figures/final/fig1.pdf` |
| Fig. 2, the workflow | `fig_workflow.py` (needs `rsvg-convert`) | `figures/final/fig_workflow.pdf` |
| Fig. 3, the check against true inflation | `exhibits.py`, then `t37_fig2.py` | `results/tables/exhibits_cells.csv`, `figures/final/fig2.pdf` |
| Fig. 4, leak benefit against shortcut strength | `exhibits.py`, then `t38_fig3.py` | `figures/final/fig3.pdf` |
| Table II, the brain-MRI case study | `t39_table2.py` | `results/tables/t39_table2.csv` |
| Table III, the registered tests P1–P7 | `t36_primary_tests.py` | `results/tables/t36_primary.csv` |
| Exploratory 20% CIFAR-10 dose (Sec. V-A) | `dose20_summary.py` | `results/tables/dose20_cifar10.csv` |
| Secondary balanced-accuracy P7 check (Sec. V-C) | `p7_balanced_accuracy.py` | `results/tables/p7_balanced_accuracy.csv` |
| The anchor's twin rate (460 of 1,600) | `t18_anchor_twins.py` | `results/tables/t18_anchor_twins.csv`, `t18_flagged_test.csv` |
| Twin search against ciFAIR | `t19_cifair_check.py` | `results/tables/t19_cifair_check.csv` |
| Brain-MRI patient overlap (319 of 321 traceable) | `t21_extra_checks.py` | `results/tables/t21_patient_overlap.csv` |

The figure files are named in the order they were made, so `fig2.pdf` is the paper's Fig. 3 and `fig3.pdf` its Fig. 4.

## Checking the stored results (CPU, no datasets needed)

We used Python 3.13 and the versions pinned in `code/requirements.txt`, which name the CUDA 12.6 builds of PyTorch. The checks below need no GPU; where those builds are not available, install `torch==2.14.1` and `torchvision==0.29.1` without the `+cu126` suffix.

```bash
python3.13 -m venv .venv && . .venv/bin/activate
pip install -r code/requirements.txt

python -m pytest code/tests                                                          # 92 pass; 6 skip without the datasets
python code/scripts/checks/phase7_verify_records.py results/records/finetune .      # ends with PROBLEMS: 0 (91 records, 197 models)
python code/scripts/t36_primary_tests.py results/records/finetune --out /tmp/t36.csv # same as results/tables/t36_primary.csv
python code/scripts/checks/phase7_independent_tests.py results/records/finetune . 2000 0   # P1-P7 without the package
python code/scripts/p7_balanced_accuracy.py                                          # reproduces results/tables/p7_balanced_accuracy.csv
python code/scripts/dose20_summary.py                                                # reproduces results/tables/dose20_cifar10.csv
python code/scripts/exhibits.py --final results/records/cheap results/records/finetune --out /tmp/cells.csv
python code/scripts/t37_fig2.py --cells /tmp/cells.csv --root /tmp/figs              # Fig. 3 again, in /tmp/figs
```

`t36_primary_tests.py`, `p7_balanced_accuracy.py`, `dose20_summary.py` and `exhibits.py` reproduce `results/tables/t36_primary.csv`, `results/tables/p7_balanced_accuracy.csv`, `results/tables/dose20_cifar10.csv` and `results/tables/exhibits_cells.csv` byte for byte. The independent script draws its own bootstrap samples, so its intervals and p-values differ slightly while the seven outcomes stay the same. None of these needs a GPU; in our test the slowest, `exhibits.py`, took about a minute.

## Pre-registration

The seven primary tests (P1–P7) were pre-registered on OSF before the registered fine-tuning runs: https://osf.io/rj3em. The registered package files are unchanged here (`code/src/leakage/`, `results/tables/phase6_designs.json` and `results/tables/t18_flagged_test.csv`).

Every fine-tuning record stores the hash of the package that trained it (`code_hash`, `df1bc887aca8`), and `t36_primary_tests.py` refuses any record whose hash differs from the package it runs with. This prints the hash of the package in this repository:

```bash
python -c "import sys; sys.path.insert(0, 'code/src'); from leakage import runner; print(runner.code_hash())"
```

The cheap-learner and pilot records were made before the registration with earlier versions of the package (each record names its own hash); the registered tests use only the fine-tuning records in `results/records/finetune/`. The 20% CIFAR-10 dose runs in `results/records/dose20/` and the balanced-accuracy P7 check were conducted post-registration during peer-review revision and are clearly marked as exploratory/secondary.

## Rebuilding from the raw data

1. Download the datasets as `data/DATASETS.md` describes, then run `t07_cifar10.py`, `t08_brain_mri.py`, `t09_figshare_pid.py` and `t10_plantvillage.py`.
2. Detector checks: `t12_twin_check.py`, `t18_anchor_twins.py`, `t19_cifair_check.py`, `t20_planted_check.py`, `t21_extra_checks.py`.
3. DINOv2 embeddings on a GPU: `t13_embed.py`, then `t22_embed_items.py` (notebooks `T13_embeddings` and `T22_embed_items`).
4. Cheap learners: `t23_e1_cheap.py`, `t24_e2a_cheap.py`, `t25_e3_cheap.py`, `t27_e2b_cheap.py`.
5. Fine-tuning on a T4: `phase6.py run --share cifar10 --stop-at UNIX_TIME` and `--share brain_plantvillage` (notebook `Phase6_kaggle`), then `phase6.py merge` to combine the two results folders; `Dose20_cifar10_kaggle` runs the 20% CIFAR-10 dose check.
6. Tables and figures: `t36_primary_tests.py`, `exhibits.py --final`, `t37_fig2.py`, `t38_fig3.py`, `t39_table2.py`, `t40_fig1.py`, `fig_workflow.py`, `dose20_summary.py` and `p7_balanced_accuracy.py`.

Each script's opening comment gives its exact command, inputs and outputs.

## Citation

```bibtex
@inproceedings{das2027deduplication,
  author    = {Das, Sudipta and Abdullah, Md and Mohajan, Aritra and Islam, Md Rashedul and Chowdhury, Samir Shahriar},
  title     = {Deduplication Is Not a Leakage Test: Planted-Leak Evidence from Image Classification Benchmarks},
  booktitle = {2027 7th International Conference on Electrical Engineering and Information \& Communication Technology (ICEEICT)},
  year      = {2027}
}
```

## Licence

The code is released under the MIT licence (`LICENSE`). The datasets keep their own licences, listed in `data/DATASETS.md`; the run records and tables contain only file names, labels and predictions, not images.
