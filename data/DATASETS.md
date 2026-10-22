# Datasets (Phase 1, T07–T10)

Where every dataset came from, its licence, and what was counted. The data itself is git-ignored (`data/raw/`, `data/external/`, `data/processed/`); this file and the scripts in `code/scripts/` are how to rebuild it. Count tables are in `results/tables/t07_*` to `t10_*`.

## Licences (licence gate)

| Dataset | Source | Licence as stated by the source | Research use |
| --- | --- | --- | --- |
| CIFAR-10 | [Toronto page](https://www.cs.toronto.edu/~kriz/cifar.html), `cifar-10-python.tar.gz` | No licence stated. The page only asks users to cite Krizhevsky's 2009 tech report. | Yes, by universal practice; cite the tech report. |
| ciFAIR duplicate lists | [cvjena/cifair](https://github.com/cvjena/cifair) `meta/`, commit 4c27642 (27 Jan 2021) | None stated for `meta/`. The repo's only licence file is CC0 1.0, and it sits under `loaders/`. | Yes; cite Barz & Denzler 2020 (J. Imaging 6(6):41). |
| Brain Tumor MRI (Nickparvar) | [Kaggle](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) | CC BY 4.0 (Kaggle API metadata, read 18 Oct 2026) | Yes, with attribution. |
| figshare brain tumour (Cheng et al.) | [figshare 1512427](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427), version 8 | CC BY 4.0 | Yes, with attribution; cite Cheng et al. 2015 and 2016. |
| PlantVillage | [spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset), commit 7f7ecc7 (5 Feb 2026) | CC BY-SA 3.0 (the repo's Hugging Face card); the GitHub repo has no licence file. | Yes. ShareAlike applies if planted variants are ever redistributed. |

## T07 · CIFAR-10 and ciFAIR

- Script: `code/scripts/t07_cifar10.py`.
- Use the original Toronto tarball, not a re-encoded mirror. ciFAIR's `TestID` and `TrainID` index the original pickle batches in order, and a mirror can reorder rows.
- `duplicates_cifar10.csv` has 286 test→train pairs, each from a distinct test image. 249 are Judgment 1 (near-duplicate: same camera shot, different post-processing) and 37 are Judgment 2 (very similar: different content, hard to tell apart). None are Judgment 0 (exact).
- **Why 286 pairs but "3.3%".** Barz & Denzler (Sec. 3.3) count 286 test images with a training duplicate plus 39 test images with a duplicate inside the test set (`duplicates_cifar10_test.csv`): 325 of 10,000 = 3.25%, which the abstract rounds to 3.3%. 17 test images appear in both lists, so 308 distinct test images are flagged.
- **Our twin search at NCC ≥ 0.98** (T17 check, 18 Oct 2026): 33 test images have a training twin. Most of ciFAIR's 286 pairs are re-processed shots below that bar; T19 measures recall per threshold.
- The list is not exhaustive. They used a single annotator, walked pairs in order of CNN-feature distance, and stopped after 20 "Different" pairs in a row.

## T08 · Brain Tumor MRI (Nickparvar)

- Script: `code/scripts/t08_brain_mri.py`. It expects version 1 and version 2 unzipped to `data/raw/brain_mri_kaggle/v1/` and `v2/`.
- Kaggle lists two versions (API metadata):
  - **Version 1**, 24 Sep 2021, "Initial release": 7,023 images, official split 5,712 / 1,311 (per Khan et al. 2026).
  - **Version 2**, 13 Feb 2026: 7,200 images, 5,600 / 1,600 (1,400 / 400 per class). Its notes say "Removed duplicate images", "Balanced classes" and "Eliminated overlap between training and testing sets".
- **Why the anchor says 7,023 but splits 5,600 / 1,600.**
  - Vangala et al.'s Table I gives n_train 5,600 and n_test 1,600, so their experiments used version 2.
  - Their text ("7,023 images") and reference [8] ("Kaggle, 2021", DOI 10.34740/kaggle/dsv/2645886) describe version 1. The DOI's id 2645886 is the 2021 version's id; it appears in the dataset's 2021 thumbnail path.
  - So the image count and citation come from version 1 and the split from version 2.
- Their Table I also reports 0 exact (MD5) test→train copies but 460 near-twins at NCC ≥ 0.98. Version 2's "eliminated overlap" therefore holds for exact copies only.
- Downloaded 18 Oct 2026 with `kagglehub` (`masoudnickparvar/brain-tumor-mri-dataset/versions/1` and `/2`).
- **Counts** (`results/tables/t08_brain_mri_counts.csv`):

| Version | Split | glioma | meningioma | notumor | pituitary | total |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Training | 1,321 | 1,339 | 1,595 | 1,457 | 5,712 |
| 1 | Testing | 300 | 306 | 405 | 300 | 1,311 |
| 2 | Training | 1,400 | 1,400 | 1,400 | 1,400 | 5,600 |
| 2 | Testing | 400 | 400 | 400 | 400 | 1,600 |

- **Byte-identical copies** (MD5, `t08_brain_mri_exact_dups.csv`):
  - Version 1: 103 test files also occur byte for byte in training.
  - Version 2: 0 test files occur in training, matching the anchor's "0 exact".
  - Both versions still contain byte-identical files inside the same split: 384 files in v1 and 340 in v2 sit in groups of copies. So version 2's "removed duplicate images" does not hold even for exact copies within a split.
- **Mirror-image copies** (found at T12): version 2's test set also holds left-right flipped copies of other test images, e.g. `Testing/notumor/Te-no_205.jpg` flipped matches `Te-no_346.jpg` at NCC 1.00, while their plain NCC is 0.87. In a 500-image sample, 63 pairs reach flipped NCC ≥ 0.98 and none of them are plain twins. The anchor's NCC search cannot see these; T21's 8-orientation variant measures them.

## T09 · figshare patient IDs

- Script: `code/scripts/t09_figshare_pid.py`. Output: `data/processed/figshare_pid_map.csv` (file, index, label, class, pid, height, width).
- All four zips match figshare's MD5s.
- **Counts:** 3,064 images from 233 patients, as the README says.
  - By class: meningioma 708 images from 82 patients, glioma 1,426 from 89, pituitary 930 from 62.
  - No patient has slices in two classes.
  - 3,049 images are 512×512 and 15 are 256×256.
- **Official folds** (`cvind.mat`): 542 / 679 / 572 / 628 / 643 images. They are patient-disjoint; no patient appears in two folds (checked at T11).
- **Format traps.** The `.mat` files are MATLAB v7.3 (HDF5).
  - `cjdata.PID` is a uint16 character array (e.g. "100360"), not a number.
  - Images come out of h5py transposed (column-major), so the script applies `.T`, as the anchor's footnote warns.

## T10 · PlantVillage

- Script: `code/scripts/t10_plantvillage.py`. Output: `data/processed/plantvillage_index.csv` (one row per colour image, with segmented file and `group_id` = class:::leaf).
- **Colour vs segmented.**
  - 54,305 colour and 54,306 segmented images in 38 classes. All 54,305 colour images have exactly one segmented match.
  - One segmented file in Grape___Esca_(Black_Measles) has no colour file.
- **Leaf maps.**
  - There are 31 CSVs for 31 classes, which hold **47,822 images**. 42,515 of them carry a leaf id (7,946 distinct leaves); the 31 CSVs have 42,520 rows, and 5 match no image.
  - 5,307 images in leaf-mapped classes have no leaf id. They are mostly Tomato Yellow Leaf Curl Virus (2,619), Tomato Late blight (989), Septoria (771), Tomato healthy (592) and Strawberry Leaf scorch (333).
  - **Rule (T11, 18 Oct 2026): drop them.** The loader keeps only images with a leaf id: 42,515 images, 7,946 leaves, 31 classes. That also leaves out the 7 classes with no leaf map (6,483 images). `load_plantvillage(unmapped="own_group")` keeps all 54,305 with one group per unmapped image.
- **Naming quirks** (handled in the script):
  - `Apple_Frogeye Spot.csv` is the leaf map for Apple___Black_rot.
  - Corn Common rust colour files have no uuid prefix.
  - Target Spot's leaf map writes "Com.G_FL" where the images say "Com.G_TgS_FL".
  - 22 colour images share a (class, source name) key with another image.
- Classes with no leaf map: the 4 Corn classes, Grape healthy, Squash Powdery mildew and Tomato mosaic virus.
- The Hugging Face mirror ships an 80/20 split by leaf_id (43,596 / 10,709). We use the repo's leaf maps directly.
