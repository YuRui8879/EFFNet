# EFFNet: Efficient Feature Fusion Network for LVH Identification from 12-Lead ECG

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE) [![Python](https://img.shields.io/badge/Python-3.8%2B-brightgreen?logo=python&logoColor=white)](https://www.python.org/) [![Framework](https://img.shields.io/badge/Framework-PyTorch-orange)](https://pytorch.org/)

## News

- **2026-03-12**: The codebase has been updated and the end-to-end workflow is now available.

---

## Overview

**Background.** Left ventricular hypertrophy (LVH) is a common cardiovascular disorder, yet detection from electrocardiogram (ECG) signals remains challenging due to the low sensitivity of conventional criteria.

**Objective.** We explore a new deep learning method for effective LVH identification based on **12-lead ECG** signals.

**Method.** We propose **EFFNet**, an ECG-based efficient feature fusion network for LVH classification. EFFNet incorporates:
- A **CNN backbone** to extract ECG morphological features
- **Algorithm-derived amplitude features** (handcrafted / rule-based features)
- A **novel feature fusion module**
- A **Mixture-of-Experts (MoE)** module for enhanced representation learning

**Validation.**
- **UK Biobank** (n = 38,289), **CMR** measurement as reference standard, **5-fold cross-validation**
- External cohort **Qinghai database** (n = 142,777), **echocardiography** as standard

**Association analysis.** In both cohorts, we assessed associations between EFFNet-predicted LVH and rhythm abnormalities.
<br></br>

![overall](assert/Figure%201.png)

## Key Results

- **UK Biobank (5-fold CV)**: mean **AUC = 0.933**, outperforming conventional ECG criteria and baseline deep learning methods.
- **External Qinghai cohort**: **AUC = 0.654**.
- **Clinical association**: EFFNet-predicted LVH was associated with **atrial fibrillation**, **ventricular premature beats**, and **atrial premature beats**.

<br></br>
![roc](assert/Figure%20VI.png)

## Citation

If you find this work useful, please cite:

```bibtex
@article{yu2026effnet,
  title   = {EFFNet: Efficient feature fusion network for left ventricular hypertrophy identification based on 12-lead electrocardiogram signals},
  author  = {Yu, Rui and Jia, Lei and Pu, Yu and Zhou, Zhuhuang and Lin, Lan and Gao, Xiaofeng and Bin, Guangyu},
  journal = {Heart Rhythm},
  publisher = {Elsevier},
  year    = {2026},
  issn    = {1547-5271},
  doi     = {10.1016/j.hrthm.2026.02.046},
  url     = {https://doi.org/10.1016/j.hrthm.2026.02.046}
}
```

---

## Quickstart

#### Environment Setup (Run First)

```bash
pip install -r requirements.txt
```

#### Data Preparation

1. **[Required] Download UK Biobank ECG Data**

   Apply and download the required UK Biobank data through AMS: https://www.ukbiobank.ac.uk/enable-your-research/apply-for-access  
   Place downloaded ECG XML files into one directory (for example, `xml_data`).

2. **Extract Median Waveforms to `.med`**

```bash
python scripts/extract_wfdb_from_xml.py --xml_path path/to/xml_dir --output-dir median_out
```

Parameter description:

- `--xml_path` (required): directory containing XML files.
- `--output-dir` (optional, default: `median_out`): output directory for `.med` files.
- `--recursive` (optional): recursively scan XML files in subdirectories.
- `--write-info` (optional): write an additional `.txt` metadata file for each record.

3. **Extract Features to `.txt`**

We provide a Python implementation based on **ECGdeli**, which can directly generate feature `.txt` files.

On top of this Python workflow, we developed an enhanced internal binary and use it in downstream projects. This binary file can calculate the amplitude and duration of split waves such as P-waves, R-waves, S-waves, and T-waves. In the Python implementation, these features are all set to 0. The binary is **not** released in this repository.

Why the binary is not open-sourced:

- The binary contains institution-specific calibration/validation parameters used in our clinical data pipeline, which are covered by internal governance and collaboration agreements.

Usage (Python implementation):

```bash
python pyECGdeli/build_features.py --input-dir xml_data --output-dir feature_out
```

This command reads XML files from `xml_data` and generates one `<record>.txt` feature file per record in `feature_out`.

>:bulb: **Result consistency note**
>
> The current Python implementation and the internal binary implementation are different, so final feature values and downstream results may differ.

4. **Build `label.csv`** (columns: `subject_id,label,gender`)

```bash
python scripts/build_label.py --info_path info_csv --median_path median_out --output-csv label.csv
```

Parameter description:

- `--info_path` (required): directory containing `31.csv`, `12144.csv`, `21002.csv`, `24105.csv`.
- `--median_path` (required): directory containing `.med` files.
- `--output-csv` (optional, default: `median_label_class2.csv`): output CSV path.

**Notes**:

- For each info CSV, only the first data column after `eid` is used.
- Matching uses `eid` only; suffixes like `_20205_2_0` are ignored.
- Label rule uses Du Bois BSA: female (`gender=0`) `LVM/BSA > 55` => `1`, male (`gender=1`) `LVM/BSA > 72` => `1`.
- `height` and `weight` are used for BSA calculation only; they are not written to output CSV.

>:bulb: **Data Access**
> 
> The data that support the findings of this study are available from the UK Biobank (https://www.ukbiobank.ac.uk/). However, access to the UK Biobank data is restricted and requires approval through an application process. Researchers can apply for access through the UK Biobank Access Management System (AMS).
> 
> The Qinghai cohort contains protected patient information and cannot be shared publicly.

#### Split Dataset for 5-Fold Cross-Validation

```bash
python scripts/split_cv_folds.py --label_path label.csv --output_dir cv_folds --n_folds 5 --seed 42
```

Parameter description:

- `--label_path` (required): input label CSV path (must contain `subject_id`).
- `--output_dir` (optional, default: `cv_folds`): output directory for fold subject_id lists.
- `--n_folds` (optional, default: `5`): number of folds.
- `--seed` (optional, default: `42`): random seed for reproducible split.

Output files:

- `fold1_subject_idlist.txt`
- `fold2_subject_idlist.txt`
- `fold3_subject_idlist.txt`
- `fold4_subject_idlist.txt`
- `fold5_subject_idlist.txt`

#### Train

```bash
python train.py --label-path label.csv --median-path median_out --feature-path feature_out --fold-dir cv_folds --output-dir runs --epochs 50 --learning-rate 1e-4 --train-batch-size 64 --valid-batch-size 64 --train-rate 0.8 --valid-rate 0.1 --t-max 20 --patience 5 --device cuda
```

Parameter description:

- `--label-path` (required): label CSV path, must include `subject_id,label,gender`.
- `--median-path` (required): directory containing `<subject_id>.med`.
- `--feature-path` (required): directory containing `<subject_id>.txt`.
- `--fold-dir` (required): directory of `fold*_subject_idlist.txt` generated by `scripts/split_cv_folds.py`.
- `--output-dir` (optional, default: `runs`): output directory for checkpoints and logs.
- `--epochs` (optional, default: `50`): max training epochs per fold.
- `--learning-rate` (optional, default: `1e-4`): Adam learning rate.
- `--train-batch-size` (optional, default: `64`): train batch size.
- `--valid-batch-size` (optional, default: `64`): validation batch size.
- `--train-rate` (optional, default: `0.8`): train split ratio in non-test data of each fold.
- `--valid-rate` (optional, default: `0.1`): validation split ratio in non-test data of each fold.
- `--t-max` (optional, default: `20`): `CosineAnnealingLR` parameter `T_max`.
- `--patience` (optional, default: `5`): early stopping patience.
- `--random-shift-interval` (optional, default: `50`): random shift augmentation range.
- `--seed` (optional, default: `42`): random seed.
- `--num-workers` (optional, default: `0`): DataLoader workers.
- `--device` (optional, default: `cuda`): device string.
- `--dry-run` (optional): only check data/fold split and print summary, do not train.

This script is standalone and does not depend on `code/` or `project.json`.

Required `label.csv` columns:

- `subject_id`
- `label`
- `gender`

`subject_id` should match file stems in `median_out` and `feature_out` directly (no `ukbiobank:` prefix required).

Model/data pipeline:

- Model: `EFFNet`
- Preprocess: `RemoveOutline -> ZScore -> ToFloat`
- Data enhancement: `RandomShift(interval=50)`
- Loss/optimizer: `MaskLoss` + `Adam`
- LR scheduler: `CosineAnnealingLR`

Notes:

- The script directly matches each `subject_id` to `<subject_id>.med` and `<subject_id>.txt`.
- `--fold-dir` is required. You must run `scripts/split_cv_folds.py` first to generate `fold*_subject_idlist.txt`.
- Train script only performs training/validation and saves checkpoints:
  - `runs/fold_0_best_model.pth`, `runs/fold_1_best_model.pth`, ...
  - `runs/fold_*_history.json`
  - `runs/summary.json`

#### Test (Predict Only)

```bash
python test.py --label-path label.csv --median-path median_out --feature-path feature_out --fold-dir cv_folds --model-dir runs --output-csv predictions.csv --device cuda
```

Parameter description:

- `--label-path` (required): label CSV path, used for subject and gender lookup.
- `--median-path` (required): directory containing `<subject_id>.med`.
- `--feature-path` (required): directory containing `<subject_id>.txt`.
- `--fold-dir` (required): directory of `fold*_subject_idlist.txt`.
- `--model-dir` (required): directory containing `fold_{i}_best_model.pth`.
- `--output-csv` (optional, default: `predictions.csv`): prediction output CSV path.
- `--batch-size` (optional, default: `128`): inference batch size.
- `--num-workers` (optional, default: `0`): DataLoader workers.
- `--device` (optional, default: `cuda`): device string.

- Output is one-row-per-subject CSV (`predictions.csv`) with columns:
  - `subject_id`
  - `fold`
  - `pred_label`
  - `pred_prob`

#### Evaluate

```bash
python evaluate.py --prediction-csv predictions.csv --label-path label.csv --output-json metrics.json
```

- `evaluate.py` computes metrics from prediction CSV and label CSV.

Parameter description:

- `--prediction-csv` (required): prediction CSV generated by `test.py`.
- `--label-path` (required): label CSV path with `subject_id,label`.
- `--output-json` (optional): path to save metrics JSON.
- `--threshold` (optional, default: `0.5`): used only when `pred_label` is absent and labels are derived from `pred_prob`.
