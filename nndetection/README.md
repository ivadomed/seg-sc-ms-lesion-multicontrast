# MS lesion detection with nnDetection

This folder contains the code to train an [nnDetection](https://github.com/MIC-DKFZ/nnDetection) model
(Retina U-Net) for spinal cord MS lesion **detection**, on the same data as the nnU-Net segmentation model of
the MSJ 2026 paper, and to compare both models on the `imagesTs` set with the paper's lesion-wise metrics.

| File | Purpose |
|---|---|
| `convert_nnunet_to_nndet.py` | nnU-Net dataset (`DatasetXXX`, binary masks) → nnDetection task (`TaskXXX`, lesion instances) |
| `preprocess_and_train.sh` | conversion → `nndet_prep` → 5 folds `nndet_train --sweep` → `nndet_consolidate` → `nndet_predict` on `imagesTs` |
| `evaluate_detection.py` | Detection metrics on a test set for nnDetection and (optionally) nnU-Net predictions |

## 1. Installation

Install nnDetection from `../../nnDetection` following its README (it compiles CUDA code: the CUDA versions of
PyTorch and of the system must match; check with `nndet_env`). `SimpleITK`, `scipy`, `pandas`, `seaborn` and
`matplotlib` are needed by the scripts here (all are nnDetection dependencies except `seaborn`).

nnDetection splits names on `.`: avoid dots in `det_data`, `det_models` and dataset paths.

## 2. Data conversion

```bash
python convert_nnunet_to_nndet.py -i nnUNet_raw/Dataset902_msLesionAgnostic -o $det_data \
    --nnunet-splits nnUNet_preprocessed/Dataset902_msLesionAgnostic/splits_final.json
```

- Images are copied unchanged (same case names as nnU-Net, e.g. `msLesionAgnostic_001`), so predictions of the two
  frameworks can be matched case by case. Use the nnU-Net dataset the segmentation model was trained on.
- Each label is split into lesions by 3D connected components. The default **6-connectivity** is the lesion
  definition of the paper's evaluation (`scipy.ndimage.label` in `evaluation/utils.py`); nnDetection's own
  `nndet_seg2det` uses 26-connectivity (`--connectivity 26`). All lesions are kept by default (`--min-vol 0`).
- `--nnunet-splits` writes nnDetection's `preprocessed/splits_final.pkl` so that both models use the **same 5 folds**.
  Without it, nnDetection creates its own random 5-fold split.
- nnDetection requires image and label headers to match almost exactly. Labels whose header differs only
  slightly from their image (direction cosines within `--direction-tol`, default 1e-2; origin within half a voxel)
  are written with the image geometry, voxels unchanged; the differences are listed in `conversion_summary.csv`.
  Larger differences are errors: failed cases are listed in `conversion_errors.txt`, leave no output, and
  `dataset.json`/splits are only written once every case succeeds.
- `imagesExternalTs`, if present, is not converted (nnDetection only predicts `imagesTs`).

## 3. Preprocessing, training, inference

Edit the paths at the top of `preprocess_and_train.sh`, then either run everything:

```bash
bash preprocess_and_train.sh all
```

or stage by stage (e.g. one GPU per fold):

```bash
bash preprocess_and_train.sh convert
bash preprocess_and_train.sh prep             # needs a GPU (live VRAM estimation during planning)
bash preprocess_and_train.sh copy_local       # optional: copy preprocessed data to det_data_train (local disk)
bash preprocess_and_train.sh train 0 0        # fold 0 on GPU 0; repeat for folds 1-4
bash preprocess_and_train.sh consolidate      # collect folds + sweep of the box post-processing parameters
bash preprocess_and_train.sh predict          # 5-fold ensemble on imagesTs + nndet_eval --test
```

If `det_data` is on a network disk (NFS), training is I/O-bound: the GPUs sit at 0% while the data loaders
wait on reads (processes in state `D` in `top`, high `wa`). Set `det_data_train` in the script to a folder on
a local disk and run `copy_local` once: the `train` stage then reads from that copy (only `dataset.json` and
`preprocessed/` without the `imagesTr/*.npz` image archives; the `labelsTr/*_boxes_gt.npz` files are copied, the sweep needs them). Consolidation and prediction keep using `det_data`.

Outputs (in `$det_models/Task902_msLesionAgnostic/RetinaUNetV001_D3V001_3d/consolidated/`):
- `test_predictions/<case>_boxes.pkl`: boxes, scores and labels in the original image voxel space,
- `val_predictions/`: out-of-fold predictions of the 5 folds on `imagesTr` (for choosing the score threshold),
- `test_results/results_boxes.json`: nnDetection's own metrics (AP@IoU0.1, FROC, ...).

To visualise boxes: `nndet_boxes2nii 902 RetinaUNetV001_D3V001_3d -f -1 --test --threshold 0.5`.

## 4. Evaluation

Results are written outside the code repository, in `202612_detection/results/` (layout and index in its
`README.md`; `reorganize_outputs.sh` moved the earlier outputs there):

```bash
RESULTS=/data/users/pierrelouis/ms-lesion-agnostic/202612_detection/results
```

**Step 1 — choose the score threshold on the validation predictions** (never on the test set):

```bash
python evaluate_detection.py --gt-folder nnUNet_raw/Dataset902_msLesionAgnostic/labelsTr \
    --det-pred-folder $MODEL/consolidated/val_predictions --threshold-sweep -o $RESULTS/evaluation/val
```

The best threshold for mean F1 is printed and `threshold_sweep.csv/png` are saved.

**Step 2 — compare both models on imagesTs**:

```bash
python evaluate_detection.py --gt-folder nnUNet_raw/Dataset902_msLesionAgnostic/labelsTs \
    --det-pred-folder $MODEL/consolidated/test_predictions --score-threshold <threshold from step 1> \
    --seg-pred-folder path/to/nnunet_predictions_imagesTs \
    --conversion-dict nnUNet_raw/Dataset902_msLesionAgnostic/conversion_dict.json \
    --msd-json path/to/msd_dataset.json -o $RESULTS/evaluation/test
```

Optional: `--seg-prob-folder` (nnU-Net `.npz` from `--save_probabilities`) gives each segmented lesion a score
(mean probability), which makes AP/FROC of the segmentation model meaningful (otherwise every lesion has score 1).

### Metrics

The ground truth is always the binary nnU-Net mask (as in the paper); lesions are connected components.

| Metric | Definition |
|---|---|
| `f1_mask`, `ppv_mask`, `sensitivity_mask` | **Paper metrics**, computed with `evaluation/utils.py` unchanged: a GT lesion is detected if ≥10% of its voxels are covered by the prediction; a predicted component is a FP if it touches no GT voxel. For nnDetection the prediction is the union of the boxes with score ≥ threshold. |
| `dice` | Paper's (smoothed) Dice. For nnDetection it is the overlap of the box union with the lesions, **not** a segmentation quality measure. |
| `f1_box`, `ppv_box`, `sensitivity_box` | Box-level, one-to-one greedy matching by decreasing score with 3D IoU ≥ 0.1 (nnDetection's criterion). Segmentation predictions give one box per connected component. Same empty-case conventions as the paper. |
| `pooled_*`, `fp_per_case_*` | Lesion-level metrics from TP/FP/FN summed over all cases (micro average). |
| `AP_IoU0.1`, `mAP_IoU0.1-0.5`, `FROC_score_IoU0.1` | Computed with nnDetection's `BoxEvaluator` (identical to `nndet_eval`) from all scored boxes. Requires `nndet` to be importable; skipped otherwise. |

The two matchings can differ: e.g. a segmented component merging two GT lesions counts 2 TP with the voxel
criterion but 1 TP + 1 FN with one-to-one box matching.

Output files: `per_case_metrics.csv`, `summary.csv` (mean ± std per model, pooled metrics, AP/FROC),
`summary_per_contrast.csv` / `summary_per_site.csv` and `metrics_per_contrast.png` (with `--conversion-dict` and
`--msd-json`), `metrics.png`, `stats_wilcoxon.csv` (paired Wilcoxon tests between models, as in the paper),
`nndet_metrics_<model>/` (nnDetection metric JSON and FROC plots), `threshold_sweep.*` (with `--threshold-sweep`).

## 5. Visual QC, inference speed and report

These scripts need `SimpleITK`, `pandas`, `matplotlib` and `scipy` (the nnDetection environment has them).

**Visual QC** on random test images: image, GT, nnU-Net and nnDetection boxes, on a sagittal view with every lesion
projected, a sagittal slice and a zoomed axial slice through the largest lesion (`--stratify` picks at least one image
per contrast):

```bash
python qc_comparison.py --images-folder nnUNet_raw/Dataset902_msLesionAgnostic/imagesTs \
    --gt-folder nnUNet_raw/Dataset902_msLesionAgnostic/labelsTs \
    --det-pred-folder $MODEL/consolidated/test_predictions --seg-pred-folder path/to/nnunet_predictions_imagesTs \
    --score-threshold 0.7 --per-case-csv $RESULTS/evaluation/test/per_case_metrics.csv -n 30 --stratify -o $RESULTS/qc
```

**Inference speed**: both models with the setting of the test results (5-fold ensemble + TTA), on the same 20 test
images, on GPU then on CPU, with their own command-line tools (preprocessing and export included). Set the paths at
the top of the script, then run it when nothing else uses the machine:

```bash
screen -S speed
bash run_speed_benchmark.sh 2>&1 | tee $RESULTS/speed/speed_benchmark.log
```

Results: `$RESULTS/speed/speed_results.csv` (one row per device × model). On CPU, nnDetection gets
`-o inference_kwargs.device=cpu` (it has no device flag).

**HTML report** (self-contained, figures embedded; the QC and speed sections are filled when their folders are given):

```bash
python generate_report.py --results-folder $RESULTS/evaluation --model-dir $MODEL \
    --qc-folder $RESULTS/qc --speed-folder $RESULTS/speed -o $RESULTS/report.html
```
