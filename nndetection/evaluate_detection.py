"""
Evaluate MS lesion detection on a test set (e.g. imagesTs) for the nnDetection model and, optionally,
for the nnU-Net segmentation model, with the same metrics and the same ground truth.

Ground truth: the binary nnU-Net lesion masks (e.g. nnUNet_raw/DatasetXXX/labelsTs), i.e. the same labels
as in the MSJ 2026 paper. Lesions are 3D connected components.

Metrics computed for each case (columns of per_case_metrics.csv):
- Paper metrics, voxel-overlap matching (suffix `_mask`): the prediction is turned into a binary mask and
  evaluation/utils.py (the code used for the MSJ 2026 paper) is called unchanged:
    * a GT lesion is a TP if >= 10% of its voxels are covered by the prediction, else a FN,
    * a predicted component is a FP if it does not touch any GT voxel,
    * ppv_mask, sensitivity_mask, f1_mask with the paper's conventions for empty cases,
    * dice (paper's smoothed Dice).
  For the nnDetection model, the mask is the union of the predicted boxes with score >= --score-threshold
  (so `dice` of the detector is a box-vs-lesion overlap, not a segmentation quality measure).
- Box-level matching (suffix `_box`): GT lesions and predicted objects are compared as bounding boxes
  (nnDetection convention); one-to-one greedy matching by decreasing score with IoU >= --iou-threshold
  (0.1, nnDetection's main criterion). Same empty-case conventions as the paper. For the segmentation
  model, each predicted connected component gives one box.
- Counts: n_gt_lesions, n_pred_lesions, tp/fp/fn for both matchings.

Dataset-level metrics (summary.csv):
- mean ± std over cases of every per-case metric (as reported in the paper),
- pooled (micro-averaged) lesion-level PPV / sensitivity / F1 from the summed TP/FP/FN,
- AP@IoU0.1, COCO-style mAP@IoU0.1:0.5 and FROC score@IoU0.1 computed with nnDetection's evaluator, from
  all scored boxes (no score threshold); requires nnDetection to be importable (skipped otherwise).
- summary_per_contrast.csv if --conversion-dict and --msd-json are given,
- stats_wilcoxon.csv: paired Wilcoxon signed-rank tests between the two models (as in the paper),
- threshold_sweep.csv/png (--threshold-sweep): detector metrics for score thresholds 0.05..0.95. Choose the
  threshold on the validation predictions (consolidated/val_predictions + labelsTr), not on the test set.

Arguments:
    --gt-folder: Folder with the binary GT masks (<case>.nii.gz), e.g. nnUNet_raw/DatasetXXX/labelsTs
    --det-pred-folder: nnDetection predictions (<case>_boxes.pkl), e.g. .../consolidated/test_predictions
    --seg-pred-folder: [optional] nnU-Net predictions (<case>.nii.gz)
    --seg-prob-folder: [optional] nnU-Net probabilities (<case>.npz, from --save_probabilities) used as
        lesion scores for the segmentation model (otherwise all its lesions get a score of 1)
    --score-threshold: Score threshold applied to the nnDetection boxes (default 0.5)
    --iou-threshold: IoU threshold for box matching (default 0.1)
    --connectivity: Connectivity used to define lesions for box matching (default 6, as in the paper)
    --threshold-sweep: Also evaluate the detector over a range of score thresholds
    --conversion-dict: [optional] conversion_dict.json of the nnU-Net dataset (to retrieve original names)
    --msd-json: [optional] MSD dataset json with contrast/site of each image (for per-contrast results)
    -o, --output-folder: Output folder
    -n, --num-workers: Number of parallel workers

Example:
    python evaluate_detection.py --gt-folder nnUNet_raw/Dataset902_msLesionAgnostic/labelsTs \
        --det-pred-folder $det_models/Task902_msLesionAgnostic/RetinaUNetV001_D3V001_3d/consolidated/test_predictions \
        --seg-pred-folder path/to/nnunet_predictions_imagesTs \
        --conversion-dict nnUNet_raw/Dataset902_msLesionAgnostic/conversion_dict.json \
        --msd-json path/to/msd_data.json -o results/detection_eval

Author: Pierre-Louis Benveniste
"""

import argparse
import json
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import SimpleITK as sitk
from scipy import ndimage, stats
from tqdm import tqdm

# Paper metrics: reuse the exact implementation of the MSJ 2026 evaluation (evaluation/utils.py)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "evaluation"))
from utils import dice_score, lesion_f1_score, lesion_ppv, lesion_sensitivity, lesion_wise_tp_fp_fn  # noqa: E402

CONNECTIVITY_TO_RANK = {6: 1, 18: 2, 26: 3}
SWEEP_THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)
PER_CASE_METRICS = ["dice", "f1_mask", "ppv_mask", "sensitivity_mask", "f1_box", "ppv_box", "sensitivity_box",
                    "n_gt_lesions", "n_pred_lesions"]
PLOT_METRICS = ["f1_mask", "ppv_mask", "sensitivity_mask", "f1_box", "ppv_box", "sensitivity_box", "dice"]
NNDET_KEYS = {"AP_IoU_0.10_MaxDet_100": "AP_IoU0.1",
              "mAP_IoU_0.10_0.50_0.05_MaxDet_100": "mAP_IoU0.1-0.5",
              "FROC_score_IoU_0.10": "FROC_score_IoU0.1"}
DET_MODEL, SEG_MODEL = "nnDetection", "nnUNet"


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate lesion detection (nnDetection vs nnU-Net)")
    p.add_argument("--gt-folder", required=True, type=Path, help="Binary GT masks (<case>.nii.gz)")
    p.add_argument("--det-pred-folder", type=Path, default=None, help="nnDetection <case>_boxes.pkl folder")
    p.add_argument("--seg-pred-folder", type=Path, default=None, help="nnU-Net <case>.nii.gz predictions")
    p.add_argument("--seg-prob-folder", type=Path, default=None, help="nnU-Net <case>.npz probabilities")
    p.add_argument("--score-threshold", type=float, default=0.5, help="Score threshold for nnDetection boxes")
    p.add_argument("--iou-threshold", type=float, default=0.1, help="IoU threshold for box matching")
    p.add_argument("--connectivity", type=int, choices=[6, 18, 26], default=6,
                   help="Connectivity defining lesions for box matching (default 6, as in the paper)")
    p.add_argument("--threshold-sweep", action="store_true", help="Evaluate the detector over score thresholds")
    p.add_argument("--conversion-dict", type=Path, default=None, help="nnU-Net conversion_dict.json")
    p.add_argument("--msd-json", type=Path, default=None, help="MSD json with contrast/site of each image")
    p.add_argument("-o", "--output-folder", required=True, type=Path, help="Output folder")
    p.add_argument("-n", "--num-workers", type=int, default=8, help="Number of parallel workers")
    args = p.parse_args()
    if args.det_pred_folder is None and args.seg_pred_folder is None:
        p.error("Provide at least one of --det-pred-folder and --seg-pred-folder")
    return args


# ---------------------------------------------------------------------------------------------------
# Boxes (nnDetection convention: (x1, y1, x2, y2, z1, z2) on the axes of the SimpleITK array,
# with x1 = min - 1 and x2 = max + 1, i.e. the box contains the voxels x1 < i < x2)
# ---------------------------------------------------------------------------------------------------
def mask_to_boxes(mask, connectivity):
    """One box per connected component of a binary mask. Returns boxes [N, 6] and the labeled array."""
    labeled, n = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, CONNECTIVITY_TO_RANK[connectivity]))
    boxes = np.zeros((n, 6), dtype=float)
    for i, sl in enumerate(ndimage.find_objects(labeled)):
        boxes[i] = [sl[0].start - 1, sl[1].start - 1, sl[0].stop, sl[1].stop, sl[2].start - 1, sl[2].stop]
    return boxes, labeled


def rasterize_boxes(boxes, shape):
    """Union of the voxels inside the boxes (same convention as nnDetection's nndet_boxes2nii)."""
    mask = np.zeros(shape, dtype=bool)
    for box in boxes:
        slices = []
        for axis, (lo, hi) in enumerate([(box[0], box[2]), (box[1], box[3]), (box[4], box[5])]):
            start, stop = int(np.floor(lo)) + 1, int(np.ceil(hi))
            if stop <= start:  # degenerate box: keep at least the central voxel
                start = int(np.clip(np.round((lo + hi) / 2), 0, shape[axis] - 1))
                stop = start + 1
            slices.append(slice(max(start, 0), min(stop, shape[axis])))
        mask[tuple(slices)] = True
    return mask


def box_iou_3d(boxes1, boxes2):
    """Pairwise IoU [N, M] (same formula as nndet.core.boxes.box_iou_3d_np)."""
    def volume(b):
        return (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) * (b[:, 5] - b[:, 4])
    lo = np.maximum(boxes1[:, None, [0, 1, 4]], boxes2[None, :, [0, 1, 4]])
    hi = np.minimum(boxes1[:, None, [2, 3, 5]], boxes2[None, :, [2, 3, 5]])
    inter = np.prod(np.clip(hi - lo, 0, None), axis=-1)
    return inter / (volume(boxes1)[:, None] + volume(boxes2)[None, :] - inter)


def match_boxes(pred_boxes, pred_scores, gt_boxes, iou_threshold):
    """Greedy one-to-one matching by decreasing score (COCO style). Returns tp, fp, fn."""
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return 0, len(pred_boxes), len(gt_boxes)
    iou = box_iou_3d(pred_boxes, gt_boxes)
    gt_matched = np.zeros(len(gt_boxes), dtype=bool)
    tp = 0
    for p in np.argsort(-pred_scores, kind="stable"):
        candidates = np.where(~gt_matched & (iou[p] >= iou_threshold), iou[p], -1)
        g = int(np.argmax(candidates))
        if candidates[g] >= 0:
            gt_matched[g] = True
            tp += 1
    return tp, len(pred_boxes) - tp, len(gt_boxes) - tp


def paper_rates(tp, fp, fn, gt_empty, pred_empty):
    """PPV, sensitivity, F1 with the empty-case conventions of evaluation/utils.py."""
    if gt_empty and pred_empty:
        return 1.0, 1.0, 1.0
    if pred_empty:  # GT not empty
        return 0.0, 0.0, 0.0
    if gt_empty:  # prediction not empty (utils.lesion_sensitivity returns 1 in this case)
        return 0.0, 1.0, 0.0
    ppv = tp / (tp + fp) if tp + fp > 0 else 1.0
    sensitivity = tp / (tp + fn) if tp + fn > 0 else 1.0
    f1 = tp / (tp + (fp + fn) / 2) if tp + fp + fn > 0 else 1.0
    return ppv, sensitivity, f1


# ---------------------------------------------------------------------------------------------------
# Per-case evaluation
# ---------------------------------------------------------------------------------------------------
def case_metrics(gt_mask, gt_boxes, pred_mask, pred_boxes, pred_scores, iou_threshold):
    """All per-case metrics for one prediction (binary mask + scored boxes)."""
    gt, pred = gt_mask.astype(np.float32), pred_mask.astype(np.float32)
    tp_m, fp_m, fn_m = lesion_wise_tp_fp_fn(gt, pred, overlap_ratio=0.1)
    tp_b, fp_b, fn_b = match_boxes(pred_boxes, pred_scores, gt_boxes, iou_threshold)
    ppv_b, sens_b, f1_b = paper_rates(tp_b, fp_b, fn_b, len(gt_boxes) == 0, len(pred_boxes) == 0)
    return {
        "dice": float(dice_score(pred, gt)),
        "f1_mask": float(lesion_f1_score(gt, pred)),
        "ppv_mask": float(lesion_ppv(gt, pred)),
        "sensitivity_mask": float(lesion_sensitivity(gt, pred)),
        "tp_mask": tp_m, "fp_mask": fp_m, "fn_mask": fn_m,
        "f1_box": f1_b, "ppv_box": ppv_b, "sensitivity_box": sens_b,
        "tp_box": tp_b, "fp_box": fp_b, "fn_box": fn_b,
        "n_gt_lesions": len(gt_boxes),
        "n_pred_lesions": len(pred_boxes),
    }


def load_mask(path):
    img = sitk.ReadImage(str(path))
    return sitk.GetArrayFromImage(img) > 0


def load_seg_scores(prob_path, labeled, n):
    """Mean lesion probability inside each predicted component (score of the segmentation 'detections')."""
    probs = np.load(prob_path)["probabilities"]
    probs = probs[1] if probs.ndim == 4 else probs
    if probs.shape != labeled.shape:
        if probs.shape[::-1] == labeled.shape:  # NibabelIO stores (x, y, z), SimpleITK arrays are (z, y, x)
            probs = probs.transpose()
        else:
            raise ValueError(f"Probability shape {probs.shape} does not match the prediction {labeled.shape}")
    return np.asarray(ndimage.mean(probs, labels=labeled, index=np.arange(1, n + 1)), dtype=float).reshape(-1)


def evaluate_case(case, gt_path, det_path, seg_path, seg_prob_path, score_threshold, sweep_thresholds,
                  iou_threshold, connectivity):
    """Evaluate one case for every available model. Returns rows, sweep rows and inputs for nnDetection's AP."""
    gt_mask = load_mask(gt_path)
    gt_boxes, _ = mask_to_boxes(gt_mask, connectivity)
    rows, sweep_rows, ap_inputs = [], [], {}

    if det_path is not None:
        with open(det_path, "rb") as f:
            res = pickle.load(f)
        if tuple(res["original_size_of_raw_data"]) != gt_mask.shape:
            raise ValueError(f"{case}: prediction shape {tuple(res['original_size_of_raw_data'])} "
                             f"!= GT shape {gt_mask.shape}")
        boxes = np.asarray(res["pred_boxes"], dtype=float).reshape(-1, 6)
        scores = np.asarray(res["pred_scores"], dtype=float).reshape(-1)
        ap_inputs[DET_MODEL] = (boxes, scores)
        for thr in sorted(set([score_threshold]) | set(sweep_thresholds)):
            keep = scores >= thr
            m = case_metrics(gt_mask, gt_boxes, rasterize_boxes(boxes[keep], gt_mask.shape), boxes[keep],
                             scores[keep], iou_threshold)
            if np.isclose(thr, score_threshold):
                rows.append({"model": DET_MODEL, "case": case, **m})
            if thr in sweep_thresholds:
                sweep_rows.append({"case": case, "score_threshold": thr, **m})

    if seg_path is not None:
        seg_mask = load_mask(seg_path)
        if seg_mask.shape != gt_mask.shape:
            raise ValueError(f"{case}: segmentation shape {seg_mask.shape} != GT shape {gt_mask.shape}")
        seg_boxes, labeled = mask_to_boxes(seg_mask, connectivity)
        if seg_prob_path is not None:
            seg_scores = load_seg_scores(seg_prob_path, labeled, len(seg_boxes))
        else:
            seg_scores = np.ones(len(seg_boxes))
        ap_inputs[SEG_MODEL] = (seg_boxes, seg_scores)
        rows.append({"model": SEG_MODEL, "case": case,
                     **case_metrics(gt_mask, gt_boxes, seg_mask, seg_boxes, seg_scores, iou_threshold)})

    return rows, sweep_rows, ap_inputs, gt_boxes


# ---------------------------------------------------------------------------------------------------
# Dataset-level metrics
# ---------------------------------------------------------------------------------------------------
def pooled_rates(df):
    """Micro-averaged lesion-level metrics from TP/FP/FN summed over the cases."""
    out = {}
    for kind in ("mask", "box"):
        tp, fp, fn = (df[f"{k}_{kind}"].sum() for k in ("tp", "fp", "fn"))
        out[f"pooled_ppv_{kind}"] = tp / (tp + fp) if tp + fp > 0 else np.nan
        out[f"pooled_sensitivity_{kind}"] = tp / (tp + fn) if tp + fn > 0 else np.nan
        out[f"pooled_f1_{kind}"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else np.nan
        out[f"fp_per_case_{kind}"] = fp / len(df)
    return out


def nndet_box_metrics(ap_inputs, gt_boxes, save_dir):
    """AP / mAP / FROC with nnDetection's BoxEvaluator (identical to nndet_eval). None if nndet is missing."""
    try:
        from nndet.evaluator.det import BoxEvaluator
    except ImportError as e:
        print(f"WARNING: nnDetection cannot be imported ({e}): AP/FROC are not computed")
        return None
    save_dir.mkdir(parents=True, exist_ok=True)
    evaluator = BoxEvaluator.create(classes=["lesion"], fast=False, verbose=False, save_dir=save_dir)
    for case, (boxes, scores) in ap_inputs.items():
        evaluator.run_online_evaluation(
            pred_boxes=[boxes], pred_classes=[np.zeros(len(boxes), dtype=int)], pred_scores=[scores],
            gt_boxes=[gt_boxes[case]], gt_classes=[np.zeros(len(gt_boxes[case]), dtype=int)])
    scores, _ = evaluator.finish_online_evaluation()
    scores = {k: float(v) for k, v in scores.items()}
    with open(save_dir / "results_boxes.json", "w") as f:
        json.dump(scores, f, indent=2)
    return scores


def summarize(df, group_cols):
    """mean ± std of the per-case metrics + pooled metrics, per group."""
    rows = []
    for keys, sub in df.groupby(group_cols, sort=True):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        row["n_cases"] = len(sub)
        for m in PER_CASE_METRICS:
            row[f"{m}_mean"] = sub[m].mean()
            row[f"{m}_std"] = sub[m].std()
        row.update(pooled_rates(sub))
        rows.append(row)
    return pd.DataFrame(rows)


def wilcoxon_tests(df):
    """Paired Wilcoxon signed-rank test between the two models on each per-case metric."""
    wide = df.pivot(index="case", columns="model", values=PLOT_METRICS)
    rows = []
    for m in PLOT_METRICS:
        x, y = wide[(m, DET_MODEL)], wide[(m, SEG_MODEL)]
        try:
            stat, pval = stats.wilcoxon(x, y)
        except ValueError:  # all differences are zero
            stat, pval = np.nan, 1.0
        rows.append({"metric": m, f"{DET_MODEL}_mean": x.mean(), f"{SEG_MODEL}_mean": y.mean(),
                     "wilcoxon_stat": stat, "p_value": pval})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------
# Metadata (original image name, contrast, site)
# ---------------------------------------------------------------------------------------------------
def load_metadata(cases, images_folder_name, conversion_dict_path, msd_json_path):
    meta = pd.DataFrame({"case": cases, "original_image": None, "contrast": None, "site": None})
    if conversion_dict_path is None:
        return meta
    with open(conversion_dict_path, "r") as f:
        conversion_dict = json.load(f)
    # Match on folder + filename: imagesTr and imagesTs share filenames (both counters start at 001)
    lookup = {Path(v).parts[-2:]: k for k, v in conversion_dict.items()}
    meta["original_image"] = [lookup.get((images_folder_name, f"{c}_0000.nii.gz")) for c in cases]

    if msd_json_path is not None:
        with open(msd_json_path, "r") as f:
            msd = json.load(f)
        entries = {}
        for value in msd.values():
            if isinstance(value, list):
                for item in value:
                    if isinstance(item, dict) and "image" in item:
                        entries[item["image"]] = item
        meta["contrast"] = [entries.get(img, {}).get("contrast") for img in meta["original_image"]]
        meta["site"] = [entries.get(img, {}).get("site") for img in meta["original_image"]]
        meta["contrast"] = meta["contrast"].replace("MEGRE", "T2star")  # as in plot_performance.py
    n_missing = meta["original_image"].isna().sum()
    if n_missing:
        print(f"WARNING: {n_missing} cases not found in {conversion_dict_path}")
    return meta


# ---------------------------------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------------------------------
def plot_metrics(df, out_dir, by=None):
    metrics = [m for m in PLOT_METRICS if df[m].notna().any()]
    fig, axes = plt.subplots(len(metrics), 1, figsize=(max(8, 1.6 * df[by].nunique() if by else 8),
                                                       3.2 * len(metrics)), squeeze=False)
    for ax, m in zip(axes[:, 0], metrics):
        if by is None:
            sns.boxplot(data=df, x="model", y=m, ax=ax, showmeans=True)
        else:
            counts = df.groupby(by)["case"].nunique()
            data = df.assign(**{by: df[by].map(lambda v: f"{v} (n={counts[v]})")})
            sns.boxplot(data=data.sort_values(by), x=by, y=m, hue="model", ax=ax, showmeans=True)
            ax.tick_params(axis="x", rotation=30)
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    name = f"metrics_per_{by}.png" if by else "metrics.png"
    fig.savefig(out_dir / name, dpi=150)
    plt.close(fig)


def plot_sweep(sweep_summary, score_threshold, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, kind in zip(axes, ("mask", "box")):
        for m in ("f1", "ppv", "sensitivity"):
            ax.plot(sweep_summary["score_threshold"], sweep_summary[f"{m}_{kind}_mean"], marker="o", label=f"{m} (mean)")
        ax.plot(sweep_summary["score_threshold"], sweep_summary[f"pooled_f1_{kind}"], "k--", label="pooled F1")
        ax.axvline(score_threshold, color="grey", alpha=0.5)
        ax.set_title(f"{kind}-based matching")
        ax.set_xlabel("nnDetection score threshold")
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "threshold_sweep.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------
def main():
    args = parse_args()
    out_dir = args.output_folder
    out_dir.mkdir(parents=True, exist_ok=True)

    # Cases = GT masks (labels*.nii.gz); nnDetection may also write <case>.json files next to them
    gt_paths = {p.name[:-len(".nii.gz")]: p for p in sorted(args.gt_folder.glob("*.nii.gz"))}
    if not gt_paths:
        raise FileNotFoundError(f"No GT mask in {args.gt_folder}")

    def pred_path(folder, suffix, case):
        if folder is None:
            return None
        path = folder / f"{case}{suffix}"
        if not path.exists():
            raise FileNotFoundError(f"Missing prediction {path}")
        return path

    sweep_thresholds = list(SWEEP_THRESHOLDS) if (args.threshold_sweep and args.det_pred_folder) else []
    rows, sweep_rows, ap_inputs, gt_boxes = [], [], {DET_MODEL: {}, SEG_MODEL: {}}, {}
    with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
        futures = {
            pool.submit(evaluate_case, case, gt_path,
                        pred_path(args.det_pred_folder, "_boxes.pkl", case),
                        pred_path(args.seg_pred_folder, ".nii.gz", case),
                        pred_path(args.seg_prob_folder, ".npz", case),
                        args.score_threshold, sweep_thresholds, args.iou_threshold, args.connectivity): case
            for case, gt_path in gt_paths.items()
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Evaluating"):
            case = futures[future]
            case_rows, case_sweep, case_ap, case_gt_boxes = future.result()
            rows += case_rows
            sweep_rows += case_sweep
            gt_boxes[case] = case_gt_boxes
            for model, value in case_ap.items():
                ap_inputs[model][case] = value

    # Per-case table with metadata
    meta = load_metadata(list(gt_paths), args.gt_folder.name.replace("labels", "images"),
                         args.conversion_dict, args.msd_json)
    df = pd.DataFrame(rows).merge(meta, on="case", how="left").sort_values(["model", "case"])
    df.to_csv(out_dir / "per_case_metrics.csv", index=False)

    # Summary (+ nnDetection AP/FROC)
    summary = summarize(df, ["model"])
    for model in summary["model"]:
        scores = nndet_box_metrics(ap_inputs[model], gt_boxes, out_dir / f"nndet_metrics_{model}")
        if scores is not None:
            for key, name in NNDET_KEYS.items():
                summary.loc[summary["model"] == model, name] = scores.get(key, np.nan)
    summary.insert(1, "score_threshold", [args.score_threshold if m == DET_MODEL else np.nan for m in summary["model"]])
    summary.to_csv(out_dir / "summary.csv", index=False)

    if df["contrast"].notna().any():
        summarize(df.dropna(subset=["contrast"]), ["model", "contrast"]).to_csv(
            out_dir / "summary_per_contrast.csv", index=False)
        plot_metrics(df.dropna(subset=["contrast"]), out_dir, by="contrast")
    if df["site"].notna().any():
        summarize(df.dropna(subset=["site"]), ["model", "site"]).to_csv(out_dir / "summary_per_site.csv", index=False)
    plot_metrics(df, out_dir)

    if df["model"].nunique() == 2:
        wilcoxon_tests(df).to_csv(out_dir / "stats_wilcoxon.csv", index=False)

    if sweep_rows:
        sweep_df = pd.DataFrame(sweep_rows)
        sweep_summary = summarize(sweep_df, ["score_threshold"])
        sweep_summary.to_csv(out_dir / "threshold_sweep.csv", index=False)
        plot_sweep(sweep_summary, args.score_threshold, out_dir)
        for kind in ("mask", "box"):
            best = sweep_summary.loc[sweep_summary[f"f1_{kind}_mean"].idxmax()]
            print(f"Best score threshold for mean F1 ({kind}): {best['score_threshold']:.2f} "
                  f"(F1 = {best[f'f1_{kind}_mean']:.3f})")

    # Print the main results
    pd.set_option("display.width", 200)
    cols = ["model", "n_cases", "f1_mask_mean", "ppv_mask_mean", "sensitivity_mask_mean", "f1_box_mean",
            "ppv_box_mean", "sensitivity_box_mean", "dice_mean", "pooled_f1_box", "fp_per_case_box"]
    cols += [c for c in NNDET_KEYS.values() if c in summary.columns]
    print("\n" + summary[cols].round(3).to_string(index=False))
    print(f"\nResults saved in {out_dir}")


if __name__ == "__main__":
    main()
