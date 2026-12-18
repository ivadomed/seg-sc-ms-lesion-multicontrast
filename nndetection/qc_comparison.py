"""
Visual QC comparison of nnDetection (boxes) and nnU-Net (segmentation) on randomly selected test cases.

For each selected case, one PNG is saved with 4 columns:
    image | ground truth | nnU-Net segmentation | nnDetection boxes (score >= threshold)
and 2 rows:
    sagittal slice and axial slice (zoomed) through the "focus" lesion: the largest GT lesion, or, for cases
    without lesion, the largest predicted lesion (nnU-Net or nnDetection), or the image centre.

Colours: GT = green, nnU-Net = red, nnDetection boxes = cyan when matched to a GT lesion (3D IoU >= 0.1,
one-to-one, as in evaluate_detection.py) and orange otherwise (false positive). The GT contour is drawn on
the prediction panels for reference. Boxes are drawn on a slice only if the slice crosses the box.

All volumes are reoriented to LPS (permutation/flip only, no resampling) for display.

Usage:
    python qc_comparison.py --images-folder nnUNet_raw/Dataset902_msLesionAgnostic/imagesTs \
        --gt-folder nnUNet_raw/Dataset902_msLesionAgnostic/labelsTs \
        --det-pred-folder $det_models/Task902_msLesionAgnostic/RetinaUNetV001_D3V001_3d/consolidated/test_predictions \
        --seg-pred-folder path/to/nnunet_predictions_imagesTs --score-threshold 0.7 \
        --per-case-csv results/test/per_case_metrics.csv -n 30 -o results/qc

Outputs: <case>.png for each case, qc_cases.csv (selected cases with their metrics).

Author: Pierre-Louis Benveniste
"""

import argparse
import pickle
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage

from evaluate_detection import box_iou_3d, mask_to_boxes

GT_COLOR, SEG_COLOR, TP_COLOR, FP_COLOR = "#2ca02c", "#d62728", "#17becf", "#ff7f0e"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images-folder", required=True, type=Path, help="Images (<case>_0000.nii.gz)")
    p.add_argument("--gt-folder", required=True, type=Path, help="Binary GT masks (<case>.nii.gz)")
    p.add_argument("--det-pred-folder", required=True, type=Path, help="nnDetection <case>_boxes.pkl folder")
    p.add_argument("--seg-pred-folder", required=True, type=Path, help="nnU-Net <case>.nii.gz predictions")
    p.add_argument("--score-threshold", type=float, default=0.7, help="Score threshold for nnDetection boxes")
    p.add_argument("--iou-threshold", type=float, default=0.1, help="IoU threshold for box matching")
    p.add_argument("--connectivity", type=int, choices=[6, 18, 26], default=26, help="Lesion connectivity")
    p.add_argument("--per-case-csv", type=Path, default=None,
                   help="per_case_metrics.csv from evaluate_detection.py (adds metrics, contrast and site to titles)")
    p.add_argument("-n", "--n-cases", type=int, default=30, help="Number of random cases")
    p.add_argument("--stratify", action="store_true",
                   help="Pick at least one case per contrast (needs --per-case-csv with a contrast column)")
    p.add_argument("--cases", nargs="+", default=None, help="Explicit case IDs (overrides the random selection)")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    p.add_argument("--zoom-mm", type=float, default=80.0, help="Width of the zoomed axial view (mm)")
    p.add_argument("-o", "--output-folder", required=True, type=Path)
    return p.parse_args()


# ---------------------------------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------------------------------
def to_lps(img):
    return sitk.DICOMOrient(img, "LPS")


def load_case(case, args):
    image = sitk.ReadImage(str(args.images_folder / f"{case}_0000.nii.gz"), sitk.sitkFloat32)
    gt = sitk.ReadImage(str(args.gt_folder / f"{case}.nii.gz"))
    seg = sitk.ReadImage(str(args.seg_pred_folder / f"{case}.nii.gz"))
    gt_arr = sitk.GetArrayFromImage(gt) > 0
    seg_arr = sitk.GetArrayFromImage(seg) > 0

    with open(args.det_pred_folder / f"{case}_boxes.pkl", "rb") as f:
        res = pickle.load(f)
    boxes = np.asarray(res["pred_boxes"], dtype=float).reshape(-1, 6)
    scores = np.asarray(res["pred_scores"], dtype=float).reshape(-1)
    keep = scores >= args.score_threshold
    boxes, scores = boxes[keep], scores[keep]
    if tuple(res["original_size_of_raw_data"]) != gt_arr.shape:
        raise ValueError(f"{case}: box space {tuple(res['original_size_of_raw_data'])} != GT shape {gt_arr.shape}")

    # Box status: one-to-one greedy matching by decreasing score (same as evaluate_detection.match_boxes)
    gt_boxes, _ = mask_to_boxes(gt_arr, args.connectivity)
    matched = np.zeros(len(boxes), dtype=bool)
    if len(boxes) and len(gt_boxes):
        iou = box_iou_3d(boxes, gt_boxes)
        gt_used = np.zeros(len(gt_boxes), dtype=bool)
        for p in np.argsort(-scores, kind="stable"):
            cand = np.where(~gt_used & (iou[p] >= args.iou_threshold), iou[p], -1)
            g = int(np.argmax(cand))
            if cand[g] >= 0:
                gt_used[g] = matched[p] = True

    # Rasterize each box with its own label (same voxel convention as rasterize_boxes) so that the boxes
    # follow the exact same reorientation as the images
    box_lab = np.zeros(gt_arr.shape, dtype=np.uint16)
    order = np.argsort(scores)  # highest score drawn last
    for i in order:
        b = boxes[i]
        sl = []
        for axis, (lo, hi) in enumerate([(b[0], b[2]), (b[1], b[3]), (b[4], b[5])]):
            start, stop = int(np.floor(lo)) + 1, int(np.ceil(hi))
            if stop <= start:
                start = int(np.clip(np.round((lo + hi) / 2), 0, gt_arr.shape[axis] - 1))
                stop = start + 1
            sl.append(slice(max(start, 0), min(stop, gt_arr.shape[axis])))
        box_lab[tuple(sl)] = i + 1

    def reorient(arr, ref):
        im = sitk.GetImageFromArray(arr.astype(np.uint16))
        im.CopyInformation(ref)
        return sitk.GetArrayFromImage(to_lps(im))

    image_lps = to_lps(image)
    return {
        "image": sitk.GetArrayFromImage(image_lps),  # (z: I->S, y: A->P, x: R->L)
        "spacing": np.array(image_lps.GetSpacing())[::-1],  # (sz, sy, sx)
        "gt": reorient(gt_arr, gt) > 0,
        "seg": reorient(seg_arr, gt) > 0,
        "box_lab": reorient(box_lab, gt),
        "scores": scores,
        "matched": matched,
    }


# ---------------------------------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------------------------------
def focus_point(d):
    """Centre of the largest GT lesion, else of the largest predicted lesion, else the image centre."""
    for mask in (d["gt"], d["seg"], d["box_lab"] > 0):
        lab, n = ndimage.label(mask)
        if n:
            sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
            return tuple(int(round(c)) for c in ndimage.center_of_mass(mask, lab, int(np.argmax(sizes)) + 1))
    return tuple(s // 2 for s in d["image"].shape)


def box_rects(box_lab_2d):
    """Rectangles (row0, col0, row1, col1) of each box label present in a 2D slice."""
    rects = {}
    for lab, sl in enumerate(ndimage.find_objects(box_lab_2d), start=1):
        if sl is not None:
            rects[lab - 1] = (sl[0].start, sl[1].start, sl[0].stop, sl[1].stop)
    return rects


def draw_panel(ax, img2d, aspect, vmin, vmax, overlay=None, overlay_color=None, contour=None, rects=None,
               scores=None, matched=None, title=None):
    ax.imshow(img2d, cmap="gray", vmin=vmin, vmax=vmax, aspect=aspect, origin="lower", interpolation="none")
    if overlay is not None and overlay.any():
        rgba = np.zeros(overlay.shape + (4,))
        rgba[overlay] = matplotlib.colors.to_rgba(overlay_color, 0.45)
        ax.imshow(rgba, aspect=aspect, origin="lower", interpolation="none")
    if contour is not None and contour.any():
        ax.contour(contour.astype(float), levels=[0.5], colors=[GT_COLOR], linewidths=0.8, origin="lower")
    for i, (r0, c0, r1, c1) in (rects or {}).items():
        color = TP_COLOR if matched[i] else FP_COLOR
        ax.add_patch(mpatches.Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False, edgecolor=color,
                                        linewidth=1.2))
        ax.text(c0 - 0.5, r1 - 0.5, f"{scores[i]:.2f}", color=color, fontsize=6, va="bottom", ha="left")
    if title:
        ax.set_title(title, fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])


def window(center, half, size):
    lo = max(center - half, 0)
    hi = min(lo + 2 * half, size)
    return slice(max(hi - 2 * half, 0), hi)


def plot_case(case, d, info, args, out_path):
    z, y, x = focus_point(d)
    sz, sy, sx = d["spacing"]
    img = d["image"]
    vmin, vmax = np.percentile(img, [1, 99.5])

    # Crops around the focus: sagittal views keep 3x the zoom height (cord is long), axial views are square
    zs = window(z, int(round(1.5 * args.zoom_mm / sz)), img.shape[0])
    ys = window(y, int(round(0.5 * args.zoom_mm / sy)), img.shape[1])
    xs = window(x, int(round(0.5 * args.zoom_mm / sx)), img.shape[2])

    # Boxes as 3D extents in the reoriented array (for the projection view)
    extents = {lab - 1: sl for lab, sl in enumerate(ndimage.find_objects(d["box_lab"]), start=1) if sl is not None}

    def proj_rects():
        return {i: (sl[0].start - zs.start, sl[1].start - ys.start, sl[0].stop - zs.start, sl[1].stop - ys.start)
                for i, sl in extents.items()}

    # Each view: name, image 2D, masks -> 2D, rectangles, aspect. Sagittal rows: z (I->S), cols: y (A->P).
    # Axial rows are flipped so that anterior is up with origin="lower".
    views = [
        (f"sagittal, all lesions projected", img[zs, ys, x], lambda a: a[zs, ys, :].any(axis=2), proj_rects(),
         sz / sy),
        (f"sagittal slice x={x}", img[zs, ys, x], lambda a: a[zs, ys, x], box_rects(d["box_lab"][zs, ys, x]),
         sz / sy),
        (f"axial slice z={z}", img[z, ys, xs][::-1], lambda a: a[z, ys, xs][::-1],
         box_rects(d["box_lab"][z, ys, xs][::-1]), sy / sx),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(12, 11), gridspec_kw={"height_ratios": [1.5, 1.5, 1]})
    for row, (name, im2d, take, rects, aspect) in enumerate(views):
        gt2d, seg2d = take(d["gt"]), take(d["seg"])
        titles = ["Image", "Ground truth", "nnU-Net", f"nnDetection (score ≥ {args.score_threshold:g})"] \
            if row == 0 else [None] * 4
        draw_panel(axes[row, 0], im2d, aspect, vmin, vmax, title=titles[0])
        draw_panel(axes[row, 1], im2d, aspect, vmin, vmax, overlay=gt2d, overlay_color=GT_COLOR, title=titles[1])
        draw_panel(axes[row, 2], im2d, aspect, vmin, vmax, overlay=seg2d, overlay_color=SEG_COLOR, contour=gt2d,
                   title=titles[2])
        draw_panel(axes[row, 3], im2d, aspect, vmin, vmax, contour=gt2d, rects=rects, scores=d["scores"],
                   matched=d["matched"], title=titles[3])
        axes[row, 0].set_ylabel(name, fontsize=8)

    header = case
    if info is not None:
        header += f"  |  {info.get('contrast', '')}  |  {info.get('site', '')}"
    fig.suptitle(header, fontsize=10, y=0.995)
    if info is not None:
        lines = []
        for model in ("nnUNet", "nnDetection"):
            m = info.get(model)
            if m is not None:
                lines.append(f"{model}: lesion F1 {m['f1_mask']:.2f} (TP {m['tp_mask']:.0f} / FP {m['fp_mask']:.0f} / "
                             f"FN {m['fn_mask']:.0f})  box F1 {m['f1_box']:.2f}  Dice {m['dice']:.2f}")
        lines.append(f"GT lesions: {info.get('n_gt', '?')}   nnDetection boxes: {len(d['scores'])} "
                     f"(matched {int(d['matched'].sum())})")
        fig.text(0.5, 0.975, "\n".join(lines), ha="center", va="top", fontsize=7.5, family="monospace")
    handles = [mpatches.Patch(color=GT_COLOR, label="GT"), mpatches.Patch(color=SEG_COLOR, label="nnU-Net"),
               mpatches.Patch(color=TP_COLOR, label="box matched to GT"),
               mpatches.Patch(color=FP_COLOR, label="box not matched (FP)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.025, 1, 0.93))
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------
def select_cases(args, metrics):
    all_cases = sorted(p.name.replace("_boxes.pkl", "") for p in args.det_pred_folder.glob("*_boxes.pkl"))
    all_cases = [c for c in all_cases if (args.seg_pred_folder / f"{c}.nii.gz").exists()
                 and (args.gt_folder / f"{c}.nii.gz").exists()]
    if args.cases:
        return args.cases
    rng = random.Random(args.seed)
    if args.stratify:
        if metrics is None or "contrast" not in metrics.columns:
            raise ValueError("--stratify needs --per-case-csv with a contrast column")
        contrast = metrics.drop_duplicates("case").set_index("case")["contrast"]
        picked = []
        for c in sorted(contrast.dropna().unique()):
            pool = [k for k in all_cases if contrast.get(k) == c]
            if pool:
                picked.append(rng.choice(pool))
        rest = [k for k in all_cases if k not in picked]
        picked += rng.sample(rest, max(args.n_cases - len(picked), 0))
        return sorted(picked)
    return sorted(rng.sample(all_cases, min(args.n_cases, len(all_cases))))


def main():
    args = parse_args()
    args.output_folder.mkdir(parents=True, exist_ok=True)
    metrics = pd.read_csv(args.per_case_csv) if args.per_case_csv else None
    cases = select_cases(args, metrics)
    print(f"QC of {len(cases)} cases (seed={args.seed})")

    rows = []
    for case in cases:
        info = None
        if metrics is not None:
            sub = metrics[metrics["case"] == case]
            if len(sub):
                info = {"contrast": sub["contrast"].iloc[0] if "contrast" in sub else "",
                        "site": sub["site"].iloc[0] if "site" in sub else "",
                        "n_gt": int(sub["n_gt_lesions"].iloc[0])}
                for _, r in sub.iterrows():
                    info[r["model"]] = r
        d = load_case(case, args)
        out = args.output_folder / f"{case}.png"
        plot_case(case, d, info, args, out)
        row = {"case": case, "png": out.name, "n_boxes": len(d["scores"]), "n_boxes_matched": int(d["matched"].sum())}
        if info is not None:
            row.update({"contrast": info["contrast"], "site": info["site"], "n_gt_lesions": info["n_gt"]})
            for model in ("nnUNet", "nnDetection"):
                if model in info:
                    for k in ("f1_mask", "tp_mask", "fp_mask", "fn_mask", "f1_box", "dice"):
                        row[f"{model}_{k}"] = info[model][k]
        rows.append(row)
        print(f"  {case} -> {out}")
    pd.DataFrame(rows).to_csv(args.output_folder / "qc_cases.csv", index=False)
    print(f"Saved {args.output_folder / 'qc_cases.csv'}")


if __name__ == "__main__":
    main()
