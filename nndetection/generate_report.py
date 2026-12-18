"""
Self-contained HTML report of the nnDetection vs nnU-Net lesion detection experiment.

Gathers:
    - training curves and post-processing sweep of the 5 nnDetection folds ($det_models/.../fold*, consolidated/)
    - score-threshold selection on the out-of-fold validation predictions (results/val, evaluate_detection.py)
    - test set comparison with nnU-Net (results/test, evaluate_detection.py): paper metrics, box metrics,
      paired bootstrap confidence intervals, Wilcoxon tests, breakdown by lesion burden, contrast and site,
      nnDetection's own AP/FROC
    - nnDetection test inference time read from consolidated/inference.log
    - optional: inference speed benchmark (benchmark_inference_speed.py) and visual QC (qc_comparison.py)

All figures are embedded, the HTML file can be shared alone.

Usage:
    python generate_report.py --results-folder $RESULTS/evaluation \
        --model-dir $det_models/Task902_msLesionAgnostic/RetinaUNetV001_D3V001_3d \
        --qc-folder $RESULTS/qc --speed-folder $RESULTS/speed -o $RESULTS/report.html

Author: Pierre-Louis Benveniste
"""

import argparse
import base64
import html
import io
import json
import re
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DET, SEG = "nnDetection", "nnUNet"
COLORS = {DET: "#1f77b4", SEG: "#d62728"}
METRICS = [  # column, label, higher is better
    ("f1_mask", "Lesion F1 (paper)", True),
    ("ppv_mask", "Lesion PPV (paper)", True),
    ("sensitivity_mask", "Lesion sensitivity (paper)", True),
    ("f1_box", "Box F1 (IoU ≥ 0.1)", True),
    ("ppv_box", "Box PPV (IoU ≥ 0.1)", True),
    ("sensitivity_box", "Box sensitivity (IoU ≥ 0.1)", True),
    ("dice", "Dice", True),
]
POOLED = [  # (label, tp, fp, fn) -> computed from summed counts
    ("Pooled lesion F1 (paper)", "mask"),
    ("Pooled box F1 (IoU ≥ 0.1)", "box"),
]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-folder", required=True, type=Path, help="Folder with val/ and test/ of evaluate_detection.py")
    p.add_argument("--model-dir", required=True, type=Path,
                   help="$det_models/Task902_msLesionAgnostic/RetinaUNetV001_D3V001_3d")
    p.add_argument("--qc-folder", type=Path, default=None, help="Output of qc_comparison.py")
    p.add_argument("--speed-folder", type=Path, default=None, help="Output of benchmark_inference_speed.py")
    p.add_argument("--seg-description", default="nnU-Net segmentation model (Benveniste et al. 2026, MSJ)",
                   help="Description of the nnU-Net predictions used in the comparison")
    p.add_argument("--n-bootstrap", type=int, default=2000, help="Bootstrap resamples for confidence intervals")
    p.add_argument("-o", "--output", required=True, type=Path, help="Output HTML file")
    return p.parse_args()


# ---------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------
def fig_html(fig, width="100%"):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return f'<img src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}" style="max-width:{width}">'


def file_img_html(path, width="100%"):
    data = base64.b64encode(Path(path).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{data}" style="max-width:{width}">'


def table_html(df, floatfmt="{:.3f}", index=False):
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return str(v)
        if isinstance(v, (int, np.integer)):
            return str(v)
        if isinstance(v, (float, np.floating)):
            if np.isnan(v):
                return ""
            return floatfmt.format(v)
        return html.escape(str(v))
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in ([df.index.name or ""] if index else []) + list(df.columns))
    rows = []
    for idx, r in zip(df.index, df.astype(object).itertuples(index=False)):  # astype(object) keeps int columns int
        cells = ([f"<td>{html.escape(str(idx))}</td>"] if index else []) + [f"<td>{fmt(v)}</td>" for v in r]
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'


def f1_from_counts(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else np.nan


def clean_num(text):
    """'0.30000000000000004' -> '0.3' (float noise in sweep values)."""
    try:
        return f"{float(text):g}"
    except (TypeError, ValueError):
        return text


def p_fmt(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def p_txt(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}"


def read_mlflow_run(fold_dir):
    """Metrics of the mlflow run with the most logged metrics (the complete training run)."""
    runs = [d for d in fold_dir.glob("mlruns/*/*") if (d / "metrics").is_dir()]
    if not runs:
        return None
    run = max(runs, key=lambda d: len(list((d / "metrics").iterdir())))
    out = {}
    for f in (run / "metrics").iterdir():
        if f.is_file():
            vals = [l.split() for l in f.read_text().splitlines() if l.strip()]
            out[f.name] = pd.DataFrame([(int(s), float(v)) for _, v, s in vals], columns=["step", "value"])
    return out


def last_float(pattern, text):
    m = re.findall(pattern, text)
    return float(m[-1]) if m else np.nan


# ---------------------------------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------------------------------
def section_training(model_dir):
    cfg_text = (model_dir / "consolidated" / "config.yaml").read_text() if (model_dir / "consolidated" / "config.yaml").exists() else ""
    batches = int(last_float(r"num_train_batches_per_epoch:\s*(\d+)", cfg_text) or 2500)
    rows, curves = [], {}
    for fold in range(5):
        fd = model_dir / f"fold{fold}"
        if not fd.exists():
            continue
        m = read_mlflow_run(fd)
        sweep_log = (fd / "sweep.log").read_text() if (fd / "sweep.log").exists() else ""
        train_log = (fd / "train.log").read_text() if (fd / "train.log").exists() else ""
        sweep_score = last_float(r"best sweeping score ([0-9.]+)", sweep_log + train_log)
        row = {"fold": fold, "post-processing sweep mAP (full val cases)": sweep_score}
        if m is not None:
            curves[fold] = m
            mp = m.get("mAP_IoU_0.10_0.50_0.05_MaxDet_100")
            if mp is not None and len(mp):
                best = mp.loc[mp["value"].idxmax()]
                row.update({"epochs": len(mp), "final val mAP (patches)": mp["value"].iloc[-1],
                            "best val mAP (patches)": best["value"],
                            "best epoch": int(round((best["step"] + 1) / batches))})
            for k, name in (("AP_IoU_0.10_MaxDet_100", "final val AP@0.1"), ("train_loss", "final train loss"),
                            ("val_loss", "final val loss"), ("seg_dice", "final val seg Dice")):
                if k in m and len(m[k]):
                    row[name] = m[k]["value"].iloc[-1]
        rows.append(row)
    df = pd.DataFrame(rows)
    cols = ["fold", "epochs", "final train loss", "final val loss", "final val mAP (patches)", "best val mAP (patches)",
            "best epoch", "final val AP@0.1", "final val seg Dice", "post-processing sweep mAP (full val cases)"]
    df = df[[c for c in cols if c in df.columns]]
    for c in ("fold", "epochs", "best epoch"):
        if c in df.columns:
            df[c] = df[c].astype("Int64")

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for fold, m in curves.items():
        for ax, key, title in ((axes[0], "train_loss", "Train loss"), (axes[1], "val_loss", "Validation loss"),
                               (axes[2], "mAP_IoU_0.10_0.50_0.05_MaxDet_100", "Validation mAP@0.1:0.5 (patches)")):
            if key in m:
                ax.plot((m[key]["step"] + 1) / batches, m[key]["value"], label=f"fold {fold}", lw=1.2)
                ax.set_title(title, fontsize=10)
                ax.set_xlabel("epoch")
    for ax in axes:
        ax.axvline(50, color="grey", ls=":", lw=1)
        ax.grid(alpha=0.3)
    axes[2].legend(fontsize=8)
    axes[0].text(50.5, axes[0].get_ylim()[1] * 0.95, "SWA", fontsize=8, color="grey", va="top")

    out = "<h2 id='training'>1. Training (5 folds)</h2>"
    out += ("<p>Retina U-Net (<code>RetinaUNetV001_D3V001_3d</code>), 50 epochs + 10 epochs of stochastic weight "
            f"averaging (SWA), {batches} batches of 4 patches per epoch. The validation metrics logged during training "
            "are computed on foreground-oversampled patches; the post-processing sweep re-predicts the full validation "
            "cases of each fold with the last (SWA) weights and 8 flips.</p>")
    out += fig_html(fig) + table_html(df)
    return out, df


def section_postprocessing(model_dir):
    cons = model_dir / "consolidated"
    log = (cons / "consolidate.log").read_text() if (cons / "consolidate.log").exists() else ""
    m = re.findall(r"Determined (\{.*?\}) with best sweeping score ([0-9.]+)", log)
    rows = []
    for f in sorted((cons / "sweep").glob("sweep_*.json")):
        d = json.loads(f.read_text())
        best = next((v for k, v in d.items() if k.startswith("best_")), None)
        if best is None:
            continue
        param = f.stem.replace("sweep_", "")
        value = best["value"]
        value = re.sub(r"<function (\w+) at 0x[0-9a-f]+>", r"\1", value)
        tried = []
        for k, v in d.items():
            if not k.startswith("best_"):
                ov = list(v["overwrite"].values())[0]
                tried.append(re.sub(r"<function (\w+) at 0x[0-9a-f]+>", r"\1", ov))
        rows.append({"parameter": param, "values tried": ", ".join(clean_num(t) for t in tried), "selected": clean_num(value),
                     "mAP@0.1:0.5 (OOF)": float(best["score"])})
    out = "<h2 id='postprocessing'>2. Post-processing parameters (consolidation)</h2>"
    out += ("<p>The 5 folds' out-of-fold predictions are pooled and nnDetection sweeps its box post-processing "
            "parameters one after the other to maximise mAP@IoU 0.1:0.5. These parameters are used for the test "
            "predictions.</p>")
    if rows:
        out += table_html(pd.DataFrame(rows).sort_values("mAP@0.1:0.5 (OOF)"), floatfmt="{:.4f}")
    if m:
        state = re.sub(r"<function (\w+) at 0x[0-9a-f]+>", r"'\1'", m[-1][0])
        state = re.sub(r"\d+\.\d{6,}", lambda x: clean_num(x.group(0)), state)
        out += f"<p>Final parameters (OOF mAP {float(m[-1][1]):.4f}): <code>{html.escape(state)}</code></p>"
    return out


def section_threshold(results):
    sweep = pd.read_csv(results / "val" / "threshold_sweep.csv")
    best_idx = sweep["f1_mask_mean"].idxmax()
    best = sweep.loc[best_idx]
    test_summary = pd.read_csv(results / "test" / "summary.csv")
    used = float(test_summary.loc[test_summary.model == DET, "score_threshold"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ax = axes[0]
    for col, label, ls in (("f1_mask_mean", "lesion F1 (mean per case)", "-"), ("ppv_mask_mean", "lesion PPV", "--"),
                           ("sensitivity_mask_mean", "lesion sensitivity", ":"), ("f1_box_mean", "box F1", "-."),
                           ("pooled_f1_mask", "pooled lesion F1", "-")):
        ax.plot(sweep["score_threshold"], sweep[col], ls=ls, label=label, lw=1.5 if col != "pooled_f1_mask" else 1)
    ax.axvline(used, color="k", lw=1, alpha=0.6)
    ax.text(used, 0.02, f" used: {used:g}", fontsize=8)
    ax.set_xlabel("nnDetection score threshold")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Out-of-fold validation (imagesTr, 5 folds)", fontsize=10)
    ax = axes[1]
    ax.plot(sweep["score_threshold"], sweep["fp_per_case_mask"], label="FP lesions / case (paper criterion)")
    ax.plot(sweep["score_threshold"], sweep["n_pred_lesions_mean"], label="predicted lesions / case")
    ax.axhline(sweep["n_gt_lesions_mean"].iloc[0], color="grey", ls=":", label="GT lesions / case")
    ax.axvline(used, color="k", lw=1, alpha=0.6)
    ax.set_yscale("log")
    ax.set_xlabel("nnDetection score threshold")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    ax.set_title("Number of detections", fontsize=10)

    row_used = sweep.loc[(sweep["score_threshold"] - used).abs().idxmin()]
    cols = ["score_threshold", "f1_mask_mean", "ppv_mask_mean", "sensitivity_mask_mean", "f1_box_mean",
            "pooled_f1_mask", "fp_per_case_mask", "n_pred_lesions_mean"]
    tab = sweep[cols].rename(columns={"score_threshold": "threshold", "f1_mask_mean": "lesion F1",
                                      "ppv_mask_mean": "lesion PPV", "sensitivity_mask_mean": "lesion sens.",
                                      "f1_box_mean": "box F1", "pooled_f1_mask": "pooled lesion F1",
                                      "fp_per_case_mask": "FP/case", "n_pred_lesions_mean": "pred. lesions/case"})
    tab = tab[tab["threshold"].round(2).isin([0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9])]

    out = "<h2 id='threshold'>3. Score threshold selection (validation only)</h2>"
    out += (f"<p>nnDetection outputs scored boxes; a threshold is needed to compare with a binary segmentation. "
            f"It was chosen on the out-of-fold predictions of the {int(sweep['n_cases'].iloc[0])} training cases, "
            f"never on the test set. The mean lesion F1 is maximal at <b>{best['score_threshold']:g}</b> "
            f"(F1 {best['f1_mask_mean']:.3f}); the threshold used on the test set is <b>{used:g}</b> "
            f"(validation lesion F1 {row_used['f1_mask_mean']:.3f}, PPV {row_used['ppv_mask_mean']:.3f}, "
            f"sensitivity {row_used['sensitivity_mask_mean']:.3f}, {row_used['fp_per_case_mask']:.2f} FP/case). "
            f"The curve is flat between 0.55 and 0.8 (F1 within "
            f"{sweep.loc[sweep.score_threshold.between(0.55, 0.8), 'f1_mask_mean'].max() - sweep.loc[sweep.score_threshold.between(0.55, 0.8), 'f1_mask_mean'].min():.3f}), "
            "so the result is not sensitive to the exact choice; lower thresholds trade PPV for sensitivity.</p>")
    out += fig_html(fig) + table_html(tab)
    return out, used


def paired_bootstrap(det, seg, n_boot, seed=0):
    """95% CI of mean(det - seg) over cases (paired)."""
    rng = np.random.default_rng(seed)
    diff = det - seg
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boots = diff[idx].mean(axis=1)
    return np.percentile(boots, [2.5, 97.5])


def pooled_bootstrap(dfd, dfs, kind, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    a = dfd[[f"tp_{kind}", f"fp_{kind}", f"fn_{kind}"]].to_numpy(float)
    b = dfs[[f"tp_{kind}", f"fp_{kind}", f"fn_{kind}"]].to_numpy(float)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    sa, sb = a[idx].sum(axis=1), b[idx].sum(axis=1)
    fa = 2 * sa[:, 0] / (2 * sa[:, 0] + sa[:, 1] + sa[:, 2])
    fb = 2 * sb[:, 0] / (2 * sb[:, 0] + sb[:, 1] + sb[:, 2])
    return np.percentile(fa - fb, [2.5, 97.5])


def section_test(results, n_boot, seg_description, threshold):
    pc = pd.read_csv(results / "test" / "per_case_metrics.csv")
    summary = pd.read_csv(results / "test" / "summary.csv").set_index("model")
    wil = pd.read_csv(results / "test" / "stats_wilcoxon.csv").set_index("metric")
    d = pc[pc.model == DET].set_index("case").sort_index()
    s = pc[pc.model == SEG].set_index("case").sort_index()
    common = d.index.intersection(s.index)
    d, s = d.loc[common], s.loc[common]
    n = len(common)

    rows, findings = [], []
    for col, label, _ in METRICS:
        lo, hi = paired_bootstrap(d[col].to_numpy(), s[col].to_numpy(), n_boot)
        p = wil.loc[col, "p_value"] if col in wil.index else np.nan
        delta = d[col].mean() - s[col].mean()
        rows.append({"metric": label, DET: f"{d[col].mean():.3f} ± {d[col].std():.3f}",
                     SEG: f"{s[col].mean():.3f} ± {s[col].std():.3f}", "Δ (nnDet − nnU-Net)": f"{delta:+.3f}",
                     "95% CI of Δ (bootstrap)": f"[{lo:+.3f}, {hi:+.3f}]",
                     "Wilcoxon p": p_fmt(p) if not np.isnan(p) else ""})
        findings.append((col, label, delta, lo, hi, p))
    for label, kind in POOLED:
        fd = f1_from_counts(d[f"tp_{kind}"].sum(), d[f"fp_{kind}"].sum(), d[f"fn_{kind}"].sum())
        fs = f1_from_counts(s[f"tp_{kind}"].sum(), s[f"fp_{kind}"].sum(), s[f"fn_{kind}"].sum())
        lo, hi = pooled_bootstrap(d, s, kind, n_boot)
        rows.append({"metric": label, DET: f"{fd:.3f}", SEG: f"{fs:.3f}", "Δ (nnDet − nnU-Net)": f"{fd - fs:+.3f}",
                     "95% CI of Δ (bootstrap)": f"[{lo:+.3f}, {hi:+.3f}]", "Wilcoxon p": ""})
    for kind, name in (("mask", "paper criterion"), ("box", "box IoU ≥ 0.1")):
        rows.append({"metric": f"FP lesions per case ({name})", DET: f"{d[f'fp_{kind}'].mean():.3f}",
                     SEG: f"{s[f'fp_{kind}'].mean():.3f}",
                     "Δ (nnDet − nnU-Net)": f"{d[f'fp_{kind}'].mean() - s[f'fp_{kind}'].mean():+.3f}",
                     "95% CI of Δ (bootstrap)": "", "Wilcoxon p": ""})
    for col, label in (("AP_IoU0.1", "AP @ IoU 0.1 (nnDetection evaluator)"), ("mAP_IoU0.1-0.5", "mAP @ IoU 0.1:0.5"),
                       ("FROC_score_IoU0.1", "FROC score @ IoU 0.1")):
        if col in summary.columns:
            rows.append({"metric": label, DET: f"{summary.loc[DET, col]:.3f}", SEG: f"{summary.loc[SEG, col]:.3f}",
                         "Δ (nnDet − nnU-Net)": f"{summary.loc[DET, col] - summary.loc[SEG, col]:+.3f}",
                         "95% CI of Δ (bootstrap)": "", "Wilcoxon p": ""})
    main_tab = pd.DataFrame(rows)

    # Key findings, worded from the numbers
    def word(col):
        _, label, delta, lo, hi, p = next(f for f in findings if f[0] == col)
        sig = (lo > 0 or hi < 0)
        direction = "higher" if delta > 0 else "lower"
        if sig:
            return f"{label}: nnDetection {direction} by {abs(delta):.3f} (95% CI [{lo:+.3f}, {hi:+.3f}], p {p_txt(p)})"
        return f"{label}: no significant difference (Δ = {delta:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}], p {p_txt(p)})"
    bullets = [word(c) for c in ("f1_mask", "ppv_mask", "sensitivity_mask", "f1_box", "dice")]
    fd = f1_from_counts(d.tp_mask.sum(), d.fp_mask.sum(), d.fn_mask.sum())
    fs = f1_from_counts(s.tp_mask.sum(), s.fp_mask.sum(), s.fn_mask.sum())
    bullets.append(f"False positives: {d.fp_mask.sum():.0f} FP lesions for nnDetection vs {s.fp_mask.sum():.0f} for "
                   f"nnU-Net over {n} images ({d.fp_mask.mean():.2f} vs {s.fp_mask.mean():.2f} per image); missed "
                   f"lesions: {d.fn_mask.sum():.0f} vs {s.fn_mask.sum():.0f} of {d.n_gt_lesions.sum():.0f} GT lesions. "
                   f"Pooled lesion F1 {fd:.3f} vs {fs:.3f}.")

    ap_path = {m: results / "test" / f"nndet_metrics_{m}" / "results_boxes.json" for m in (DET, SEG)}
    if all(p.exists() for p in ap_path.values()):
        ap = {m: json.loads(p.read_text()) for m, p in ap_path.items()}
        a1 = {m: ap[m].get("AP_IoU_0.10_MaxDet_100", np.nan) for m in ap}
        a5 = {m: ap[m].get("AP_IoU_0.50_MaxDet_100", np.nan) for m in ap}
        bullets.append(f"Box localisation: AP at IoU 0.1 is {a1[DET]:.3f} (nnDetection) vs {a1[SEG]:.3f} (nnU-Net), "
                       f"but at IoU 0.5 it is {a5[DET]:.3f} vs {a5[SEG]:.3f}: nnDetection finds the lesions but its "
                       "boxes are loose compared with the bounding boxes of nnU-Net's segmented lesions "
                       "(see section 6 about nnU-Net scores).")

    # Per-case comparison
    diff = d["f1_mask"] - s["f1_mask"]
    win, tie, loss = int((diff > 1e-9).sum()), int((diff.abs() <= 1e-9).sum()), int((diff < -1e-9).sum())
    bullets.append(f"Per image (lesion F1): nnDetection better on {win}, equal on {tie}, worse on {loss} of {n} images.")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    labels = [l for _, l, _ in METRICS]
    x = np.arange(len(METRICS))
    for k, (model, df) in enumerate(((DET, d), (SEG, s))):
        means = [df[c].mean() for c, _, _ in METRICS]
        sems = [df[c].std() / np.sqrt(n) for c, _, _ in METRICS]
        ax.bar(x + (k - 0.5) * 0.38, means, 0.38, yerr=sems, color=COLORS[model], label=model, capsize=2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_title(f"Test set (n = {n}), mean ± s.e.m.", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax = axes[1]
    rng = np.random.default_rng(0)
    jit = lambda v: v + rng.uniform(-0.02, 0.02, len(v))
    ax.scatter(jit(s["f1_mask"].to_numpy()), jit(d["f1_mask"].to_numpy()), s=8, alpha=0.4)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("nnU-Net lesion F1")
    ax.set_ylabel("nnDetection lesion F1")
    ax.set_title(f"Per image (jittered): better {win} / equal {tie} / worse {loss}", fontsize=10)
    ax = axes[2]
    bins = np.arange(-1.05, 1.1, 0.1)
    ax.hist(diff, bins=bins, color="grey")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("lesion F1: nnDetection − nnU-Net")
    ax.set_ylabel("images")
    ax.set_title("Paired differences", fontsize=10)

    out = "<h2 id='test'>4. Test set: nnDetection vs nnU-Net</h2>"
    out += (f"<p>{n} test images (imagesTs). nnDetection: 5-fold ensemble with 8 flips, boxes with score ≥ "
            f"{threshold:g}. nnU-Net: {html.escape(seg_description)}. Paper metrics (<i>evaluation/utils.py</i>): a GT "
            "lesion is detected if ≥ 10% of its voxels are covered by the prediction (for nnDetection, the union of the "
            "boxes), a predicted component is a FP if it touches no GT voxel. Box metrics: one-to-one matching of the "
            "boxes (one box per connected component for nnU-Net) at 3D IoU ≥ 0.1. Confidence intervals: paired "
            f"bootstrap over images ({n_boot} resamples).</p>")
    out += "<div class='findings'><b>Key findings</b><ul>" + "".join(f"<li>{html.escape(b)}</li>" for b in bullets) + "</ul></div>"
    out += table_html(main_tab) + fig_html(fig)
    return out, d, s


def section_breakdowns(results, d, s):
    out = "<h2 id='breakdown'>5. Where do the models differ?</h2>"

    # Lesion burden
    bins = [(-0.5, 0.5, "0 (lesion-free)"), (0.5, 1.5, "1"), (1.5, 3.5, "2–3"), (3.5, 6.5, "4–6"), (6.5, 1e9, "≥ 7")]
    rows = []
    for lo, hi, name in bins:
        m = (d.n_gt_lesions > lo) & (d.n_gt_lesions < hi)
        if not m.any():
            continue
        r = {"GT lesions": name, "images": int(m.sum())}
        for model, df in ((DET, d), (SEG, s)):
            sub = df[m]
            if name.startswith("0"):
                r[f"{model}: images with ≥1 FP"] = f"{(sub.fp_mask > 0).mean() * 100:.0f}%"
                r[f"{model}: FP/image"] = f"{sub.fp_mask.mean():.2f}"
            else:
                tp, fp, fn = sub.tp_mask.sum(), sub.fp_mask.sum(), sub.fn_mask.sum()
                r[f"{model}: lesion F1"] = f"{sub.f1_mask.mean():.3f}"
                r[f"{model}: pooled sens."] = f"{tp / (tp + fn):.3f}"
                r[f"{model}: pooled PPV"] = f"{tp / (tp + fp):.3f}" if tp + fp else ""
                r[f"{model}: FP/image"] = f"{sub.fp_mask.mean():.2f}"
        rows.append(r)
    burden = pd.DataFrame(rows).fillna("")
    out += "<h3>By lesion burden</h3>" + table_html(burden)

    # Contrast
    meta_ok = "contrast" in d.columns and d["contrast"].notna().any()
    if meta_ok:
        def group_table(col, min_n=1):
            rows = []
            for g, sub_d in d.groupby(col):
                sub_s = s.loc[sub_d.index]
                if len(sub_d) < min_n:
                    continue
                r = {col: g, "images": len(sub_d), "GT lesions": int(sub_d.n_gt_lesions.sum())}
                for model, sub in ((DET, sub_d), (SEG, sub_s)):
                    r[f"{model} F1"] = sub.f1_mask.mean()
                    r[f"{model} PPV"] = sub.ppv_mask.mean()
                    r[f"{model} sens."] = sub.sensitivity_mask.mean()
                    r[f"{model} Dice"] = sub.dice.mean()
                r["Δ F1"] = r[f"{DET} F1"] - r[f"{SEG} F1"]
                rows.append(r)
            return pd.DataFrame(rows).sort_values("images", ascending=False)

        ct = group_table("contrast")
        fig, ax = plt.subplots(figsize=(9, 3.5))
        x = np.arange(len(ct))
        ax.bar(x - 0.19, ct[f"{DET} F1"], 0.38, color=COLORS[DET], label=DET)
        ax.bar(x + 0.19, ct[f"{SEG} F1"], 0.38, color=COLORS[SEG], label=SEG)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}\n(n={k})" for c, k in zip(ct.contrast, ct.images)], fontsize=8)
        ax.set_ylabel("mean lesion F1")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)
        out += "<h3>By contrast</h3>" + fig_html(fig, "70%") + table_html(ct)
        st = group_table("site")
        out += ("<h3>By site</h3><p>Small sites (n &lt; 10) are noisy; read the differences with care.</p>"
                + table_html(st))
    return out


def section_nndet_metrics(results):
    out = "<h2 id='ap'>6. Detection metrics over all scores (AP, FROC)</h2>"
    out += ("<p>Computed with nnDetection's evaluator from every scored box (no threshold). For nnU-Net each "
            "connected component is a box; its score is the mean lesion probability when nnU-Net probabilities were "
            "given to <i>evaluate_detection.py</i> (<code>--seg-prob-folder</code>), otherwise every lesion has score 1 "
            "and AP/FROC reduce to a single operating point (not comparable with nnDetection's curve).</p>")
    data = {}
    for model in (DET, SEG):
        p = results / "test" / f"nndet_metrics_{model}" / "results_boxes.json"
        if p.exists():
            data[model] = json.loads(p.read_text())
    if not data:
        return out + "<p>Not available.</p>"
    ious = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    rows = []
    for model, r in data.items():
        ap = [r.get(f"AP_IoU_{i:.2f}_MaxDet_100", np.nan) for i in ious]
        froc = [r.get(f"FROC_score_IoU_{i:.2f}", np.nan) for i in ious]
        ax.plot(ious, ap, "o-", color=COLORS[model], label=f"{model} AP")
        ax.plot(ious, froc, "s--", color=COLORS[model], alpha=0.6, label=f"{model} FROC score")
        rows += [{"model": model, "IoU": i, "AP": a, "FROC score": f} for i, a, f in zip(ious, ap, froc)]
    ax.set_xlabel("box IoU threshold")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    tab = pd.DataFrame(rows).pivot(index="IoU", columns="model", values=["AP", "FROC score"])
    tab.columns = [f"{a} {b}" for a, b in tab.columns]
    out += fig_html(fig, "55%") + table_html(tab.reset_index())
    imgs = [(m, results / "test" / f"nndet_metrics_{m}" / "FROC.png") for m in data]
    imgs = [(m, p) for m, p in imgs if p.exists()]
    if imgs:
        out += "<div class='grid2'>" + "".join(f"<div><p><b>{m}: FROC</b></p>{file_img_html(p)}</div>" for m, p in imgs) + "</div>"
    return out


def section_inference_log(model_dir):
    log = model_dir / "consolidated" / "inference.log"
    if not log.exists():
        return ""
    times, t_pre, t_inf, t_last = [], None, None, None
    ts_re = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\.\d+)")
    for line in log.read_text().splitlines():
        m = ts_re.match(line)
        if not m:
            continue
        t = datetime.strptime(m.group(1)[:23], "%Y-%m-%d %H:%M:%S.%f")
        if "Running preprocessing of test cases" in line and t_pre is None:
            t_pre = t
        elif "Running inference" in line and t_inf is None:
            t_inf = t
        mt = re.search(r"Prediction took ([0-9.]+) s", line)
        if mt:
            times.append(float(mt.group(1)))
            t_last = t
    if not times:
        return ""
    times = np.array(times)
    out = "<h2 id='inftime'>7. nnDetection test inference time (from the run's log)</h2>"
    txt = []
    if t_pre and t_inf:
        txt.append(f"preprocessing (resampling) of the test images: {(t_inf - t_pre).total_seconds() / 60:.1f} min "
                   f"({(t_inf - t_pre).total_seconds() / len(times):.1f} s/image, several processes)")
    txt.append(f"prediction (5 models × 8 flips, sliding window): median {np.median(times):.0f} s/image, "
               f"mean {times.mean():.0f} s, range {times.min():.0f}–{times.max():.0f} s, "
               f"total {times.sum() / 3600:.1f} h for {len(times)} images")
    if t_inf and t_last:
        txt.append(f"wall time from start of preprocessing to last prediction: "
                   f"{(t_last - (t_pre or t_inf)).total_seconds() / 3600:.1f} h")
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(times, bins=40, color=COLORS[DET])
    ax.set_xlabel("prediction time per image (s)")
    ax.set_ylabel("images")
    out += "<ul>" + "".join(f"<li>{html.escape(t)}</li>" for t in txt) + "</ul>"
    out += ("<p>This run was not controlled (other jobs may have shared the GPU/CPU); see the benchmark section for "
            "a like-for-like comparison with nnU-Net.</p>")
    return out + fig_html(fig, "50%")


def section_speed(folder):
    out = "<h2 id='speed'>8. Inference speed benchmark</h2>"
    if folder is None or not (folder / "speed_results.csv").exists():
        return out + ("<p>Not run yet: <code>run_speed_benchmark.sh</code> (see the README), then rerun this "
                      "script with <code>--speed-folder</code>.</p>")
    res = pd.read_csv(folder / "speed_results.csv")
    info = json.loads((folder / "speed_info.json").read_text()) if (folder / "speed_info.json").exists() else {}
    sysinfo = info.get("system", {})
    n = int(res["n_images"].iloc[0])
    out += (f"<p>Same {n} test images for both models, each with the setting of the test results (5-fold ensemble "
            "with test-time augmentation), official command-line tools, one call on all images (process start, "
            "model loading, preprocessing, prediction and export included; time per image = total / n). Data and "
            "models on a local disk. GPU: one GPU. CPU: no GPU, all cores for both models.</p>")
    if sysinfo:
        out += ("<p>System: " + html.escape(f"GPU {sysinfo.get('gpu', '?')}; CPU {sysinfo.get('cpu', '?')} "
                                            f"({sysinfo.get('n_cpus', '?')} cores); nnDetection env "
                                            f"{sysinfo.get('nndet_env', {})}; nnU-Net env {sysinfo.get('nnunet_env', {})}")
                + "</p>")
    tab = res.copy()
    tab["device"] = tab["device"].map({"cuda": "GPU", "cpu": "CPU"}).fillna(tab["device"])
    tab["time_per_image_min"] = tab["time_per_image_s"] / 60
    out += table_html(tab, floatfmt="{:.1f}")

    piv = tab.pivot(index="device", columns="model", values="time_per_image_s")
    devices = [d for d in ("GPU", "CPU") if d in piv.index]
    fig, ax = plt.subplots(figsize=(7, 1.2 + 0.9 * len(devices)))
    y = np.arange(len(devices))
    for k, model in enumerate((DET, SEG)):
        if model in piv.columns:
            vals = piv.loc[devices, model].values
            ax.barh(y + (k - 0.5) * 0.38, vals, height=0.36, color=COLORS[model], label=model)
            for yi, v in zip(y + (k - 0.5) * 0.38, vals):
                ax.text(v, yi, f" {v:.0f} s", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(devices)
    ax.set_xscale("log")
    ax.set_xlabel("seconds per image (log scale)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="x", alpha=0.3)
    out += fig_html(fig, "60%")

    items = []
    for d in devices:
        r = piv.loc[d]
        if DET in r and SEG in r:
            items.append(f"{d}: nnDetection / nnU-Net = {r[DET] / r[SEG]:.2f}×")
    if "GPU" in piv.index and "CPU" in piv.index:
        for model in piv.columns:
            items.append(f"{model}: CPU / GPU = {piv.loc['CPU', model] / piv.loc['GPU', model]:.1f}×")
    if items:
        out += "<ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in items) + "</ul>"
    return out


def section_qc(folder):
    out = "<h2 id='qc'>9. Visual QC on random test images</h2>"
    if folder is None or not (folder / "qc_cases.csv").exists():
        return out + ("<p>Not run yet: <code>qc_comparison.py</code>, then rerun this script with "
                      "<code>--qc-folder</code>.</p>")
    qc = pd.read_csv(folder / "qc_cases.csv")
    out += ("<p>Randomly selected test images (fixed seed). Rows: sagittal view with every lesion projected, "
            "sagittal slice and zoomed axial slice through the largest GT lesion (or the largest prediction for "
            "lesion-free images). Green: GT; red: nnU-Net; cyan boxes: nnDetection boxes matched to a GT lesion; "
            "orange: unmatched boxes (false positives), with their score.</p>")
    cols = [c for c in ("case", "contrast", "site", "n_gt_lesions", "nnUNet_f1_mask", "nnDetection_f1_mask",
                        "nnUNet_fp_mask", "nnDetection_fp_mask", "nnUNet_fn_mask", "nnDetection_fn_mask") if c in qc.columns]
    out += table_html(qc[cols], floatfmt="{:.2f}")
    for _, r in qc.iterrows():
        png = folder / r["png"]
        if png.exists():
            out += f"<div class='qc'><p><b>{html.escape(str(r['case']))}</b></p>{file_img_html(png, '1100px')}</div>"
    return out


CSS = """
body { font-family: -apple-system, Segoe UI, Helvetica, Arial, sans-serif; margin: 0 auto; max-width: 1250px;
       padding: 20px 30px; color: #222; line-height: 1.45; }
h1 { border-bottom: 2px solid #1f77b4; padding-bottom: 6px; }
h2 { margin-top: 42px; border-bottom: 1px solid #ccc; padding-bottom: 4px; }
table { border-collapse: collapse; margin: 12px 0; font-size: 13px; }
th, td { border: 1px solid #ddd; padding: 4px 8px; text-align: right; }
th { background: #f3f6fa; } td:first-child, th:first-child { text-align: left; }
tbody tr:nth-child(even) { background: #fafafa; }
code { background: #f3f3f3; padding: 1px 4px; border-radius: 3px; font-size: 12px; }
.findings { background: #f3f8fd; border-left: 4px solid #1f77b4; padding: 8px 16px; margin: 14px 0; }
.caveats { background: #fff8ec; border-left: 4px solid #ff9f1c; padding: 8px 16px; margin: 14px 0; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
.qc { margin: 18px 0; border-top: 1px solid #eee; }
nav a { margin-right: 12px; font-size: 14px; }
"""


def main():
    args = parse_args()
    res = args.results_folder
    parts = []
    train_html, train_df = section_training(args.model_dir)
    pp_html = section_postprocessing(args.model_dir)
    thr_html, threshold = section_threshold(res)
    test_html, d, s = section_test(res, args.n_bootstrap, args.seg_description, threshold)
    parts += [train_html, pp_html, thr_html, test_html, section_breakdowns(res, d, s), section_nndet_metrics(res),
              section_inference_log(args.model_dir), section_speed(args.speed_folder), section_qc(args.qc_folder)]

    caveats = [
        "nnDetection predicts boxes, so its Dice (overlap of the box union with the lesions) is not a segmentation "
        "quality measure; the paper's lesion-wise metrics and the box metrics are the fair comparison.",
        "The paper criterion rewards large predictions: a box covering ≥ 10% of a lesion detects it. The box metrics "
        "(IoU ≥ 0.1, one-to-one) also check localisation and do not let one prediction detect several lesions.",
        "The nnDetection score threshold was chosen on out-of-fold validation predictions (no test information).",
        "Lesions are connected components of the GT masks (26-connectivity for the boxes); the MSJ paper used "
        "scipy's default (6-connectivity) for its lesion counts.",
    ]
    nav = ("<nav><a href='#training'>Training</a><a href='#postprocessing'>Post-processing</a>"
           "<a href='#threshold'>Threshold</a><a href='#test'>Test results</a><a href='#breakdown'>Breakdowns</a>"
           "<a href='#ap'>AP/FROC</a><a href='#inftime'>Inference time</a><a href='#speed'>Speed benchmark</a>"
           "<a href='#qc'>QC</a></nav>")
    doc = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>nnDetection vs nnU-Net — MS lesion detection</title>"
           f"<style>{CSS}</style></head><body>"
           f"<h1>MS spinal cord lesion detection: nnDetection vs nnU-Net</h1>"
           f"<p>Generated {datetime.now():%Y-%m-%d %H:%M} by <code>generate_report.py</code>. Dataset: "
           f"Dataset902_msLesionAgnostic (same images, labels and 5 folds as the nnU-Net model of Benveniste et al. "
           f"2026, MSJ).</p>{nav}"
           f"<div class='caveats'><b>Read before interpreting</b><ul>"
           + "".join(f"<li>{html.escape(c)}</li>" for c in caveats) + "</ul></div>"
           + "".join(parts) + "</body></html>")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(doc, encoding="utf-8")
    print(f"Saved {args.output} ({args.output.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
