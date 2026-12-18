"""
Inference speed of nnDetection vs nnU-Net on the same test images, on GPU and on CPU.

One setting per model, the one used for the test results:
    nnDetection  nndet_predict --fold -1   (5-fold ensemble, 8 flips TTA)
    nnUNet       nnUNetv2_predict -f 0 1 2 3 4 (5-fold ensemble, mirroring TTA)

For each device (GPU first, then CPU) and each model, one call on the N selected images is timed (process start,
model loading, preprocessing, prediction and export included); time per image = total / N.
    GPU: CUDA_VISIBLE_DEVICES=--gpu, OMP_NUM_THREADS=1. One untimed warm-up call on 1 image per model first. Peak GPU memory and mean
         utilisation are sampled with nvidia-smi.
    CPU: CUDA_VISIBLE_DEVICES="" (no GPU usable), all cores for both models (nnUNetv2_predict -device cpu uses
         torch.set_num_threads(cpu_count()); OMP_NUM_THREADS is set to the same for nnDetection). nnDetection has no
         device flag: `-o inference_kwargs.device=cpu` is passed to its Predictor.

Images and models are copied to --work-dir (local disk); preprocessed data and predictions are deleted before each
call. Outputs (in -o): speed_results.csv (one row per device x model), speed_info.json (settings, hardware,
package versions), speed_cases.txt (images), logs/ (output of each call).

Usage: see run_speed_benchmark.sh

Author: Pierre-Louis Benveniste
"""

import argparse
import json
import os
import platform
import random
import shutil
import statistics
import subprocess
import threading
import time
from pathlib import Path

import pandas as pd

NNDET_TASK = "Task902_msLesionAgnostic"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images-folder", required=True, type=Path, help="nnU-Net imagesTs (<case>_0000.nii.gz)")
    p.add_argument("--nndet-model-dir", required=True, type=Path,
                   help="$det_models/Task902_msLesionAgnostic/RetinaUNetV001_D3V001_3d (must contain consolidated/)")
    p.add_argument("--nndet-dataset-json", type=Path, default=None,
                   help="nnDetection dataset.json (default: <nndet-model-dir>/../../../det_data/Task902_*/dataset.json)")
    p.add_argument("--nndet-bin", required=True, type=Path, help="bin/ of the nnDetection environment")
    p.add_argument("--nnunet-results", required=True, type=Path,
                   help="nnUNet_results root (containing Dataset902_*/) or the <trainer>__<plans>__<config> folder")
    p.add_argument("--nnunet-bin", required=True, type=Path, help="bin/ of the nnU-Net environment")
    p.add_argument("--nnunet-dataset", default="902")
    p.add_argument("--nnunet-trainer", default="nnUNetTrainerDiceCELoss_noSmooth_4000epochs_fromScratch")
    p.add_argument("--nnunet-plans", default="nnUNetResEncUNetL1x1x1_Model2_Plans")
    p.add_argument("--nnunet-config", default="3d_fullres")
    p.add_argument("--nnunet-checkpoint", default="checkpoint_best.pth")
    p.add_argument("--devices", nargs="+", default=["cuda", "cpu"], choices=["cuda", "cpu"])
    p.add_argument("-n", "--n-images", type=int, default=20)
    p.add_argument("--gpu", type=int, default=0, help="GPU index")
    p.add_argument("--num-processes", type=int, default=3, help="Preprocessing/export processes, same for both models")
    p.add_argument("--seed", type=int, default=42, help="Random seed for the image selection")
    p.add_argument("--work-dir", required=True, type=Path, help="Scratch folder on a local disk")
    p.add_argument("-o", "--output-folder", required=True, type=Path)
    return p.parse_args()


class GpuMonitor:
    """Samples memory.used (MiB) and utilization.gpu (%) of one GPU with nvidia-smi every 200 ms."""

    def __init__(self, gpu):
        self.cmd = ["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits", "-lms=200"]
        self.samples, self.proc, self.thread = [], None, None

    def __enter__(self):
        self.proc = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()
        return self

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.samples.append(tuple(float(v) for v in line.strip().split(",")))
            except ValueError:
                pass

    def __exit__(self, *exc):
        self.proc.terminate()
        self.proc.wait()
        self.thread.join(timeout=2)


def gpu_memory_used(gpu):
    out = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return float(out.strip())


def setup_nndet(args):
    """Self-contained det_data/det_models folders with the consolidated 5-fold model."""
    root = args.work_dir / "nndet"
    task_dir = root / "det_data" / NNDET_TASK
    model_dir = root / "det_models" / NNDET_TASK / args.nndet_model_dir.name / "consolidated"
    shutil.rmtree(root, ignore_errors=True)
    task_dir.mkdir(parents=True)
    model_dir.mkdir(parents=True)
    dataset_json = args.nndet_dataset_json or args.nndet_model_dir.parents[2] / "det_data" / NNDET_TASK / "dataset.json"
    shutil.copy2(dataset_json, task_dir / "dataset.json")
    source = args.nndet_model_dir / "consolidated"
    for f in ["config.yaml", "plan.pkl", "plan_inference.pkl"] + [f"model_fold{i}.ckpt" for i in range(5)]:
        shutil.copy2(source / f, model_dir / f)
    return root, task_dir, model_dir


def setup_nnunet(args):
    """Local copy of the nnU-Net model (dataset.json, plans.json, fold_*/checkpoint). Returns the local nnUNet_results."""
    model_name = f"{args.nnunet_trainer}__{args.nnunet_plans}__{args.nnunet_config}"
    src = args.nnunet_results
    if (src / "plans.json").exists():  # the trainer folder itself was given
        dataset_name = src.parent.name
    else:
        dataset_name = sorted(src.glob(f"Dataset{int(args.nnunet_dataset):03d}_*"))[0].name
        src = src / dataset_name / model_name
    local_results = args.work_dir / "nnunet_model"
    dst = local_results / dataset_name / model_name
    for f in ["dataset.json", "plans.json"] + [f"fold_{i}/{args.nnunet_checkpoint}" for i in range(5)]:
        if not (dst / f).exists():
            (dst / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src / f, dst / f)
    return local_results


def run_model(model, device, cases, args, ctx, tag):
    """One call of a model on a list of images. Returns the wall time (s)."""
    if device == "cuda":
        # nndet_predict refuses to start without OMP_NUM_THREADS; 1 as in the nnDetection install instructions
        # (nnUNetv2_predict also uses 1 torch thread on GPU)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.gpu), OMP_NUM_THREADS="1")
    else:
        threads = str(os.cpu_count())
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads)

    if model == "nnDetection":
        root, task_dir, model_dir = ctx["nndet"]
        in_dir = task_dir / "raw_splitted" / "imagesTs"
        for d in (task_dir / "raw_splitted", task_dir / "preprocessed", model_dir / "test_predictions"):
            shutil.rmtree(d, ignore_errors=True)
        env.update(det_data=str(root / "det_data"), det_models=str(root / "det_models"), det_num_threads="6",
                   det_verbose="0")
        cmd = [str(args.nndet_bin / "nndet_predict"), NNDET_TASK, args.nndet_model_dir.name, "--fold", "-1",
               "-npp", str(args.num_processes)]
        if device == "cpu":
            cmd += ["-o", "inference_kwargs.device=cpu"]
    else:
        root = args.work_dir / "nnunet_run"
        in_dir = root / "input"
        shutil.rmtree(root, ignore_errors=True)
        env.update(nnUNet_results=str(ctx["nnunet_results"]), nnUNet_raw=str(root), nnUNet_preprocessed=str(root))
        cmd = [str(args.nnunet_bin / "nnUNetv2_predict"), "-i", str(in_dir), "-o", str(root / "output"),
               "-d", args.nnunet_dataset, "-p", args.nnunet_plans, "-tr", args.nnunet_trainer,
               "-c", args.nnunet_config, "-f", "0", "1", "2", "3", "4", "-chk", args.nnunet_checkpoint,
               "-npp", str(args.num_processes), "-nps", str(args.num_processes), "-device", device]
    in_dir.mkdir(parents=True)
    for c in cases:
        os.link(ctx["images"] / f"{c}_0000.nii.gz", in_dir / f"{c}_0000.nii.gz")

    log_path = args.output_folder / "logs" / f"{model}_{device}_{tag}.log"
    with open(log_path, "w") as log:
        start = time.perf_counter()
        ret = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        elapsed = time.perf_counter() - start
    if ret.returncode != 0:
        raise RuntimeError(f"{model} on {device} failed, see {log_path}")
    return elapsed


def system_info(args):
    info = {"hostname": platform.node(), "n_cpus": os.cpu_count()}
    info["gpu"] = subprocess.run(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=name,driver_version",
                                  "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    try:
        info["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except (OSError, StopIteration):
        info["cpu"] = platform.processor()
    for key, bin_dir, pkgs in (("nndet_env", args.nndet_bin, ["nndet", "torch"]),
                               ("nnunet_env", args.nnunet_bin, ["nnunetv2", "torch"])):
        out = subprocess.run([str(bin_dir / "python"), "-m", "pip", "show", *pkgs], capture_output=True, text=True).stdout
        names = [l.split(":", 1)[1].strip() for l in out.splitlines() if l.startswith("Name:")]
        versions = [l.split(":", 1)[1].strip() for l in out.splitlines() if l.startswith("Version:")]
        info[key] = dict(zip(names, versions))
    return info


def main():
    args = parse_args()
    args.output_folder = args.output_folder.resolve()
    (args.output_folder / "logs").mkdir(parents=True, exist_ok=True)
    args.work_dir = args.work_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)

    # Image selection and local copies of the images and models
    all_cases = sorted(p.name[: -len("_0000.nii.gz")] for p in args.images_folder.glob("*_0000.nii.gz"))
    cases = sorted(random.Random(args.seed).sample(all_cases, min(args.n_images, len(all_cases))))
    (args.output_folder / "speed_cases.txt").write_text("\n".join(cases) + "\n")
    images = args.work_dir / "images"
    images.mkdir(exist_ok=True)
    for c in cases:
        if not (images / f"{c}_0000.nii.gz").exists():
            shutil.copy2(args.images_folder / f"{c}_0000.nii.gz", images / f"{c}_0000.nii.gz")
    print("Copying the models to the work dir ...")
    ctx = {"images": images, "nndet": setup_nndet(args), "nnunet_results": setup_nnunet(args)}
    print(f"{len(cases)} images, devices: {' then '.join(args.devices)}")

    rows = []
    for device in args.devices:
        for model in ("nnDetection", "nnUNet"):
            if device == "cuda":
                print(f"[{device}] {model}: warm-up (1 image, not timed) ...", flush=True)
                run_model(model, device, cases[:1], args, ctx, "warmup")
            print(f"[{device}] {model}: {len(cases)} images ...", flush=True)
            row = {"device": device, "model": model, "n_images": len(cases)}
            if device == "cuda":
                baseline = gpu_memory_used(args.gpu)
                with GpuMonitor(args.gpu) as mon:
                    elapsed = run_model(model, device, cases, args, ctx, "timed")
                if mon.samples:
                    row["gpu_peak_mem_mib"] = max(m for m, _ in mon.samples) - baseline
                    row["gpu_mean_util_pct"] = statistics.mean(u for _, u in mon.samples)
            else:
                elapsed = run_model(model, device, cases, args, ctx, "timed")
            row.update(wall_time_s=elapsed, time_per_image_s=elapsed / len(cases))
            rows.append(row)
            pd.DataFrame(rows).to_csv(args.output_folder / "speed_results.csv", index=False)  # save as we go
            print(f"[{device}] {model}: {elapsed:.0f} s in total, {elapsed / len(cases):.1f} s per image", flush=True)

    with open(args.output_folder / "speed_info.json", "w") as f:
        json.dump({"settings": {k: str(v) for k, v in vars(args).items()}, "system": system_info(args)}, f, indent=2)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Saved {args.output_folder / 'speed_results.csv'}")


if __name__ == "__main__":
    main()
