"""
Convert an nnU-Net dataset (DatasetXXX_Name folder, binary MS lesion masks) into an nnDetection task
(TaskXXX_Name folder) so that a lesion detection model can be trained with nnDetection.

What it does:
- Images (imagesTr, imagesTs; every _XXXX channel) are copied unchanged: the case names are kept identical
  to the nnU-Net ones, so predictions of both frameworks can be compared case by case.
- Labels (labelsTr, labelsTs) are binarized (> 0) and split into lesion instances with a 3D
  connected-component analysis. Each instance gets a unique id (1..N) and the `<case>.json` file assigns
  all of them to class 0 ("lesion"), as required by nnDetection.
  The default connectivity (6, i.e. face neighbours) is the one of scipy.ndimage.label, which is the
  definition of a lesion used in the MSJ 2026 paper evaluation (evaluation/utils.py). nnDetection's own
  nndet_seg2det uses 26-connectivity: use --connectivity 26 to reproduce it.
- Label headers: nnDetection requires image and label headers to match almost exactly. Labels whose
  header differs only slightly from the image (e.g. direction cosines ~1e-3 apart after SCT processing,
  see --direction-tol) are written with the image geometry (voxels unchanged); larger differences are
  reported as errors. The label is written with a copy of the image NIfTI header, then the files are read
  back and checked with nnDetection's own criterion. Failed cases are listed in conversion_errors.txt and
  leave no output.
- dataset.json (nnDetection format) is written, and conversion_dict.json is copied if present.
- Optionally (--nnunet-splits), the nnU-Net splits_final.json is converted into nnDetection's
  preprocessed/splits_final.pkl so that both models are trained/validated on the same 5 folds.

Output structure:
    <det_data>/Task<number>_<name>/
        dataset.json
        conversion_dict.json            (copied from the nnU-Net dataset if it exists)
        conversion_summary.csv          (number of lesions per case)
        raw_splitted/{imagesTr,labelsTr,imagesTs,labelsTs}
        preprocessed/splits_final.{pkl,json}   (only with --nnunet-splits)

Arguments:
    -i, --input: Path to the nnU-Net dataset folder (e.g. nnUNet_raw/Dataset902_msLesionAgnostic)
    -o, --output: Path to the nnDetection data folder (the folder `det_data` points to)
    --task-number: nnDetection task number (default: same number as the nnU-Net dataset)
    --task-name: nnDetection task name (default: same name as the nnU-Net dataset)
    --connectivity: Connectivity used to split masks into lesions (6, 18 or 26; default 6)
    --min-vol: Minimum lesion volume in voxels kept in the training labels (default 0: keep all)
    --direction-tol: Max difference of direction cosines accepted between image and label (default 1e-2)
    --nnunet-splits: Path to the nnU-Net splits_final.json to reuse the same folds
    -n, --num-workers: Number of parallel workers

Example:
    python convert_nnunet_to_nndet.py -i nnUNet_raw/Dataset902_msLesionAgnostic -o $det_data \
        --nnunet-splits nnUNet_preprocessed/Dataset902_msLesionAgnostic/splits_final.json

Author: Pierre-Louis Benveniste
"""

import argparse
import json
import pickle
import re
import shutil
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage
from tqdm import tqdm

# nnU-Net image files are named <case_id>_<4-digit channel>.nii.gz; labels are <case_id>.nii.gz
CHANNEL_RE = re.compile(r"^(?P<case>.+)_(?P<channel>\d{4})\.nii\.gz$")
SPLITS = [("imagesTr", "labelsTr"), ("imagesTs", "labelsTs")]
CONNECTIVITY_TO_RANK = {6: 1, 18: 2, 26: 3}


def parse_args():
    p = argparse.ArgumentParser(description="Convert an nnU-Net lesion dataset to the nnDetection format")
    p.add_argument("-i", "--input", required=True, type=Path, help="nnU-Net dataset folder (DatasetXXX_Name)")
    p.add_argument("-o", "--output", required=True, type=Path, help="nnDetection data folder (det_data)")
    p.add_argument("--task-number", type=int, default=None, help="Task number (default: nnU-Net dataset number)")
    p.add_argument("--task-name", type=str, default=None, help="Task name (default: nnU-Net dataset name)")
    p.add_argument("--connectivity", type=int, choices=[6, 18, 26], default=6,
                   help="Connectivity used to split masks into lesions (default 6, as in the MSJ paper)")
    p.add_argument("--min-vol", type=int, default=0,
                   help="Minimum lesion volume (voxels) kept in the labels (default 0: keep all lesions)")
    p.add_argument("--nnunet-splits", type=Path, default=None,
                   help="nnU-Net splits_final.json, converted to nnDetection's splits_final.pkl")
    p.add_argument("--direction-tol", type=float, default=1e-2,
                   help="Max absolute difference of direction cosines accepted between image and label "
                        "(default 1e-2, ~0.6 degree); the label is then written with the image geometry")
    p.add_argument("-n", "--num-workers", type=int, default=8, help="Number of parallel workers")
    return p.parse_args()


def resolve_task_name(input_dir, task_number, task_name):
    """Build Task<number>_<name> from the nnU-Net folder name (Dataset<number>_<name>) unless overridden."""
    match = re.match(r"^Dataset(?P<number>\d+)_(?P<name>.+)$", input_dir.name)
    if task_number is None or task_name is None:
        if match is None:
            raise ValueError(f"Cannot infer the task number/name from {input_dir.name}: "
                             f"please provide --task-number and --task-name")
        task_number = task_number if task_number is not None else int(match["number"])
        task_name = task_name if task_name is not None else match["name"]
    # nnDetection splits paths/names on '.' and resolves tasks with the first '_'
    if "." in task_name or "_" in task_name:
        raise ValueError(f"Task name '{task_name}' must not contain '.' or '_'")
    return f"Task{task_number:03d}_{task_name}"


def find_cases(images_dir):
    """Return {case_id: [channel paths]}."""
    cases = defaultdict(list)
    for path in sorted(images_dir.glob("*.nii.gz")):
        match = CHANNEL_RE.match(path.name)
        if match is None:
            tqdm.write(f"  Skipping {path.name}: no _XXXX channel suffix")
            continue
        cases[match["case"]].append(path)
    return dict(cases)


def compare_grids(image, label, image_name, label_name, direction_tol):
    """
    Compare the voxel grids of an image and its label.

    nnDetection (nndet_prep --full_check) requires image and label headers to match almost exactly
    (np.allclose with default tolerances). nnU-Net labels can differ from their image by tiny header
    differences (e.g. direction ~1e-3 from qform/sform precision after SCT processing) while the voxel
    arrays are aligned. Such small differences are accepted here (the label is then written with the
    image geometry); larger ones raise an error, as they would indicate a real misalignment.

    Tolerances: same size, spacing within 0.1% (relative), origin within half the smallest voxel size,
    direction cosines within `direction_tol` (absolute).

    Returns the maximum absolute differences of spacing, origin and direction.
    """
    if image.GetSize() != label.GetSize():
        raise ValueError(f"Size mismatch between {image_name} {image.GetSize()} and {label_name} {label.GetSize()}")
    spacing = np.asarray(image.GetSpacing())
    diffs = {
        "spacing_diff": float(np.max(np.abs(spacing - np.asarray(label.GetSpacing())))),
        "origin_diff": float(np.max(np.abs(np.asarray(image.GetOrigin()) - np.asarray(label.GetOrigin())))),
        "direction_diff": float(np.max(np.abs(np.asarray(image.GetDirection()) - np.asarray(label.GetDirection())))),
    }
    tolerances = {"spacing_diff": 1e-3 * spacing.min(), "origin_diff": 0.5 * spacing.min(),
                  "direction_diff": direction_tol}
    for key, tol in tolerances.items():
        if diffs[key] > tol:
            raise ValueError(f"{key.split('_')[0].capitalize()} mismatch between {image_name} and {label_name}: "
                             f"max difference {diffs[key]:.3g} > tolerance {tol:.3g}\n"
                             f"  image: spacing {image.GetSpacing()} origin {image.GetOrigin()} "
                             f"direction {image.GetDirection()}\n"
                             f"  label: spacing {label.GetSpacing()} origin {label.GetOrigin()} "
                             f"direction {label.GetDirection()}")
    return diffs


def label_to_instances(mask, connectivity, min_vol):
    """Split a binary mask into consecutive instance ids, dropping instances smaller than min_vol voxels."""
    structure = ndimage.generate_binary_structure(3, CONNECTIVITY_TO_RANK[connectivity])
    labeled, n = ndimage.label(mask, structure=structure)
    if n == 0:
        return labeled.astype(np.uint16), 0, 0
    volumes = np.bincount(labeled.ravel())[1:]
    keep = np.flatnonzero(volumes >= max(min_vol, 1)) + 1
    instances = np.zeros(labeled.shape, dtype=np.uint16)
    for new_id, old_id in enumerate(keep, start=1):
        instances[labeled == old_id] = new_id
    return instances, len(keep), n - len(keep)


def nndet_geometry_check(paths):
    """nnDetection's own check (nndet.utils.check._check_itk_params): np.allclose with default tolerances."""
    imgs = [sitk.ReadImage(str(p)) for p in paths]
    for path, img in zip(paths[1:], imgs[1:]):
        if img.GetSize() != imgs[0].GetSize():
            raise ValueError(f"Written files {path.name} and {paths[0].name} have different sizes")
        for attr in ("GetOrigin", "GetDirection", "GetSpacing"):
            if not np.allclose(np.asarray(getattr(imgs[0], attr)()), np.asarray(getattr(img, attr)())):
                raise ValueError(f"Written files {path.name} and {paths[0].name} still have a different "
                                 f"{attr[3:].lower()} for nnDetection: {getattr(imgs[0], attr)()} vs "
                                 f"{getattr(img, attr)()}")


def write_label_with_image_header(instances, image_path, target):
    """
    Write the instance label with a copy of the image NIfTI header (only the data type changes).

    The label must not be written with SimpleITK from the image geometry: SimpleITK (ITK <= 5.1, as pinned
    by nnDetection) keeps the sform of an image read from file but writes a new image with a qform only.
    sform (may hold a small shear) and qform (pure rotation) do not decode to exactly the same direction,
    and nnDetection's strict check (nndet_prep --full_check) then rejects the pair. With identical header
    geometry fields, every reader decodes the same geometry for the image and the label.
    """
    image = nib.load(str(image_path))
    header = image.header.copy()
    shape = header.get_data_shape()
    # nibabel arrays are (x, y, z) while SimpleITK arrays are (z, y, x)
    data = instances.transpose().reshape(shape)
    header.set_data_dtype(np.uint16)
    out = nib.Nifti1Image(data.astype(np.uint16), None, header=header)
    out.header.set_slope_inter(1.0, 0.0)
    nib.save(out, str(target))


def convert_case(case_id, image_paths, label_path, out_images, out_labels, connectivity, min_vol, direction_tol):
    """
    Copy the image channels (unchanged) and write the instance label + json of one case.

    The label is written with a copy of the image header (see write_label_with_image_header). The written
    files are read back and checked with nnDetection's criterion. On failure, every output of the case is
    removed so that no image is left without its label.
    """
    image_targets = [out_images / p.name for p in image_paths]
    outputs = list(image_targets)
    if label_path is not None:
        outputs += [out_labels / f"{case_id}.nii.gz", out_labels / f"{case_id}.json"]
    try:
        result = {"case": case_id, "n_lesions": None, "n_removed": None}
        for path, target in zip(image_paths, image_targets):
            shutil.copyfile(path, target)

        if label_path is not None:
            image_itk = sitk.ReadImage(str(image_paths[0]))
            label_itk = sitk.ReadImage(str(label_path))
            diffs = compare_grids(image_itk, label_itk, image_paths[0].name, label_path.name, direction_tol)
            mask = sitk.GetArrayFromImage(label_itk) > 0
            instances, n_kept, n_removed = label_to_instances(mask, connectivity, min_vol)
            write_label_with_image_header(instances, image_paths[0], outputs[len(image_targets)])
            with open(outputs[len(image_targets) + 1], "w") as f:
                json.dump({"instances": {str(i): 0 for i in range(1, n_kept + 1)}}, f, indent=4)
            # The written label must contain exactly the computed instances
            written = sitk.GetArrayFromImage(sitk.ReadImage(str(outputs[len(image_targets)])))
            if not np.array_equal(written, instances):
                raise ValueError(f"Written label of {case_id} does not match the computed instances")
            result.update({"n_lesions": n_kept, "n_removed": n_removed, **diffs})

        nndet_geometry_check([p for p in outputs if p.name.endswith(".nii.gz")])
        return result
    except Exception:
        for target in outputs:
            if target.exists() or target.is_symlink():
                target.unlink()
        raise


def convert_splits(nnunet_splits, train_cases, preprocessed_dir):
    """nnU-Net v2 splits_final.json (list of {train, val}) -> nnDetection preprocessed/splits_final.pkl."""
    with open(nnunet_splits, "r") as f:
        splits = json.load(f)
    splits = [{"train": sorted(s["train"]), "val": sorted(s["val"])} for s in splits]
    for fold, s in enumerate(splits):
        missing = (set(s["train"]) | set(s["val"])) - set(train_cases)
        if missing:
            raise ValueError(f"Fold {fold} of {nnunet_splits} contains {len(missing)} cases not found in "
                             f"imagesTr, e.g. {sorted(missing)[:5]}")
    preprocessed_dir.mkdir(parents=True, exist_ok=True)
    with open(preprocessed_dir / "splits_final.pkl", "wb") as f:
        pickle.dump(splits, f)
    with open(preprocessed_dir / "splits_final.json", "w") as f:
        json.dump(splits, f, indent=4)
    print(f"Wrote {len(splits)} folds to {preprocessed_dir / 'splits_final.pkl'}")


def main():
    args = parse_args()
    input_dir = args.input.resolve()
    task = resolve_task_name(input_dir, args.task_number, args.task_name)
    task_dir = args.output.resolve() / task
    raw_splitted = task_dir / "raw_splitted"
    if "." in str(task_dir):
        print(f"WARNING: nnDetection splits names on '.', avoid dots in the path {task_dir}")

    # Channel names from the nnU-Net dataset.json (nnDetection modalities start at 0 too)
    modalities = {"0": "MRI"}
    nnunet_json = input_dir / "dataset.json"
    if nnunet_json.exists():
        with open(nnunet_json, "r") as f:
            modalities = {str(k): v for k, v in json.load(f).get("channel_names", modalities).items()}

    summary, failures, train_cases, has_test_labels = [], [], [], False
    for images_name, labels_name in SPLITS:
        images_dir, labels_dir = input_dir / images_name, input_dir / labels_name
        if not images_dir.exists():
            print(f"No {images_name} folder in {input_dir}: skipped")
            continue
        cases = find_cases(images_dir)
        n_channels = {len(v) for v in cases.values()}
        if n_channels != {len(modalities)}:
            raise ValueError(f"{images_name}: found {n_channels} channel(s) per case, expected {len(modalities)}")

        out_images, out_labels = raw_splitted / images_name, raw_splitted / labels_name
        out_images.mkdir(parents=True, exist_ok=True)
        has_labels = labels_dir.exists()
        if has_labels:
            out_labels.mkdir(parents=True, exist_ok=True)
        elif images_name == "imagesTr":
            raise ValueError(f"{labels_dir} is required for training")
        if images_name == "imagesTr":
            train_cases = list(cases)
        else:
            has_test_labels = has_labels

        with ProcessPoolExecutor(max_workers=args.num_workers) as pool:
            futures = {}
            for case_id, image_paths in cases.items():
                label_path = labels_dir / f"{case_id}.nii.gz" if has_labels else None
                if label_path is not None and not label_path.exists():
                    raise FileNotFoundError(f"Missing label {label_path}")
                futures[pool.submit(convert_case, case_id, image_paths, label_path, out_images, out_labels,
                                    args.connectivity, args.min_vol, args.direction_tol)] = case_id
            for future in tqdm(as_completed(futures), total=len(futures), desc=images_name):
                try:
                    summary.append({"split": images_name, **future.result()})
                except Exception as e:
                    failures.append((images_name, futures[future], str(e)))
                    tqdm.write(f"  FAILED {images_name}/{futures[future]}: {str(e).splitlines()[0]}")

    if failures:
        error_file = task_dir / "conversion_errors.txt"
        with open(error_file, "w") as f:
            for split, case_id, msg in sorted(failures):
                f.write(f"{split}/{case_id}: {msg}\n\n")
        raise SystemExit(f"\n{len(failures)} case(s) failed (no output written for them), details in {error_file}. "
                         f"Fix them (or raise --direction-tol if the differences are only header precision) "
                         f"and re-run; dataset.json and the splits are written only when every case succeeds.")

    # nnDetection dataset.json
    dataset = {
        "task": task,
        "name": task.split("_", 1)[1],
        "dim": 3,
        "target_class": None,
        "test_labels": has_test_labels,
        "labels": {"0": "lesion"},
        "modalities": modalities,
    }
    with open(task_dir / "dataset.json", "w") as f:
        json.dump(dataset, f, indent=4)

    # Keep the mapping to the original images (used by the evaluation to retrieve contrast/site)
    if (input_dir / "conversion_dict.json").exists():
        shutil.copyfile(input_dir / "conversion_dict.json", task_dir / "conversion_dict.json")

    if args.nnunet_splits is not None:
        convert_splits(args.nnunet_splits, train_cases, task_dir / "preprocessed")

    # Summary
    df = pd.DataFrame(summary).sort_values(["split", "case"])
    df.to_csv(task_dir / "conversion_summary.csv", index=False)
    print(f"\nnnDetection task written to {task_dir}")
    for split, sub in df.groupby("split"):
        line = f"  {split}: {len(sub)} cases"
        if sub["n_lesions"].notna().any():
            line += f", {int(sub['n_lesions'].sum())} lesions, {int((sub['n_lesions'] == 0).sum())} cases without lesion"
            if args.min_vol > 0:
                line += f", {int(sub['n_removed'].sum())} lesions < {args.min_vol} voxels removed"
            differ = (sub["direction_diff"] > 1e-6) | (sub["origin_diff"] > 1e-4) | (sub["spacing_diff"] > 1e-6)
            if differ.any():
                line += (f"\n    {int(differ.sum())} label(s) had slightly different headers than their image "
                         f"(max direction diff {sub['direction_diff'].max():.2g}, origin diff "
                         f"{sub['origin_diff'].max():.2g} mm): written with the image geometry "
                         f"(see conversion_summary.csv)")
        print(line)


if __name__ == "__main__":
    main()
