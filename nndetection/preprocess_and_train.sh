#!/bin/bash
#
# Convert the nnU-Net lesion dataset to nnDetection, then plan/preprocess, train the 5 folds,
# consolidate them (with the empirical box-parameter sweep) and predict the imagesTs set.
#
# Usage:
#   bash preprocess_and_train.sh all                # every stage, folds trained one after the other
#   bash preprocess_and_train.sh convert            # nnU-Net dataset -> nnDetection task
#   bash preprocess_and_train.sh prep               # planning + preprocessing + unpacking
#   bash preprocess_and_train.sh copy_local         # copy the preprocessed data to det_data_train (local disk)
#   bash preprocess_and_train.sh train 0 [GPU]      # train one fold (run 0..4, e.g. one GPU per fold)
#   bash preprocess_and_train.sh consolidate        # gather the 5 folds + sweep box parameters
#   bash preprocess_and_train.sh predict            # predict imagesTs with the 5-fold ensemble + nnDetection eval
#
# Requires an environment with nnDetection installed (see nnDetection/README.md; check with `nndet_env`)
# and a GPU for planning (nnDetection estimates the VRAM live) and training.
# Edit the paths below before running. Avoid '.' in all paths (nnDetection splits names on '.').
#
# Author: Pierre-Louis Benveniste

set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------------------------------------------
# Paths and parameters (edit these)
# ---------------------------------------------------------------------------------------------------
# nnU-Net dataset used to train the segmentation model (its imagesTs is the test set of the comparison)
nnunet_dataset="/data/users/pierrelouis/ms-lesion-agnostic/202612_detection/data/Dataset902_msLesionAgnostic"
# nnU-Net splits, so that nnDetection uses the same 5 folds (leave empty to let nnDetection create its own)
nnunet_splits="/data/users/pierrelouis/ms-lesion-agnostic/202612_detection/data/splits_final.json"

# nnDetection folders
export det_data="/data/users/pierrelouis/ms-lesion-agnostic/202612_detection/data/det_data"
export det_models="/data/users/pierrelouis/ms-lesion-agnostic/202612_detection/data/det_models"
# Optional local copy of det_data used only by the `train` stage (training reads random patches from
# every case; on a network disk (NFS) this is I/O-bound). Fill it with the `copy_local` stage.
# Leave empty to train from det_data.
det_data_train="/tmp/plbenveniste/det_data"
export det_num_threads=7    # augmentation processes per training (at least 6); 7 x 4 parallel folds fits 32 cores
export det_verbose=1
export OMP_NUM_THREADS=1    # required by nnDetection (batchgenerators multiprocessing)

task_number=902
task_name="msLesionAgnostic"
task="Task${task_number}_${task_name}"
plan="D3V001_3d"                        # default plan created by nndet_prep
model="RetinaUNetV001_${plan}"
num_folds=5
num_processes=16                         # processes for cropping/analysis (nndet_prep -np) and unpacking
num_processes_preprocessing=8            # processes for resampling (nndet_prep -npp); 3 is safe with ~64GB RAM, kronos has 503GB
connectivity=26                          # lesion definition used for the conversion (6 = scipy default, as in the MSJ paper)

# ---------------------------------------------------------------------------------------------------
stage="${1:-all}"

echo "Date:     $(date)"
echo "Hostname: $(hostname)"
echo "Stage:    ${stage}"

convert() {
    echo ""
    echo "Converting ${nnunet_dataset} to nnDetection task ${task} ..."
    splits_arg=()
    if [ -n "${nnunet_splits}" ]; then
        splits_arg=(--nnunet-splits "${nnunet_splits}")
    fi
    python "${SCRIPT_DIR}/convert_nnunet_to_nndet.py" -i "${nnunet_dataset}" -o "${det_data}" \
        --task-number "${task_number}" --task-name "${task_name}" --connectivity "${connectivity}" \
        "${splits_arg[@]}"
}

prep() {
    echo ""
    echo "Planning and preprocessing ${task} ..."
    nndet_prep "${task_number}" --full_check -np "${num_processes}" -npp "${num_processes_preprocessing}"

    echo ""
    echo "Unpacking the preprocessed data ..."
    nndet_unpack "${det_data}/${task}/preprocessed/${plan}/imagesTr" "${num_processes}"
}

train_fold() {
    local fold="$1"
    local gpu="${2:-0}"
    if [ -z "${fold}" ]; then
        echo "Usage: bash preprocess_and_train.sh train <fold> [gpu]"
        exit 1
    fi
    local data="${det_data_train:-${det_data}}"
    if [ ! -f "${data}/${task}/preprocessed/${plan}.pkl" ]; then
        echo "No preprocessed data in ${data}/${task} (run the prep stage, or copy_local if det_data_train is set)"
        exit 1
    fi
    echo ""
    echo "Training ${model} fold ${fold} on GPU ${gpu} with data from ${data} (with box-parameter sweep on the validation set) ..."
    CUDA_VISIBLE_DEVICES="${gpu}" det_data="${data}" nndet_train "${task_number}" -o "exp.fold=${fold}" --sweep
}

copy_local() {
    if [ -z "${det_data_train}" ]; then
        echo "Set det_data_train (a folder on a local disk) at the top of this script first"
        exit 1
    fi
    # Training reads dataset.json and preprocessed/ (the unpacked .npy images; their .npz copies are not needed).
    # The labelsTr/*_boxes_gt.npz files ARE needed by the sweep and the evaluation, so only imagesTr/*.npz is skipped
    echo ""
    echo "Copying the preprocessed data of ${task} to ${det_data_train} ..."
    mkdir -p "${det_data_train}/${task}"
    cp "${det_data}/${task}/dataset.json" "${det_data_train}/${task}/"
    rsync -a --info=progress2 --exclude='imagesTr/*.npz' "${det_data}/${task}/preprocessed" "${det_data_train}/${task}/"
    du -sh "${det_data_train}/${task}"
}

consolidate() {
    echo ""
    echo "Consolidating the ${num_folds} folds of ${model} (sweep of the box parameters across folds) ..."
    nndet_consolidate "${task_number}" "${model}" --num_folds "${num_folds}" --sweep_boxes
}

predict() {
    local gpu="${1:-0}"
    echo ""
    echo "Predicting imagesTs with the consolidated ${model} ..."
    CUDA_VISIBLE_DEVICES="${gpu}" nndet_predict "${task_number}" "${model}" --fold -1

    # nnDetection's own box metrics (AP@IoU0.1, FROC, ...) on the test set: needs labelsTs
    echo ""
    echo "Running nnDetection's evaluation of the test predictions ..."
    nndet_eval "${task_number}" "${model}" -1 --test --boxes --analyze_boxes

    echo ""
    echo "Test predictions:   ${det_models}/${task}/${model}/consolidated/test_predictions"
    echo "Val predictions:    ${det_models}/${task}/${model}/consolidated/val_predictions"
    echo "nnDetection scores: ${det_models}/${task}/${model}/consolidated/test_results/results_boxes.json"
}

case "${stage}" in
    convert)     convert ;;
    prep)        prep ;;
    copy_local)  copy_local ;;
    train)       train_fold "$2" "$3" ;;
    consolidate) consolidate ;;
    predict)     predict "$2" ;;
    all)
        convert
        prep
        for fold in $(seq 0 $((num_folds - 1))); do
            train_fold "${fold}" "${2:-0}"
        done
        consolidate
        predict "${2:-0}"
        ;;
    *)
        echo "Unknown stage '${stage}' (expected: all, convert, prep, copy_local, train, consolidate, predict)"
        exit 1
        ;;
esac

echo "Done: $(date)"
