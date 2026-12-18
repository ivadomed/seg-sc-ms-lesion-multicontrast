#!/bin/bash
# Inference speed nnDetection vs nnU-Net (model 240) on kronos: 20 test images, 5-fold ensembles with TTA
# (setting of the test results), on GPU then on CPU. Results in 202612_detection/results/speed/speed_results.csv.
#
# Set the paths below, then run when nothing else uses the machine (the CPU part uses all cores):
#   screen -S speed
#   bash run_speed_benchmark.sh 2>&1 | tee speed_benchmark.log
#
# Author: Pierre-Louis Benveniste

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DATA=/data/users/pierrelouis/ms-lesion-agnostic/202612_detection/data
IMAGES=$DATA/Dataset902_msLesionAgnostic/imagesTs
NNDET_MODEL_DIR=$DATA/det_models/Task902_msLesionAgnostic/RetinaUNetV001_D3V001_3d
NNDET_BIN=$HOME/miniconda3/envs/nndet/bin                  # bin/ of the nnDetection environment
NNUNET_BIN=$HOME/miniconda3/envs/venv_palette/bin          # bin/ of the nnU-Net environment
NNUNET_RESULTS=$HOME/net/ms-lesion-agnostic/202612_palette_trainings/final_ms_model_240
GPU=0
WORK_DIR=/tmp/$USER/speed_benchmark                         # local disk
RESULTS=$(cd "$SCRIPT_DIR/../../.." && pwd)/results         # 202612_detection/results

for f in "$IMAGES" "$NNDET_MODEL_DIR/consolidated" "$NNDET_BIN/nndet_predict" "$NNUNET_BIN/nnUNetv2_predict" \
         "$NNUNET_RESULTS"; do
    [ -e "$f" ] || { echo "Not found: $f (fix the paths at the top of $0)" >&2; exit 1; }
done

"$NNDET_BIN/python" "$SCRIPT_DIR/benchmark_inference_speed.py" \
    --images-folder "$IMAGES" \
    --nndet-model-dir "$NNDET_MODEL_DIR" --nndet-bin "$NNDET_BIN" \
    --nnunet-results "$NNUNET_RESULTS" --nnunet-bin "$NNUNET_BIN" \
    --devices cuda cpu -n 20 --gpu "$GPU" \
    --work-dir "$WORK_DIR" -o "$RESULTS/speed"
