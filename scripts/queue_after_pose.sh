#!/usr/bin/env bash
# SignBridge-AI - run the remaining jobs one at a time, so RAM (7.6 GB in WSL) never runs out.
# Start from the project root:  nohup bash scripts/queue_after_pose.sh > queue_log.txt 2>&1 &
# Every training step uses --resume: if the laptop stops, run this script again and it continues.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export TF_CPP_MIN_LOG_LEVEL=2
T="python -u src/training/train_cslr.py"
AUG="--augment --velocity --canonical-hand --epochs 80 --patience 15 --resume"

wait_for() {  # wait while a process matching the pattern exists ([x] trick avoids matching ourselves)
  while pgrep -f "$1" >/dev/null; do sleep 60; done
}

echo "[$(date '+%F %T')] waiting for pose_bilstm_aug and pose_transformer_aug training to finish"
wait_for "run-name pose_[b]ilstm_aug"
wait_for "run-name pose_[t]ransformer_aug"

echo "[$(date '+%F %T')] final test evaluation: pose_bilstm_aug (5 folds + ensemble)"
python -u src/evaluation/evaluate_cslr.py --run pose_bilstm_aug

echo "[$(date '+%F %T')] fusion pose+rgb, fold 0 (runs alone: it keeps RGB features in RAM)"
$T --features pose+rgb --fold 0 --cache --center-input --input-dropout 0.3 $AUG --run-name fusion_bilstm_aug

echo "[$(date '+%F %T')] updating results tables and figures"
python -u src/analysis/make_results.py
echo "[$(date '+%F %T')] QUEUE DONE"
