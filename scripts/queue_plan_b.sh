#!/usr/bin/env bash
# SignBridge-AI - plan B (slow laptop): finish BiLSTM 5 folds, keep Transformer at fold 0,
# then run every final evaluation, then the pose+RGB fusion experiment on fold 0.
#   nohup bash scripts/queue_plan_b.sh > queue_plan_b_log.txt 2>&1 &
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export TF_CPP_MIN_LOG_LEVEL=2
log() { echo "[$(date '+%F %T')] $*"; }

log "waiting for all BiLSTM folds to finish"
while pgrep -f "run-name pose_[b]ilstm_aug" >/dev/null; do sleep 60; done

log "test evaluation: BiLSTM (5 folds + 5-fold ensemble)"
python -u src/evaluation/evaluate_cslr.py --run pose_bilstm_aug
log "test evaluation: Transformer (fold 0)"
python -u src/evaluation/evaluate_cslr.py --run pose_transformer_aug
log "test evaluation: ensemble of 5 BiLSTM + Transformer fold 0"
python -u src/evaluation/ensemble_runs.py --runs pose_bilstm_aug pose_transformer_aug --name bilstm5+transformer1
log "error analysis and figures"
python -u src/analysis/error_analysis.py --run pose_bilstm_aug
python -u src/analysis/error_analysis.py --run pose_transformer_aug
python -u src/analysis/make_results.py
log "MAIN RESULTS DONE"

log "fusion pose+rgb, fold 0"
python -u src/training/train_cslr.py --features pose+rgb --fold 0 --cache --center-input --input-dropout 0.3 \
  --augment --velocity --canonical-hand --epochs 80 --patience 15 --resume --run-name fusion_bilstm_aug
python -u src/analysis/make_results.py
log "QUEUE DONE"
