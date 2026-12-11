#!/usr/bin/env bash
# SignBridge-AI - final queue: Transformer on folds 1-4, then every final evaluation.
# Two chains run side by side (never more than 2 trainings at once, so RAM stays safe).
#   nohup bash scripts/queue_final.sh <pid of BiLSTM fold-2/4 chain> <pid of BiLSTM fold-3 chain> > queue_final_log.txt 2>&1 &
# Every training uses --resume: if the laptop stops, run the script again (without pids) and it continues.
set -u
cd "$(dirname "$0")/.."
source .venv/bin/activate
export TF_CPP_MIN_LOG_LEVEL=2
PID_A=${1:-}
PID_B=${2:-}
TRANS="python -u src/training/train_cslr.py --features pose --seq transformer --lr 5e-4 --augment --velocity --canonical-hand --epochs 80 --patience 15 --resume --run-name pose_transformer_aug"
log() { echo "[$(date '+%F %T')] $*"; }
wait_pid() { [ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 60; done; }

( wait_pid "$PID_A"; for k in 1 2; do log "chain A: transformer fold $k"; $TRANS --fold $k; done ) > queue_chain_a_log.txt 2>&1 &
CA=$!
( wait_pid "$PID_B"; for k in 3 4; do log "chain B: transformer fold $k"; $TRANS --fold $k; done ) > queue_chain_b_log.txt 2>&1 &
CB=$!
log "waiting for chains A ($CA) and B ($CB)"
wait $CA $CB

# make sure no BiLSTM training is still running (e.g. when restarted without pids)
while pgrep -f "run-name pose_[b]ilstm_aug" >/dev/null; do sleep 60; done

log "test evaluation: BiLSTM (5 folds + ensemble)"
python -u src/evaluation/evaluate_cslr.py --run pose_bilstm_aug
log "test evaluation: Transformer (5 folds + ensemble)"
python -u src/evaluation/evaluate_cslr.py --run pose_transformer_aug
log "test evaluation: BiLSTM + Transformer ensemble (10 models)"
python -u src/evaluation/ensemble_runs.py --runs pose_bilstm_aug pose_transformer_aug --name bilstm+transformer
log "error analysis and figures"
python -u src/analysis/error_analysis.py --run pose_bilstm_aug
python -u src/analysis/error_analysis.py --run pose_transformer_aug
python -u src/analysis/make_results.py
log "QUEUE DONE"
