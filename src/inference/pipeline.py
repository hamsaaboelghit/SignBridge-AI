"""
SignBridge-AI - Inference pipeline shared by the demo app.

Uses exactly the same preprocessing as training:
  * video -> RGB frames resampled to 30 fps -> 224x224 -> frozen EfficientNetB0 -> (T, 1280)
    (imported from src/features/extract_rgb_features.py, not re-implemented)
  * stored dataset features for test-set samples (pose / rgb / pose+rgb)
  * CSLR model rebuilt from a run's config.json + best.weights.h5, greedy CTC decoding
  * blank penalty for that fold (tuned on validation by tune_blank.py), if available
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "features"))
from evaluation.evaluate_cslr import load_model  # noqa: E402
from evaluation.metrics import corpus_metrics  # noqa: E402
from extract_rgb_features import SIZE, read_frames  # noqa: E402
from models.cslr import greedy_decode  # noqa: E402
from training.data import ROOT, FeatureStore, load_vocab  # noqa: E402

RUNS = ROOT / "experiments" / "runs"
MAX_SECONDS = 60
MIN_FRAMES = 20
VIDEO_TYPES = ["mp4", "mov", "avi", "mkv", "webm"]


def available_models():
    """{run_name: (best_fold_dir, val_WER, features)} - best fold chosen by VALIDATION WER only."""
    out = {}
    for run in sorted(p for p in RUNS.glob("*") if p.is_dir()):
        best = None
        for fd in run.glob("fold*"):
            vm, w, cfg = fd / "val_metrics.json", fd / "best.weights.h5", fd / "config.json"
            if vm.exists() and w.exists() and cfg.exists():
                wer = json.loads(vm.read_text())["WER"]
                if best is None or wer < best[1]:
                    best = (fd, wer, json.loads(cfg.read_text())["features"])
        if best:
            out[run.name] = best
    return out


def validate_video(path):
    """Returns (ok, message, info)."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return False, "The file could not be opened as a video.", {}
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok, _ = cap.read()
    cap.release()
    info = {"fps": round(fps, 2), "frames": n, "width": w, "height": h,
            "seconds": round(n / fps, 2) if fps else None}
    if not ok:
        return False, "The video has no readable frames.", info
    if n < MIN_FRAMES:
        return False, f"The video is too short ({n} frames; need at least {MIN_FRAMES}).", info
    if fps and n / fps > MAX_SECONDS:
        return False, f"The video is too long ({n / fps:.0f} s; maximum {MAX_SECONDS} s).", info
    return True, "ok", info


class Recognizer:
    def __init__(self, fold_dir):
        self.model, self.cfg = load_model(Path(fold_dir))
        self.features = self.cfg["features"]
        tuning = Path(fold_dir).parent / "blank_tuning.json"
        self.blank_penalty = 0.0
        if tuning.exists():
            self.blank_penalty = float(json.loads(tuning.read_text()).get(Path(fold_dir).name, {}).get("best_b", 0.0))
        _, self.i2g = load_vocab()
        self._backbone = None

    def _embed_frames(self, frames):
        if self._backbone is None:
            self._backbone = tf.keras.applications.EfficientNetB0(
                include_top=False, weights="imagenet", pooling="avg", input_shape=(SIZE, SIZE, 3))
        return np.concatenate([self._backbone(tf.constant(frames[s:s + 64]), training=False).numpy()
                               for s in range(0, len(frames), 64)])

    def predict_features(self, x):
        t0 = time.time()
        logits, t_len = self.model(tf.constant(x[None].astype(np.float32)), tf.constant([len(x)]), training=False)
        lp = tf.nn.log_softmax(logits, -1).numpy()
        lp[..., 0] -= self.blank_penalty
        ids = greedy_decode(lp, t_len.numpy())[0]
        return [self.i2g[i] for i in ids], time.time() - t0

    def predict_video(self, path):
        if self.features != "rgb":
            raise ValueError("Uploaded videos need an RGB-only model (pose for new videos is not supported).")
        t0 = time.time()
        frames = read_frames(path)
        if frames is None:
            raise ValueError("No frames could be decoded.")
        t1 = time.time()
        feats = self._embed_frames(frames)
        t2 = time.time()
        glosses, t_model = self.predict_features(feats)
        return glosses, {"frames_30fps": len(frames), "decode_s": round(t1 - t0, 2),
                         "features_s": round(t2 - t1, 2), "model_s": round(t_model, 3)}

    def predict_dataset_sample(self, sample_id):
        x = FeatureStore(self.features, canonical=self.cfg.get("canonical_hand", False)).get(sample_id)
        glosses, t_model = self.predict_features(x)
        return glosses, {"frames_30fps": len(x), "model_s": round(t_model, 3)}


def sentence_metrics(ref, hyp):
    return corpus_metrics([ref], [hyp])
