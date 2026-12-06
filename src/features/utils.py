"""Shared helpers for feature extraction (SignBridge-AI)."""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw" / "isharah-selfi"
SPLITS = ROOT / "data" / "splits" / "SI_cv5"
FEATURES = ROOT / "data" / "features"
TARGET_FPS = 30.0  # videos are 30 or 60 fps -> bring all to 30 fps


def all_samples():
    """Every sample used in our experiments (train 80% + test 20%), no duplicates."""
    rows = []
    for name in ("all_train.csv", "test.csv"):
        with open(SPLITS / name, encoding="utf-8-sig") as f:
            rows += list(csv.DictReader(f))
    seen, out = set(), []
    for r in rows:
        if r["sample_id"] not in seen:
            seen.add(r["sample_id"])
            out.append(r)
    return out


def resample_indices(n_frames, fps, target_fps=TARGET_FPS):
    """Frame indices that convert a video from `fps` to `target_fps`.
    Only downsamples (60 -> 30). Videos at <= target fps keep every frame."""
    if not fps or fps <= target_fps * 1.1:
        return np.arange(n_frames)
    step = fps / target_fps
    idx = np.round(np.arange(0, n_frames, step)).astype(int)
    return idx[idx < n_frames]
