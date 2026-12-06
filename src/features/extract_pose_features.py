"""
SignBridge-AI - Pose features (READ-ONLY on the raw data).

Input : data/raw/isharah-selfi/pose/pose_data_flat.pkl  (MediaPipe Holistic, (T, 87, 2), missing = 0)
Output: data/features/pose/<sample_id>.npy   float16, shape (T30, 176)
        data/features/pose/index.csv         sample_id, fps, frames_raw, frames_30fps

Per frame (176 values):
  * 87 landmarks x (x, y), normalised:
      origin = midpoint of the two shoulders (MediaPipe pose 11 and 12)
      scale  = shoulder width
    -> removes the unknown original video resolution and the signer-camera distance.
    Missing landmarks stay exactly 0.
  * left-hand present flag, right-hand present flag (1/0)

Why shoulders: the body is detected in 100% of frames (see inspect_split_videos.py),
so shoulders are always available; hands are missing in 60-70% of frames.

Run from the project root:
  python src/features/extract_pose_features.py
"""

import csv
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import DATA, FEATURES, all_samples, resample_indices  # noqa: E402

L_SHOULDER, R_SHOULDER = 11, 12
LEFT_HAND, RIGHT_HAND = slice(25, 46), slice(46, 67)
OUT = FEATURES / "pose"


def normalise(kp):
    """kp: (T, 87, 2) float32 with zeros for missing points -> (T, 176) float32."""
    valid = ~(kp == 0).all(-1)                                  # (T, 87)
    sh_ok = valid[:, L_SHOULDER] & valid[:, R_SHOULDER]
    center = (kp[:, L_SHOULDER] + kp[:, R_SHOULDER]) / 2        # (T, 2)
    width = np.linalg.norm(kp[:, L_SHOULDER] - kp[:, R_SHOULDER], axis=-1)  # (T,)
    sh_ok &= width > 1e-3
    if sh_ok.any():   # frames without shoulders use the video median
        center[~sh_ok] = np.median(center[sh_ok], axis=0)
        width[~sh_ok] = np.median(width[sh_ok])
    else:             # should not happen (body found in 100% of frames); fall back to whole-pose stats
        pts = kp[valid]
        center[:] = pts.mean(0) if len(pts) else 0
        width[:] = (pts.std() * 2) if len(pts) else 1
    xy = (kp - center[:, None, :]) / width[:, None, None]
    xy[~valid] = 0.0
    flags = np.stack([valid[:, LEFT_HAND].any(1), valid[:, RIGHT_HAND].any(1)], 1).astype(np.float32)
    return np.concatenate([xy.reshape(len(kp), -1), flags], 1)


def video_fps(rel):
    cap = cv2.VideoCapture(str(DATA / rel))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading pose pickle...")
    with open(DATA / "pose" / "pose_data_flat.pkl", "rb") as f:
        pose = pickle.load(f)
    rows = all_samples()
    index, missing = [], []
    for i, r in enumerate(rows, 1):
        sid = r["sample_id"]
        item = pose.get(sid)
        if item is None:
            missing.append(sid)
            continue
        kp = np.asarray(item["keypoints"], dtype=np.float32)
        fps = video_fps(r["video_relpath"])
        idx = resample_indices(len(kp), fps)
        feats = normalise(kp[idx])
        if not np.isfinite(feats).all():
            sys.exit(f"ERROR: non-finite values for {sid}")
        np.save(OUT / f"{sid}.npy", feats.astype(np.float16))
        index.append({"sample_id": sid, "fps": round(fps, 2), "frames_raw": len(kp), "frames_30fps": len(idx)})
        if i % 500 == 0:
            print(f"  {i}/{len(rows)}")

    with open(OUT / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "fps", "frames_raw", "frames_30fps"])
        w.writeheader()
        w.writerows(index)

    allf = np.concatenate([np.load(OUT / f"{r['sample_id']}.npy").astype(np.float32) for r in index[:300]])
    coords = allf[:, :174]
    nz = coords[coords != 0]
    print(f"\nsaved {len(index)} files to {OUT}  | missing pose: {len(missing)} {missing[:5]}")
    print(f"frames at 30 fps: min {min(r['frames_30fps'] for r in index)}  "
          f"max {max(r['frames_30fps'] for r in index)}")
    print(f"normalised coordinates (first 300 videos): mean {nz.mean():.2f}  std {nz.std():.2f}  "
          f"1st pct {np.percentile(nz, 1):.2f}  99th pct {np.percentile(nz, 99):.2f}")
    print(f"hand present: left {allf[:, 174].mean():.1%}  right {allf[:, 175].mean():.1%}")


if __name__ == "__main__":
    main()
