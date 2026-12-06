"""
SignBridge-AI - RGB features with a frozen ImageNet CNN (READ-ONLY on the raw data).

Backbone: EfficientNetB0 (Keras, ImageNet weights), global average pooling -> 1280 values/frame.
Why frozen: our GPU has 6 GB, so we compute features once and train the temporal model on them.

Input : data/raw/isharah-selfi/<Group>/<signer>/<id>.mp4   (256x256, 30 or 60 fps)
Output: data/features/rgb_effb0/<sample_id>.npy   float16, shape (T30, 1280)
        (same frames as the pose features: both resampled to 30 fps with the same indices)

Resumable: already-saved videos are skipped, so you can stop (Ctrl+C) and run again.

Run from the project root:
  python src/features/extract_rgb_features.py --limit 20     # quick test
  python src/features/extract_rgb_features.py                # all videos
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import DATA, FEATURES, all_samples, resample_indices  # noqa: E402

OUT = FEATURES / "rgb_effb0"
SIZE = 224
BATCH = 64


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (SIZE, SIZE), interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames:
        return None
    idx = resample_indices(len(frames), fps)
    return np.stack([frames[i] for i in idx]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="process only the first N videos (0 = all)")
    args = ap.parse_args()

    gpus = tf.config.list_physical_devices("GPU")
    print("GPU:", gpus if gpus else "NOT FOUND (will be very slow) - did you activate .venv?")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)

    base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet",
                                                pooling="avg", input_shape=(SIZE, SIZE, 3))
    base.trainable = False

    @tf.function(reduce_retracing=True)
    def embed(x):
        return base(x, training=False)   # EfficientNet includes its own [0,255] preprocessing

    OUT.mkdir(parents=True, exist_ok=True)
    rows = all_samples()
    if args.limit:
        rows = rows[:args.limit]
    todo = [r for r in rows if not (OUT / f"{r['sample_id']}.npy").exists()]
    print(f"videos: {len(rows)} | already done: {len(rows) - len(todo)} | to do: {len(todo)}")

    t0, n_frames, failed = time.time(), 0, []
    for i, r in enumerate(todo, 1):
        frames = read_frames(DATA / r["video_relpath"])
        if frames is None:
            failed.append(r["sample_id"])
            continue
        feats = np.concatenate([embed(tf.constant(frames[s:s + BATCH])).numpy()
                                for s in range(0, len(frames), BATCH)])
        np.save(OUT / f"{r['sample_id']}.npy", feats.astype(np.float16))
        n_frames += len(frames)
        if i % 50 == 0 or i == len(todo):
            el = time.time() - t0
            eta = el / i * (len(todo) - i)
            print(f"  {i}/{len(todo)}  {n_frames / el:.0f} frames/s  elapsed {el/60:.1f} min  ETA {eta/60:.1f} min")

    print(f"\ndone. failed videos: {len(failed)} {failed[:5]}")
    if todo:
        sample = np.load(OUT / f"{todo[0]['sample_id']}.npy")
        print(f"example: {todo[0]['sample_id']} -> shape {sample.shape}, dtype {sample.dtype}")


if __name__ == "__main__":
    main()
