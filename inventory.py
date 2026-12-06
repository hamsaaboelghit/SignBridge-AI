"""
SignBridge-AI - Dataset inventory (READ-ONLY).
Never modifies, moves, or deletes any dataset file.
Run:  python inventory.py
"""

import argparse
import csv
import hashlib
import os
import pickle
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ANNOT_EXT = {".csv", ".txt", ".json", ".tsv", ".xlsx", ".xls", ".jsonl"}
PICKLE_EXT = {".pkl", ".pickle"}

POSE_GROUPS = {
    "body_0_24": (0, 25),
    "left_hand_25_45": (25, 46),
    "right_hand_46_66": (46, 67),
    "lips_67_86": (67, 87),
}


def md5_of(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def human(n):
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def preview_text_file(path, n_lines=5):
    lines = []
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            for i, line in enumerate(f):
                if i >= n_lines:
                    break
                lines.append(line.rstrip("\n")[:300])
    except Exception as e:
        lines.append(f"<could not read: {e}>")
    return lines


def preview_excel(path, n_rows=5):
    try:
        import pandas as pd
        df = pd.read_excel(path, nrows=n_rows)
        return [f"columns: {list(df.columns)}"] + [str(r) for r in df.values.tolist()]
    except Exception as e:
        return [f"<could not read Excel: {e}>"]


def analyse_pose_pickle(path, max_samples, report):
    import numpy as np

    report.append(f"\n=== POSE PICKLE: {path} ===")
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
    except Exception as e:
        report.append(f"  could not load: {e}")
        return None

    report.append(f"  top-level type: {type(data).__name__}")
    if not isinstance(data, dict):
        report.append("  not a dict -> structure differs from what we expected; stopping here.")
        return None

    keys = list(data.keys())
    report.append(f"  number of samples (keys): {len(keys)}")
    report.append(f"  first 5 keys: {keys[:5]}")
    first = data[keys[0]]
    report.append(f"  type of one sample: {type(first).__name__}")
    if isinstance(first, dict):
        report.append(f"  fields inside one sample: {list(first.keys())}")

    sample_keys = keys if max_samples <= 0 else keys[:max_samples]
    shapes = Counter()
    T_values = []
    group_min = defaultdict(lambda: float("inf"))
    group_max = defaultdict(lambda: float("-inf"))
    n_nan = 0
    n_zero_pts = 0
    n_pts = 0
    n_outside_256 = 0
    per_video_max = []
    bad = []

    for k in sample_keys:
        item = data[k]
        arr = item.get("keypoints") if isinstance(item, dict) else item
        try:
            arr = np.asarray(arr, dtype=np.float64)
        except Exception:
            bad.append(k)
            continue
        shapes[arr.shape[1:]] += 1
        if arr.ndim != 3 or arr.shape[1] != 87 or arr.shape[2] < 2:
            bad.append(k)
            continue
        T_values.append(arr.shape[0])
        xy = arr[..., :2]
        n_nan += int(np.isnan(xy).any(axis=-1).sum())
        zero = (xy == 0).all(axis=-1)
        n_zero_pts += int(zero.sum())
        n_pts += zero.size
        valid = ~np.isnan(xy).any(axis=-1) & ~zero
        outside = valid & ((xy[..., 0] < 0) | (xy[..., 0] > 256) | (xy[..., 1] < 0) | (xy[..., 1] > 256))
        n_outside_256 += int(outside.sum())
        for g, (a, b) in POSE_GROUPS.items():
            v = xy[:, a:b][valid[:, a:b]]
            if v.size:
                group_min[g] = min(group_min[g], float(v.min()))
                group_max[g] = max(group_max[g], float(v.max()))
        if valid.any():
            per_video_max.append((k, float(xy[..., 0][valid].max()), float(xy[..., 1][valid].max())))

    report.append(f"  analysed samples: {len(sample_keys)}  (unexpected structure: {len(bad)})")
    report.append(f"  per-frame shapes seen (without T): {dict(shapes)}")
    if T_values:
        report.append(f"  T (frames): min={min(T_values)} max={max(T_values)} mean={sum(T_values)/len(T_values):.1f}")
    if n_pts:
        report.append(f"  points that are exactly (0,0): {n_zero_pts} / {n_pts} ({100*n_zero_pts/n_pts:.2f}%)")
        report.append(f"  points with NaN: {n_nan}")
        report.append(f"  valid points outside [0,256]: {n_outside_256} ({100*n_outside_256/n_pts:.2f}% of all points)")
    report.append("  coordinate range per index group (valid points only):")
    for g in POSE_GROUPS:
        if group_min[g] != float("inf"):
            report.append(f"    {g:18s} min={group_min[g]:10.2f}  max={group_max[g]:10.2f}")
        else:
            report.append(f"    {g:18s} no valid points")

    if per_video_max:
        def bucket(v):
            return int(round(v / 50.0) * 50)
        bx = Counter(bucket(m[1]) for m in per_video_max)
        by = Counter(bucket(m[2]) for m in per_video_max)
        report.append("  H1 check - most common per-video max x (rounded to 50): " + str(bx.most_common(8)))
        report.append("  H1 check - most common per-video max y (rounded to 50): " + str(by.most_common(8)))
    return set(str(k) for k in keys)


def probe_videos(video_paths, n, report):
    try:
        import cv2
    except ImportError:
        report.append("\nOpenCV not installed -> skipped video probing.")
        return
    if n <= 0 or not video_paths:
        return
    random.seed(0)
    chosen = random.sample(video_paths, min(n, len(video_paths)))
    sizes, fps_c, frames, failed = Counter(), Counter(), [], []
    for p in chosen:
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            failed.append(str(p))
            continue
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        nf = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        sizes[(w, h)] += 1
        fps_c[round(fps, 2)] += 1
        frames.append(nf)
    report.append(f"\n=== VIDEO SAMPLE ({len(chosen)} random videos, seed 0) ===")
    report.append(f"  resolutions (w,h): {dict(sizes)}")
    report.append(f"  fps: {dict(fps_c)}")
    if frames:
        report.append(f"  frame count: min={min(frames)} max={max(frames)} mean={sum(frames)/len(frames):.1f}")
    report.append(f"  could not open: {len(failed)} {failed[:5]}")


def ensure_packages():
    import importlib
    import subprocess
    needed = {"numpy": "numpy", "pandas": "pandas", "cv2": "opencv-python", "openpyxl": "openpyxl"}
    missing = []
    for mod, pkg in needed.items():
        try:
            importlib.import_module(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"Installing missing packages: {missing} ...")
        subprocess.call([sys.executable, "-m", "pip", "install", *missing])


def ask_for_folder():
    try:
        import tkinter as tk
        from tkinter import filedialog
        win = tk.Tk()
        win.withdraw()
        win.attributes("-topmost", True)
        print("A window opened: choose the Isharah-Selfie dataset folder, then click 'Select Folder'.")
        folder = filedialog.askdirectory(title="Choose the Isharah-Selfie dataset folder")
        win.destroy()
        if folder:
            return folder
    except Exception:
        pass
    return input("Paste the dataset folder path here and press Enter: ").strip().strip('"')


def main():
    ap = argparse.ArgumentParser(description="Read-only dataset inventory for SignBridge-AI")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--md5", action="store_true")
    ap.add_argument("--video-sample", type=int, default=50)
    ap.add_argument("--pose-max-samples", type=int, default=0)
    args = ap.parse_args()

    ensure_packages()
    if not args.data_root:
        args.data_root = ask_for_folder()
    if not args.out_dir:
        args.out_dir = str(Path(__file__).resolve().parent / "outputs" / "inventory")

    root = Path(args.data_root).expanduser().resolve()
    if not root.is_dir():
        sys.exit(f"ERROR: data root not found or not a folder: {root}")
    out = Path(args.out_dir).expanduser().resolve()
    if out == root or root in out.parents:
        sys.exit("ERROR: put inventory.py OUTSIDE the dataset folder (we never write into the data).")
    out.mkdir(parents=True, exist_ok=True)

    rows, ext_count, ext_size = [], Counter(), Counter()
    videos, annots, pickles = [], [], []
    print(f"Scanning {root} ...")
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            p = Path(dirpath) / name
            try:
                size = p.stat().st_size
            except OSError:
                continue
            ext = p.suffix.lower()
            ext_count[ext] += 1
            ext_size[ext] += size
            if ext in VIDEO_EXT:
                videos.append(p)
            elif ext in ANNOT_EXT:
                annots.append(p)
            elif ext in PICKLE_EXT:
                pickles.append(p)
            rows.append({
                "rel_path": str(p.relative_to(root)),
                "ext": ext,
                "size_bytes": size,
                "md5": md5_of(p) if args.md5 else "",
            })

    with open(out / "inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rel_path", "ext", "size_bytes", "md5"])
        w.writeheader()
        w.writerows(rows)

    report = [f"DATA ROOT: {root}", f"TOTAL FILES: {len(rows)}  TOTAL SIZE: {human(sum(ext_size.values()))}"]
    report.append("\n=== FILES BY EXTENSION ===")
    for ext, c in ext_count.most_common():
        report.append(f"  {ext or '<none>':8s} {c:7d} files  {human(ext_size[ext])}")

    report.append("\n=== TOP-LEVEL FOLDERS (file counts) ===")
    top = Counter(Path(r["rel_path"]).parts[0] if len(Path(r["rel_path"]).parts) > 1 else "<root>" for r in rows)
    for k, c in top.most_common():
        report.append(f"  {k}: {c}")

    report.append(f"\n=== ANNOTATION-LIKE FILES ({len(annots)}) - first 5 lines each ===")
    for a in sorted(annots)[:30]:
        report.append(f"\n-- {a.relative_to(root)}")
        lines = preview_excel(a) if a.suffix.lower() in {".xlsx", ".xls"} else preview_text_file(a)
        report.extend("   " + ln for ln in lines)
    if len(annots) > 30:
        report.append(f"\n  ... {len(annots) - 30} more annotation-like files not previewed")

    pose_keys = set()
    for pk in pickles:
        ks = analyse_pose_pickle(pk, args.pose_max_samples, report)
        if ks:
            pose_keys |= ks

    video_ids = {v.stem for v in videos}
    report.append("\n=== VIDEOS vs POSE ===")
    report.append(f"  video files: {len(videos)} (paper says 8,997)")
    if pose_keys:
        report.append(f"  pose samples: {len(pose_keys)}")
        report.append(f"  videos without pose (by file stem): {len(video_ids - pose_keys)}  e.g. {sorted(video_ids - pose_keys)[:5]}")
        report.append(f"  pose without video (by key): {len(pose_keys - video_ids)}  e.g. {sorted(pose_keys - video_ids)[:5]}")

    probe_videos(videos, args.video_sample, report)

    (out / "inventory_report.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    print(f"\nWrote: {out / 'inventory.csv'}")
    print(f"Wrote: {out / 'inventory_report.txt'}")


if __name__ == "__main__":
    main()