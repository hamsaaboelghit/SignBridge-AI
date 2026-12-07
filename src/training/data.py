"""
SignBridge-AI - Data loading for CSLR training (TensorFlow tf.data).

Features (from src/features/):  pose (T, 176)  |  rgb (T, 1280)  |  both (T, 1456)
Labels: gloss indices from the official gloss_dict.npy (1..960); 0 = CTC blank.
"""

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "raw" / "isharah-selfi"
SPLITS = ROOT / "data" / "splits" / "SI_cv5"
FEAT_DIRS = {"pose": ROOT / "data" / "features" / "pose",
             "rgb": ROOT / "data" / "features" / "rgb_effb0"}
FEAT_DIMS = {"pose": 176, "rgb": 1280}


def load_vocab():
    gd = np.load(DATA / "SI" / "gloss_dict.npy", allow_pickle=True).item()
    g2i = {g: int(v[0]) for g, v in gd.items()}
    i2g = {i: g for g, i in g2i.items()}
    return g2i, i2g


def read_split(name):
    """name: 'fold0_train', 'fold0_val', 'test', 'all_train' ..."""
    with open(SPLITS / f"{name}.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def feature_dim(kind):
    return sum(FEAT_DIMS[k] for k in kind.split("+"))


# MediaPipe Pose left/right pairs among indices 0-24 (used when mirroring)
_BODY_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
               (17, 18), (19, 20), (21, 22), (23, 24)]
_PERM = list(range(87))
for a, b in _BODY_PAIRS:
    _PERM[a], _PERM[b] = b, a
for i in range(21):                                   # left hand 25-45 <-> right hand 46-66
    _PERM[25 + i], _PERM[46 + i] = 46 + i, 25 + i


def mirror_pose(p):
    """p: (T,176) normalised pose. Mirror x and swap left/right landmarks + hand flags.
    Lips (67-86) are mirrored in x only (their point order is not documented)."""
    xy = p[:, :174].reshape(len(p), 87, 2).copy()
    zero = (xy == 0).all(-1)
    xy[..., 0] *= -1
    xy[zero] = 0
    xy = xy[:, _PERM]
    flags = p[:, 174:176][:, ::-1]
    return np.concatenate([xy.reshape(len(p), 174), flags], 1)


def canonical_hand(p):
    """Make the dominant (most often visible) hand always the 'right' hand."""
    left, right = p[:, 174].sum(), p[:, 175].sum()
    return mirror_pose(p) if left > right else p


def augment_pose(p, rng):
    """Random rotation (+-15 deg), scale (0.85-1.15), shift (+-0.1) of valid points; zeros stay zeros."""
    xy = p[:, :174].reshape(len(p), 87, 2)
    zero = (xy == 0).all(-1)
    a = np.deg2rad(rng.uniform(-15, 15))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32) * rng.uniform(0.85, 1.15)
    xy = xy @ rot.T + rng.uniform(-0.1, 0.1, size=2).astype(np.float32)
    xy[zero] = 0
    return np.concatenate([xy.reshape(len(p), 174), p[:, 174:]], 1)


def augment_time(x, rng, lo=0.8, hi=1.2):
    """Random speed change by resampling frame indices (applies to all features)."""
    n = len(x)
    m = max(8, int(round(n / rng.uniform(lo, hi))))
    idx = np.clip(np.round(np.linspace(0, n - 1, m)).astype(int), 0, n - 1)
    return x[idx]


class FeatureStore:
    """Loads (and optionally caches in RAM) per-video feature arrays."""

    def __init__(self, kind, cache=False, canonical=False):
        self.parts = kind.split("+")          # 'pose', 'rgb' or 'pose+rgb'
        self.cache = {} if cache else None
        self.canonical = canonical             # mirror pose so the dominant hand is always "right"

    def get(self, sid):
        if self.cache is not None and sid in self.cache:
            return self.cache[sid]
        arrs = [np.load(FEAT_DIRS[p] / f"{sid}.npy") for p in self.parts]
        if self.canonical and "pose" in self.parts:
            k = self.parts.index("pose")
            arrs[k] = canonical_hand(arrs[k].astype(np.float32))
        t = min(len(a) for a in arrs)       # pose and rgb use the same frame indices; guard anyway
        x = np.concatenate([a[:t] for a in arrs], axis=1).astype(np.float16)
        if self.cache is not None:
            self.cache[sid] = x
        return x


def encode(rows, g2i):
    out, unknown = [], 0
    for r in rows:
        ids = [g2i[g] for g in r["gloss"].split() if g in g2i]
        unknown += len(r["gloss"].split()) - len(ids)
        out.append((r["sample_id"], ids, r["gloss"]))
    if unknown:
        print(f"WARNING: {unknown} glosses not in vocabulary were skipped")
    return out


def make_dataset(items, store, batch_size, shuffle, downsample, seed=0, augment=False):
    """items: list of (sample_id, label_ids, gloss_text). Yields padded batches:
    x (B,T,D) float32, x_len (B,), y (B,L) int32, y_len (B,)."""
    import tensorflow as tf

    dim = None
    rng = np.random.default_rng(seed)

    def gen():
        order = rng.permutation(len(items)) if shuffle else np.arange(len(items))
        for i in order:
            sid, ids, _ = items[i]
            x = store.get(sid).astype(np.float32)
            if augment:
                if "pose" in store.parts:
                    k = 0 if store.parts[0] == "pose" else FEAT_DIMS[store.parts[0]]
                    x[:, k:k + 176] = augment_pose(x[:, k:k + 176], rng)
                if rng.random() < 0.8:
                    x = augment_time(x, rng)
                    # keep CTC feasible: enough frames for the label after T/4
                    need = len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)
                    if int(np.ceil(len(x) / downsample)) < need:
                        x = store.get(sid).astype(np.float32)
            yield x, np.int32(len(x)), np.asarray(ids, np.int32), np.int32(len(ids))

    x0 = store.get(items[0][0])
    dim = x0.shape[1]
    sig = (tf.TensorSpec((None, dim), tf.float32), tf.TensorSpec((), tf.int32),
           tf.TensorSpec((None,), tf.int32), tf.TensorSpec((), tf.int32))
    ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
    ds = ds.padded_batch(batch_size, padded_shapes=((None, dim), (), (None,), ()))
    return ds.prefetch(tf.data.AUTOTUNE)


def check_ctc_feasible(items, store, downsample):
    """CTC needs enough output frames: T_out >= L + (number of repeated neighbours)."""
    bad = []
    for sid, ids, _ in items:
        t_out = int(np.ceil(len(store.get(sid)) / downsample))
        need = len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)
        if t_out < need:
            bad.append(sid)
    return bad
