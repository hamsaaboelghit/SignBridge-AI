"""
SignBridge-AI - unit tests (no GPU, no TensorFlow needed).

Run from the project root:   python -m pytest -q tests
Some tests need the dataset splits (data/splits/SI_cv5); they are skipped if it is missing.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "features"))

from evaluation.metrics import align_counts, corpus_metrics  # noqa: E402

SPLITS = ROOT / "data" / "splits" / "SI_cv5"
need_splits = pytest.mark.skipif(not SPLITS.exists(), reason="splits not generated")


# ---------------- metrics ----------------
def test_perfect_prediction():
    m = corpus_metrics([["a", "b", "c"]], [["a", "b", "c"]])
    assert m["WER"] == 0 and m["SER"] == 0 and m["F1"] == 100


def test_each_error_type():
    assert align_counts("a b c".split(), "a x c".split()) == (2, 1, 0, 0)   # substitution
    assert align_counts("a b c".split(), "a c".split()) == (2, 0, 1, 0)     # deletion
    assert align_counts("a b c".split(), "a b c d".split()) == (3, 0, 0, 1)  # insertion


def test_hand_computed_corpus():
    m = corpus_metrics([["a", "b", "c", "d"]], [["a", "x", "c", "e", "f"]])
    assert m["WER"] == 75.0 and m["precision"] == 40.0 and m["recall"] == 50.0


def test_empty_prediction_is_all_deletions():
    m = corpus_metrics([["a", "b"]], [[]])
    assert m["WER"] == 100.0 and m["del_rate"] == 100.0


def test_wer_is_corpus_level_not_sentence_average():
    # 1 error in a 1-gloss sentence + 0 errors in a 9-gloss sentence -> 1/10, not mean(100%, 0%)
    m = corpus_metrics([["a"], list("bcdefghij")], [["z"], list("bcdefghij")])
    assert m["WER"] == 10.0


# ---------------- features ----------------
def test_resample_60fps_to_30fps():
    from utils import resample_indices
    assert len(resample_indices(300, 60.0)) == 150
    assert len(resample_indices(150, 30.0)) == 150
    assert resample_indices(10, 29.5).tolist() == list(range(10))


def test_pose_normalisation_keeps_missing_points_zero():
    import types
    sys.modules.setdefault("cv2", types.ModuleType("cv2"))
    from extract_pose_features import normalise
    kp = np.random.rand(20, 87, 2).astype(np.float32) * 1000 + 1
    kp[:, 25:46] = 0                           # left hand missing
    f = normalise(kp)
    assert f.shape == (20, 176)
    assert np.all(f[:, 50:92] == 0)            # left-hand coordinates stay 0
    assert np.all(f[:, 174] == 0) and np.all(f[:, 175] == 1)   # hand flags
    assert np.allclose(np.linalg.norm(f[:, 22:24], axis=1), 0.5, atol=1e-5)  # shoulder 0.5 from centre


def test_mirror_twice_is_identity_and_swaps_hands():
    from training.data import canonical_hand, mirror_pose
    p = np.random.randn(30, 176).astype(np.float32)
    p[:, 50:92] = 0
    p[:, 174], p[:, 175] = 0, 1
    assert np.allclose(mirror_pose(mirror_pose(p)), p)
    q = mirror_pose(p)
    assert np.all(q[:, 92:134] == 0) and q[:, 174].mean() == 1   # hands swapped
    assert np.allclose(canonical_hand(p), p)                      # right-dominant unchanged


def test_augment_keeps_missing_points_zero():
    from training.data import augment_pose, augment_time
    rng = np.random.default_rng(0)
    p = np.random.randn(40, 176).astype(np.float32)
    p[:, 50:92] = 0
    assert np.all(augment_pose(p, rng)[:, 50:92] == 0)
    assert 8 <= len(augment_time(p, rng)) <= 60


# ---------------- splits ----------------
def _read(name):
    with open(SPLITS / f"{name}.csv", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@need_splits
def test_split_sizes_match_paper():
    assert len(_read("all_train")) == 5997 and len(_read("test")) == 1500


@need_splits
def test_no_video_in_train_and_test():
    tr = {r["sample_id"] for r in _read("all_train")}
    te = {r["sample_id"] for r in _read("test")}
    assert not tr & te


@need_splits
@pytest.mark.parametrize("k", range(5))
def test_folds_are_signer_disjoint_and_cover_train(k):
    tr, va = _read(f"fold{k}_train"), _read(f"fold{k}_val")
    assert not {r["signer"] for r in tr} & {r["signer"] for r in va}
    assert len(tr) + len(va) == 5997


@need_splits
def test_validation_folds_partition_train():
    ids = [r["sample_id"] for k in range(5) for r in _read(f"fold{k}_val")]
    assert len(ids) == len(set(ids)) == 5997
