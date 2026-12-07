"""
SignBridge-AI - Final evaluation of trained CSLR models on the held-out TEST set (official SI dev).

Run ONCE per finished model. Evaluates every fold of a run and reports mean +/- std.
  python src/evaluation/evaluate_cslr.py --run pose_bilstm

Outputs: experiments/runs/<run>/test_summary.json
         experiments/runs/<run>/fold<k>/test_metrics.json, test_predictions.jsonl
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from evaluation.metrics import corpus_metrics  # noqa: E402
from models.cslr import CSLRModel, greedy_decode  # noqa: E402
from training.data import ROOT, FeatureStore, encode, feature_dim, load_vocab, make_dataset, read_split  # noqa: E402


def load_model(fold_dir):
    cfg = json.loads((fold_dir / "config.json").read_text())
    m = CSLRModel(cfg["num_classes"], hidden=cfg["hidden"], seq_model=cfg["seq"],
                  layers_n=cfg["layers"], dropout=cfg["dropout"], velocity=cfg.get("velocity", False),
                  center=cfg.get("center_input", False))
    m(tf.zeros((1, 16, feature_dim(cfg["features"]))), tf.constant([16]), training=False)  # build
    m.load_weights(str(fold_dir / "best.weights.h5"))
    return m, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)

    run_dir = ROOT / "experiments" / "runs" / a.run
    folds = sorted(p for p in run_dir.glob("fold*") if (p / "best.weights.h5").exists())
    if not folds:
        sys.exit(f"no trained folds in {run_dir}")
    g2i, i2g = load_vocab()
    items = encode(read_split(a.split), g2i)

    per_fold = {}
    for fd in folds:
        model, cfg = load_model(fd)
        ds = make_dataset(items, FeatureStore(cfg["features"], canonical=cfg.get("canonical_hand", False)),
                          32, shuffle=False, downsample=4)
        hyps, t0, n_vid = [], time.time(), 0
        for x, x_len, _, _ in ds:
            logits, t_len = model(x, x_len, training=False)
            hyps += greedy_decode(logits.numpy(), t_len.numpy())
            n_vid += len(x_len)
        ms_per_video = 1000 * (time.time() - t0) / n_vid
        refs = [g.split() for _, _, g in items]
        hyp_tok = [[i2g[i] for i in h] for h in hyps]
        m = corpus_metrics(refs, hyp_tok)
        m["params_M"] = round(model.count_params() / 1e6, 3)
        m["ms_per_video_incl_loading"] = round(ms_per_video, 1)
        per_fold[fd.name] = m
        (fd / f"{a.split}_metrics.json").write_text(json.dumps(m, indent=2))
        with open(fd / f"{a.split}_predictions.jsonl", "w", encoding="utf-8") as f:
            for (sid, _, _), r, h in zip(items, refs, hyp_tok):
                f.write(json.dumps({"sample_id": sid, "ref": " ".join(r), "hyp": " ".join(h)}, ensure_ascii=False) + "\n")
        print(f"{fd.name}: WER {m['WER']:.2f}  SER {m['SER']:.2f}  P {m['precision']:.2f}  R {m['recall']:.2f}  F1 {m['F1']:.2f}")

    # ---- 5-fold ensemble: average per-frame probabilities of all fold models ----
    print("\nEnsemble of all folds (average of softmax probabilities)...")
    models = [load_model(fd) for fd in folds]
    cfg0 = models[0][1]
    ds = make_dataset(items, FeatureStore(cfg0["features"], canonical=cfg0.get("canonical_hand", False)),
                      32, shuffle=False, downsample=4)
    ens_hyps = []
    for x, x_len, _, _ in ds:
        probs, t_len = None, None
        for m, _ in models:
            logits, t_len = m(x, x_len, training=False)
            p = tf.nn.softmax(logits, -1)
            probs = p if probs is None else probs + p
        ens_hyps += greedy_decode((probs / len(models)).numpy(), t_len.numpy())
    refs = [g.split() for _, _, g in items]
    ens = corpus_metrics(refs, [[i2g[i] for i in h] for h in ens_hyps])
    (run_dir / f"{a.split}_ensemble.json").write_text(json.dumps(ens, indent=2))

    keys = ["WER", "SER", "sub_rate", "del_rate", "ins_rate", "precision", "recall", "F1", "params_M",
            "ms_per_video_incl_loading"]
    summary = {k: {"mean": round(float(np.mean([v[k] for v in per_fold.values()])), 2),
                   "std": round(float(np.std([v[k] for v in per_fold.values()])), 2)} for k in keys}
    summary["n_folds"] = len(per_fold)
    summary["split"] = a.split
    (run_dir / f"{a.split}_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n{a.run} on {a.split} ({len(per_fold)} folds):")
    for k in keys:
        print(f"  {k:28s} {summary[k]['mean']:8.2f} +/- {summary[k]['std']:.2f}")
    print(f"\n{a.run} ENSEMBLE of {len(folds)} folds on {a.split}: WER {ens['WER']:.2f}  SER {ens['SER']:.2f}  "
          f"P {ens['precision']:.2f}  R {ens['recall']:.2f}  F1 {ens['F1']:.2f}")


if __name__ == "__main__":
    main()
