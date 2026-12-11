"""
SignBridge-AI - Ensemble of trained models from one or more runs (e.g. BiLSTM folds + Transformer).

Averages the per-frame softmax probabilities of every selected model, then greedy-decodes.
All models must share the temporal downsampling (all our models use T/4).

  python src/evaluation/ensemble_runs.py --runs pose_bilstm_aug pose_transformer_aug
  python src/evaluation/ensemble_runs.py --runs pose_bilstm_aug pose_transformer_aug --split fold0_val   # check on validation
Run on the test split only for final, already-chosen combinations.

Output: experiments/ensembles/<name>_<split>.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from evaluation.evaluate_cslr import load_model  # noqa: E402
from evaluation.metrics import corpus_metrics  # noqa: E402
from models.cslr import greedy_decode  # noqa: E402
from training.data import ROOT, FeatureStore, encode, load_vocab, make_dataset, read_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)

    fold_dirs = []
    for run in a.runs:
        fds = sorted(p for p in (ROOT / "experiments" / "runs" / run).glob("fold*") if (p / "best.weights.h5").exists())
        if not fds:
            sys.exit(f"no trained folds in run {run}")
        fold_dirs += fds
    # never let a model judge the samples it was trained on
    if a.split.startswith("fold"):
        k = a.split[4]
        fold_dirs = [f for f in fold_dirs if f.name == f"fold{k}"]
    print(f"{len(fold_dirs)} models: " + ", ".join(f"{f.parent.name}/{f.name}" for f in fold_dirs))

    g2i, i2g = load_vocab()
    items = encode(read_split(a.split), g2i)
    sums, lens = [None] * len(items), [0] * len(items)
    for fd in fold_dirs:
        model, cfg = load_model(fd)
        ds = make_dataset(items, FeatureStore(cfg["features"], canonical=cfg.get("canonical_hand", False)),
                          32, shuffle=False, downsample=4)
        i = 0
        for x, x_len, _, _ in ds:
            logits, t_len = model(x, x_len, training=False)
            p = tf.nn.softmax(logits, -1).numpy()
            for b in range(len(p)):
                n = int(t_len[b])
                sums[i] = p[b, :n] if sums[i] is None else sums[i] + p[b, :n]
                lens[i] = n
                i += 1
        print(f"  done {fd.parent.name}/{fd.name}")

    hyps = [greedy_decode(s[None] / len(fold_dirs), [n])[0] for s, n in zip(sums, lens)]
    refs = [g.split() for _, _, g in items]
    m = corpus_metrics(refs, [[i2g[i] for i in h] for h in hyps])
    m["models"] = [f"{f.parent.name}/{f.name}" for f in fold_dirs]
    name = a.name or "+".join(a.runs)
    out = ROOT / "experiments" / "ensembles" / f"{name}_{a.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=2))
    print(f"\nENSEMBLE {name} on {a.split}: WER {m['WER']:.2f}  SER {m['SER']:.2f}  "
          f"P {m['precision']:.2f}  R {m['recall']:.2f}  F1 {m['F1']:.2f}\n-> {out}")


if __name__ == "__main__":
    main()
