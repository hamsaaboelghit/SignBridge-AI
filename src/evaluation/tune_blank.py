"""
SignBridge-AI - Blank-penalty decoding (tuned on VALIDATION only, then applied once to TEST).

CTC models often over-predict the blank token, which shows up as many deletions.
At decoding time we subtract a constant b from the blank log-probability before the
greedy argmax. b is a decoding hyper-parameter: for every fold it is chosen on that
fold's validation set, and the test set is never used for the choice.

  python src/evaluation/tune_blank.py --run pose_transformer_aug

Outputs: experiments/runs/<run>/blank_tuning.json
         experiments/runs/<run>/test_summary_blank.json   (mean +/- std over folds)
         experiments/runs/<run>/test_ensemble_blank.json  (5-fold ensemble, b = median of fold b's)
         experiments/runs/<run>/fold<k>/test_metrics_blank.json, test_predictions_blank.jsonl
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

GRID = [round(x, 2) for x in np.arange(0.0, 6.01, 0.25)]


def log_probs(model, cfg, items):
    """Per-video log-softmax outputs (list of (T_i, C) arrays) in item order."""
    ds = make_dataset(items, FeatureStore(cfg["features"], canonical=cfg.get("canonical_hand", False)),
                      32, shuffle=False, downsample=4)
    out = []
    for x, x_len, _, _ in ds:
        logits, t_len = model(x, x_len, training=False)
        lp = tf.nn.log_softmax(logits, -1).numpy()
        for row, n in zip(lp, t_len.numpy()):
            out.append(row[: int(n)].astype(np.float32))
    return out


def decode(lps, b, i2g):
    hyps = []
    for lp in lps:
        z = lp.copy()
        z[:, 0] -= b
        hyps += greedy_decode(z[None], [len(z)])
    return [[i2g[i] for i in h] for h in hyps]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)

    run_dir = ROOT / "experiments" / "runs" / a.run
    folds = sorted(p for p in run_dir.glob("fold*") if (p / "best.weights.h5").exists())
    g2i, i2g = load_vocab()
    te_items = encode(read_split("test"), g2i)
    te_refs = [g.split() for _, _, g in te_items]

    tuning, per_fold, te_lps_all = {}, {}, []
    for fd in folds:
        k = int(fd.name.replace("fold", ""))
        model, cfg = load_model(fd)
        va_items = encode(read_split(f"fold{k}_val"), g2i)
        va_refs = [g.split() for _, _, g in va_items]
        va_lps = log_probs(model, cfg, va_items)
        curve = {b: corpus_metrics(va_refs, decode(va_lps, b, i2g))["WER"] for b in GRID}
        best_b = min(curve, key=lambda b: (curve[b], b))
        tuning[fd.name] = {"val_WER_b0": curve[0.0], "best_b": best_b, "val_WER_best": curve[best_b],
                           "curve": curve}

        te_lps = log_probs(model, cfg, te_items)
        te_lps_all.append(te_lps)
        hyp = decode(te_lps, best_b, i2g)
        m = corpus_metrics(te_refs, hyp)
        m["blank_penalty"] = best_b
        per_fold[fd.name] = m
        (fd / "test_metrics_blank.json").write_text(json.dumps(m, indent=2))
        with open(fd / "test_predictions_blank.jsonl", "w", encoding="utf-8") as f:
            for (sid, _, _), r, h in zip(te_items, te_refs, hyp):
                f.write(json.dumps({"sample_id": sid, "ref": " ".join(r), "hyp": " ".join(h)},
                                   ensure_ascii=False) + "\n")
        print(f"{fd.name}: b={best_b:.2f}  val WER {curve[0.0]:.2f} -> {curve[best_b]:.2f}   "
              f"TEST WER {m['WER']:.2f}  (del {m['del_rate']:.2f}, sub {m['sub_rate']:.2f}, ins {m['ins_rate']:.2f})")

    (run_dir / "blank_tuning.json").write_text(json.dumps(tuning, indent=2))
    keys = ["WER", "SER", "sub_rate", "del_rate", "ins_rate", "precision", "recall", "F1"]
    summary = {k: {"mean": round(float(np.mean([v[k] for v in per_fold.values()])), 2),
                   "std": round(float(np.std([v[k] for v in per_fold.values()])), 2)} for k in keys}
    summary["blank_penalties"] = {f: v["blank_penalty"] for f, v in per_fold.items()}
    summary["n_folds"] = len(per_fold)
    (run_dir / "test_summary_blank.json").write_text(json.dumps(summary, indent=2))

    # ensemble: average probabilities of all folds, then apply the median penalty
    b_ens = float(np.median([v["blank_penalty"] for v in per_fold.values()]))
    ens_lps = [np.log(np.mean([np.exp(f[i]) for f in te_lps_all], axis=0) + 1e-12)
               for i in range(len(te_items))]
    ens = corpus_metrics(te_refs, decode(ens_lps, b_ens, i2g))
    ens["blank_penalty"] = b_ens
    (run_dir / "test_ensemble_blank.json").write_text(json.dumps(ens, indent=2))

    print(f"\n{a.run} with blank penalty: TEST WER {summary['WER']['mean']:.2f} +/- {summary['WER']['std']:.2f}"
          f"   ensemble (b={b_ens:.2f}) WER {ens['WER']:.2f}")


if __name__ == "__main__":
    main()
