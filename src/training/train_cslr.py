"""
SignBridge-AI - Train a CSLR model (CTC) on one cross-validation fold.

Model selection uses ONLY the fold's validation part. The test set is never touched here
(use src/evaluation/evaluate_cslr.py after training).

Examples (from the project root, with .venv active):
  python src/training/train_cslr.py --features pose --fold 0 --epochs 2 --limit 64   # smoke test
  python src/training/train_cslr.py --features pose --fold 0                         # real run
  python src/training/train_cslr.py --features rgb  --fold 0
  python src/training/train_cslr.py --features pose+rgb --fold 0
  python src/training/train_cslr.py --features pose --seq transformer --fold 0

Outputs: experiments/runs/<run_name>/fold<k>/
  best.weights.h5  config.json  history.csv  val_predictions.jsonl  val_metrics.json
"""

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from evaluation.metrics import corpus_metrics  # noqa: E402
from models.cslr import CSLRModel, ctc_loss, greedy_decode  # noqa: E402
from training.data import (ROOT, FeatureStore, check_ctc_feasible, encode, load_vocab,  # noqa: E402
                           make_dataset, read_split)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="pose", choices=["pose", "rgb", "pose+rgb"])
    ap.add_argument("--seq", default="bilstm", choices=["bilstm", "transformer"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=12, help="stop after N epochs without val WER improvement")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--input-dropout", type=float, default=0.1, help="dropout on the input features")
    ap.add_argument("--weight-decay", type=float, default=0.0, help=">0 uses AdamW with this decay")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="use only N train/val samples (smoke test)")
    ap.add_argument("--cache", action="store_true", help="keep features in RAM (recommended for pose)")
    ap.add_argument("--augment", action="store_true", help="pose rotation/scale/shift + speed change")
    ap.add_argument("--velocity", action="store_true", help="append frame differences to the input")
    ap.add_argument("--center-input", action="store_true", help="subtract each video's mean feature vector")
    ap.add_argument("--canonical-hand", action="store_true", help="mirror pose so the dominant hand is 'right'")
    ap.add_argument("--resume", action="store_true",
                    help="continue from last.weights.h5 + state.json of this run/fold (Adam moments restart)")
    ap.add_argument("--run-name", default=None)
    return ap.parse_args()


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    tf.random.set_seed(s)


def evaluate(model, ds, items, i2g):
    """Greedy-decode a dataset; returns (metrics, mean_loss, predictions)."""
    hyps, losses = [], []
    for x, x_len, y, y_len in ds:
        logits, t_len = model(x, x_len, training=False)
        loss, _ = ctc_loss(logits, t_len, y, y_len)
        losses.append(float(loss))
        hyps += greedy_decode(logits.numpy(), t_len.numpy())
    refs = [g.split() for _, _, g in items]
    hyp_tok = [[i2g[i] for i in h] for h in hyps]
    preds = [{"sample_id": sid, "ref": " ".join(r), "hyp": " ".join(h)}
             for (sid, _, _), r, h in zip(items, refs, hyp_tok)]
    return corpus_metrics(refs, hyp_tok), float(np.mean(losses)), preds


def main():
    a = parse()
    set_seed(a.seed)
    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)
    print("GPU:", tf.config.list_physical_devices("GPU") or "NOT FOUND")

    run = a.run_name or f"{a.features.replace('+', '_')}_{a.seq}"
    out = ROOT / "experiments" / "runs" / run / f"fold{a.fold}"
    out.mkdir(parents=True, exist_ok=True)

    g2i, i2g = load_vocab()
    num_classes = max(g2i.values()) + 1                     # 961 = 960 glosses + blank (0)
    tr_items = encode(read_split(f"fold{a.fold}_train"), g2i)
    va_items = encode(read_split(f"fold{a.fold}_val"), g2i)
    if a.limit:
        tr_items, va_items = tr_items[:a.limit], va_items[:max(a.limit // 4, 8)]
    store = FeatureStore(a.features, cache=a.cache or a.features == "pose", canonical=a.canonical_hand)

    bad = check_ctc_feasible(tr_items + va_items, store, downsample=4)
    print(f"train {len(tr_items)} | val {len(va_items)} | features {a.features} | "
          f"CTC-infeasible (too short after T/4): {len(bad)} {bad[:5]}")

    tr_ds = make_dataset(tr_items, store, a.batch, shuffle=True, downsample=4, seed=a.seed, augment=a.augment)
    va_ds = make_dataset(va_items, store, a.batch, shuffle=False, downsample=4)

    model = CSLRModel(num_classes, hidden=a.hidden, seq_model=a.seq, layers_n=a.layers, dropout=a.dropout,
                      velocity=a.velocity, input_dropout=a.input_dropout,
                      center=a.center_input)
    steps = int(np.ceil(len(tr_items) / a.batch))
    sched = tf.keras.optimizers.schedules.CosineDecay(a.lr, decay_steps=steps * a.epochs, alpha=0.05)
    if a.weight_decay > 0:
        opt = tf.keras.optimizers.AdamW(sched, weight_decay=a.weight_decay, clipnorm=1.0)
    else:
        opt = tf.keras.optimizers.Adam(sched, clipnorm=1.0)

    @tf.function(reduce_retracing=True)
    def train_step(x, x_len, y, y_len):
        with tf.GradientTape() as tape:
            logits, t_len = model(x, x_len, training=True)
            loss, n_bad = ctc_loss(logits, t_len, y, y_len)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss, n_bad

    cfg = vars(a) | {"num_classes": num_classes, "run": run, "n_train": len(tr_items), "n_val": len(va_items)}
    cfg.pop("resume", None)

    best_wer, best_ep, wait, hist, start = 1e9, -1, 0, [], 1
    state_p, last_p = out / "state.json", out / "last.weights.h5"
    if a.resume and state_p.exists() and last_p.exists():
        st = json.loads(state_p.read_text())
        x0 = tf.zeros((1, 16, store.get(tr_items[0][0]).shape[1]))
        model(x0, tf.constant([16]), training=False)                       # build the model
        model.load_weights(str(last_p))
        opt.build(model.trainable_variables)
        opt.iterations.assign(st["epoch"] * steps)                       # keep the LR schedule position
        best_wer, best_ep, wait, start = st["best_wer"], st["best_ep"], st["wait"], st["epoch"] + 1
        if (out / "history.csv").exists():
            with open(out / "history.csv") as f:
                hist = [{k: (float(v) if k != "epoch" else int(v)) for k, v in r.items()} for r in csv.DictReader(f)]
            hist = [h for h in hist if h["epoch"] <= st["epoch"]]
        print(f"RESUMED from epoch {st['epoch']} (best val WER {best_wer:.2f} at epoch {best_ep})")
    else:
        (out / "config.json").write_text(json.dumps(cfg, indent=2))

    preds = []
    for ep in range(start, a.epochs + 1):
        t0, losses, nbad = time.time(), [], 0
        for x, x_len, y, y_len in tr_ds:
            loss, b = train_step(x, x_len, y, y_len)
            losses.append(float(loss))
            nbad += int(b)
        val, val_loss, preds = evaluate(model, va_ds, va_items, i2g)
        rec = {"epoch": ep, "train_loss": round(float(np.mean(losses)), 4), "val_loss": round(val_loss, 4),
               "val_WER": val["WER"], "val_SER": val["SER"], "time_s": round(time.time() - t0, 1)}
        hist.append(rec)
        flag = ""
        if val["WER"] < best_wer:
            best_wer, best_ep, wait, flag = val["WER"], ep, 0, "  <- best"
            model.save_weights(str(out / "best.weights.h5"))
            (out / "val_metrics.json").write_text(json.dumps(val | {"epoch": ep}, indent=2))
            with open(out / "val_predictions.jsonl", "w", encoding="utf-8") as f:
                for p in preds:
                    f.write(json.dumps(p, ensure_ascii=False) + "\n")
        else:
            wait += 1
        print(f"ep {ep:3d} | loss {rec['train_loss']:.3f} | val loss {rec['val_loss']:.3f} | "
              f"val WER {val['WER']:6.2f} | {rec['time_s']}s{' | inf-loss samples ' + str(nbad) if nbad else ''}{flag}")
        with open(out / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rec))
            w.writeheader()
            w.writerows(hist)
        model.save_weights(str(last_p))                                   # checkpoint for --resume
        state_p.write_text(json.dumps({"epoch": ep, "best_wer": best_wer, "best_ep": best_ep, "wait": wait}))
        if wait >= a.patience:
            print(f"early stop: no improvement for {a.patience} epochs")
            break

    print(f"\nBEST val WER {best_wer:.2f} at epoch {best_ep}  ->  {out}")
    if preds:
        print("example (last epoch):", preds[0])


if __name__ == "__main__":
    main()
