"""
SignBridge-AI - Final decoding: multi-run ensemble + blank penalty + gloss bigram language model.

All decoding hyper-parameters are chosen on VALIDATION folds only; the test set is decoded once.

  python src/evaluation/final_ensemble.py --runs pose_transformer_aug pose_transformer_s7 --name transformer_x2

Steps
  1. For every trained fold model of every run: blank penalty b (from <run>/blank_tuning.json, or tuned
     here on that fold's validation set with greedy decoding), plus per-frame log-probabilities on its
     validation set and on the test set (cached in experiments/cache_lp/).
  2. Language model: bigram over glosses with add-k smoothing. For tuning on fold k it is estimated on
     fold k's training split only; for the test set on the full 80% training part.
  3. LM weight alpha and insertion bonus beta: grid search with CTC prefix beam search on the validation
     sets (every model decodes its own fold's validation videos); best mean validation WER wins.
  4. Test: ensemble of all models (average of probabilities), blank penalty = median of the models' b,
     decoded (a) greedily and (b) with beam search + LM using the chosen alpha, beta.

Output: experiments/ensembles/final_<name>.json
"""

import argparse
import json
import math
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
from evaluation.metrics import corpus_metrics  # noqa: E402

BLANK_GRID = [round(x, 2) for x in np.arange(0.0, 6.01, 0.25)]
ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5]
BETAS = [0.0, 0.5, 1.0, 2.0]


# ----------------------------------------------------------------------------------------------------
# decoding (pure numpy, no TensorFlow)
# ----------------------------------------------------------------------------------------------------
def greedy(lp, b):
    z = lp.copy()
    z[:, 0] -= b
    best = z.argmax(-1)
    out, prev = [], -1
    for k in best:
        if k != prev and k != 0:
            out.append(int(k))
        prev = k
    return out


class BigramLM:
    """log P(w | prev) with add-k smoothing; prev = -1 is the sentence start."""

    def __init__(self, sentences, vocab_size, k=0.1):
        self.k, self.V = k, vocab_size
        self.uni, self.bi = Counter(), Counter()
        for s in sentences:
            prev = -1
            for w in s:
                self.bi[(prev, w)] += 1
                self.uni[prev] += 1
                prev = w
        self.cache = {}

    def logp(self, prev, w):
        key = (prev, w)
        if key not in self.cache:
            self.cache[key] = math.log((self.bi[key] + self.k) / (self.uni[prev] + self.k * self.V))
        return self.cache[key]


def _lse(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log(math.exp(a - m) + math.exp(b - m))


def beam_lm(lp, b, lm, alpha, beta, beam=8, topk=8):
    """CTC prefix beam search; prefix score = acoustic + alpha * LM + beta * length."""
    z = lp.copy()
    z[:, 0] -= b
    z = z - np.log(np.exp(z).sum(-1, keepdims=True))  # renormalise after the penalty
    NEG = -math.inf
    beams = {(): (0.0, NEG, 0.0)}  # prefix -> (log p_blank, log p_nonblank, lm+bonus score)
    for t in range(len(z)):
        row = z[t]
        cand = np.argpartition(-row, topk)[:topk]
        nxt = {}

        def add(prefix, pb, pnb, extra):
            opb, opnb, _ = nxt.get(prefix, (NEG, NEG, extra))
            nxt[prefix] = (_lse(opb, pb), _lse(opnb, pnb), extra)

        for prefix, (pb, pnb, extra) in beams.items():
            ptot = _lse(pb, pnb)
            last = prefix[-1] if prefix else None
            add(prefix, ptot + row[0], NEG, extra)  # blank
            for c in cand:
                c = int(c)
                if c == 0:
                    continue
                pc = row[c]
                if c == last:
                    add(prefix, NEG, pnb + pc, extra)  # repeat collapses
                    new = prefix + (c,)
                    e = extra + alpha * lm.logp(last, c) + beta
                    add(new, NEG, pb + pc, e)  # repeat after a blank = new token
                else:
                    new = prefix + (c,)
                    e = extra + alpha * lm.logp(last if last is not None else -1, c) + beta
                    add(new, NEG, ptot + pc, e)
        beams = dict(sorted(nxt.items(), key=lambda kv: -(_lse(kv[1][0], kv[1][1]) + kv[1][2]))[:beam])
    best = max(beams.items(), key=lambda kv: _lse(kv[1][0], kv[1][1]) + kv[1][2])
    return list(best[0])


def ens(lps_per_model):
    """Average probabilities of several models (same lengths) -> log-probs."""
    return [np.log(np.mean([np.exp(m[i]) for m in lps_per_model], axis=0) + 1e-12)
            for i in range(len(lps_per_model[0]))]


def wer_of(refs, hyps, i2g):
    return corpus_metrics(refs, [[i2g[i] for i in h] for h in hyps])


# ----------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--max-tune", type=int, default=300, help="validation videos per model for LM tuning")
    ap.add_argument("--beam", type=int, default=8)
    a = ap.parse_args()

    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from evaluation.evaluate_cslr import load_model
    from training.data import ROOT, FeatureStore, encode, load_vocab, make_dataset, read_split

    for g in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(g, True)

    def log_probs(model, cfg, items):
        ds = make_dataset(items, FeatureStore(cfg["features"], canonical=cfg.get("canonical_hand", False)),
                          32, shuffle=False, downsample=4)
        out = []
        for x, x_len, _, _ in ds:
            logits, t_len = model(x, x_len, training=False)
            lp = tf.nn.log_softmax(logits, -1).numpy()
            out += [row[: int(n)].astype(np.float32) for row, n in zip(lp, t_len.numpy())]
        return out

    g2i, i2g = load_vocab()
    V = len(i2g)
    cache = ROOT / "experiments" / "cache_lp"
    cache.mkdir(parents=True, exist_ok=True)
    te_items = encode(read_split("test"), g2i)
    te_refs = [g.split() for _, _, g in te_items]

    def ids(items):
        return [[g2i[w] for w in g.split()] for _, _, g in items]

    models = []  # dicts: name, fold, b, val_lp, val_refs, val_ids_lm, test_lp
    t0 = time.time()
    for run in a.runs:
        run_dir = ROOT / "experiments" / "runs" / run
        tuned = json.loads((run_dir / "blank_tuning.json").read_text()) if (run_dir / "blank_tuning.json").exists() else {}
        for fd in sorted(p for p in run_dir.glob("fold*") if (p / "best.weights.h5").exists()):
            st = fd / "state.json"
            if st.exists():
                s = json.loads(st.read_text())
                if s.get("epoch", 0) < 80 and s.get("wait", 0) < 15:
                    print(f"skip {run}/{fd.name}: still training (epoch {s.get('epoch')})")
                    continue
            k = int(fd.name.replace("fold", ""))
            cf = cache / f"{run}_{fd.name}.pkl"
            va_items = encode(read_split(f"fold{k}_val"), g2i)
            if cf.exists() and cf.stat().st_mtime > (fd / "best.weights.h5").stat().st_mtime:
                val_lp, test_lp = pickle.loads(cf.read_bytes())
            else:
                model, cfg = load_model(fd)
                val_lp, test_lp = log_probs(model, cfg, va_items), log_probs(model, cfg, te_items)
                cf.write_bytes(pickle.dumps((val_lp, test_lp)))
                tf.keras.backend.clear_session()
            va_refs = [g.split() for _, _, g in va_items]
            if fd.name in tuned:
                b = float(tuned[fd.name]["best_b"])
            else:
                curve = {bb: wer_of(va_refs, [greedy(x, bb) for x in val_lp], i2g)["WER"] for bb in BLANK_GRID}
                b = min(curve, key=lambda bb: (curve[bb], bb))
            g_val = wer_of(va_refs, [greedy(x, b) for x in val_lp], i2g)["WER"]
            g_test = wer_of(te_refs, [greedy(x, b) for x in test_lp], i2g)
            print(f"{run}/{fd.name}: b={b:.2f}  val WER {g_val:.2f}  test WER {g_test['WER']:.2f}")
            models.append(dict(name=f"{run}/{fd.name}", fold=k, b=b, val_lp=val_lp, val_refs=va_refs,
                               test_lp=test_lp, val_greedy=g_val, test_greedy=g_test))
    print(f"[{time.time() - t0:.0f}s] {len(models)} models")

    # ---- tune alpha, beta on validation (each model on its own fold's validation videos) ----
    lm_fold = {k: BigramLM(ids(encode(read_split(f"fold{k}_train"), g2i)), V) for k in {m["fold"] for m in models}}
    rng = np.random.default_rng(0)
    subsets = {}
    for m in models:
        n = len(m["val_lp"])
        subsets[m["name"]] = sorted(rng.choice(n, size=min(a.max_tune, n), replace=False))
    grid = {}
    for al in ALPHAS:
        for be in BETAS:
            ws = []
            for m in models:
                idx = subsets[m["name"]]
                hyps = [beam_lm(m["val_lp"][i], m["b"], lm_fold[m["fold"]], al, be, a.beam) for i in idx]
                ws.append(wer_of([m["val_refs"][i] for i in idx], hyps, i2g)["WER"])
            grid[f"{al},{be}"] = round(float(np.mean(ws)), 2)
            print(f"[{time.time() - t0:.0f}s] alpha {al:.2f} beta {be:.1f}: mean val WER {grid[f'{al},{be}']:.2f}")
    best = min(grid, key=grid.get)
    al, be = map(float, best.split(","))
    print(f"chosen on validation: alpha={al} beta={be}  (val WER {grid[best]:.2f} vs {grid['0.0,0.0']:.2f} without LM)")

    # ---- test: ensemble of all models ----
    lm_all = BigramLM(ids(encode(read_split("all_train"), g2i)), V)
    b_ens = float(np.median([m["b"] for m in models]))
    E = ens([m["test_lp"] for m in models])
    res_greedy = wer_of(te_refs, [greedy(x, b_ens) for x in E], i2g)
    res_lm = wer_of(te_refs, [beam_lm(x, b_ens, lm_all, al, be, a.beam) for x in E], i2g)
    single_lm = [wer_of(te_refs, [beam_lm(x, m["b"], lm_all, al, be, a.beam) for x in m["test_lp"]], i2g)["WER"]
                 for m in models]

    out = {
        "models": [m["name"] for m in models],
        "blank_penalties": {m["name"]: m["b"] for m in models},
        "single_models_greedy_test_WER": {m["name"]: m["test_greedy"]["WER"] for m in models},
        "single_models_greedy_test_WER_mean_std": [round(float(np.mean([m["test_greedy"]["WER"] for m in models])), 2),
                                                   round(float(np.std([m["test_greedy"]["WER"] for m in models])), 2)],
        "single_models_lm_test_WER": dict(zip([m["name"] for m in models], single_lm)),
        "single_models_lm_test_WER_mean_std": [round(float(np.mean(single_lm)), 2), round(float(np.std(single_lm)), 2)],
        "lm_grid_val_WER": grid, "alpha": al, "beta": be, "beam": a.beam, "ensemble_blank_penalty": b_ens,
        "ensemble_greedy": res_greedy, "ensemble_beam_lm": res_lm,
    }
    dst = ROOT / "experiments" / "ensembles" / f"final_{a.name}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n{len(models)} models | ensemble greedy WER {res_greedy['WER']:.2f} | ensemble beam+LM WER {res_lm['WER']:.2f}"
          f" | single models with LM {out['single_models_lm_test_WER_mean_std'][0]:.2f} +/- {out['single_models_lm_test_WER_mean_std'][1]:.2f}")
    print(f"saved {dst}")


if __name__ == "__main__":
    main()
