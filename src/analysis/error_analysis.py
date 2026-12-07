"""
SignBridge-AI - Per-gloss error analysis from saved test predictions (CPU only).

  python src/analysis/error_analysis.py --run pose_bilstm
Reads experiments/runs/<run>/fold*/test_predictions.jsonl (all folds pooled) and writes:
  reports/tables/errors_<run>.md        most confused gloss pairs, most deleted / inserted glosses,
                                         recall by gloss frequency, WER by sentence length and by signer
  reports/figures/recall_vs_freq_<run>.png
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "experiments" / "runs"
SPLITS = ROOT / "data" / "splits" / "SI_cv5"
FIG, TAB = ROOT / "reports" / "figures", ROOT / "reports" / "tables"
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def align(ref, hyp):
    """Levenshtein alignment -> list of (op, ref_tok, hyp_tok); op in C,S,D,I."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1)
    i, j, ops = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("C" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append(("D", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="pose_bilstm")
    a = ap.parse_args()
    files = sorted((RUNS / a.run).glob("fold*/test_predictions.jsonl"))
    if not files:
        raise SystemExit(f"no test_predictions.jsonl in {RUNS / a.run}")

    train_freq = Counter()
    with open(SPLITS / "all_train.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            train_freq.update(r["gloss"].split())

    subs, dels, ins, seen, correct = Counter(), Counter(), Counter(), Counter(), Counter()
    by_len, by_signer = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for fp in files:
        for line in open(fp, encoding="utf-8"):
            p = json.loads(line)
            ref, hyp = p["ref"].split(), p["hyp"].split()
            ops = align(ref, hyp)
            err = sum(o != "C" for o, _, _ in ops)
            by_len[min(len(ref), 8)][0] += err
            by_len[min(len(ref), 8)][1] += len(ref)
            sg = p["sample_id"].split("_")[0]
            by_signer[sg][0] += err
            by_signer[sg][1] += len(ref)
            for o, r, h in ops:
                if r is not None:
                    seen[r] += 1
                if o == "C":
                    correct[r] += 1
                elif o == "S":
                    subs[(r, h)] += 1
                elif o == "D":
                    dels[r] += 1
                else:
                    ins[h] += 1

    # recall by training-frequency bucket
    buckets = [(1, 4), (5, 9), (10, 19), (20, 49), (50, 99), (100, 10 ** 9)]
    rec_rows = []
    for lo, hi in buckets:
        gl = [g for g in seen if lo <= train_freq[g] <= hi]
        n = sum(seen[g] for g in gl)
        c = sum(correct[g] for g in gl)
        rec_rows.append((f"{lo}–{hi if hi < 10 ** 9 else '∞'}", len(gl), n, 100 * c / n if n else 0))

    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.bar([r[0] for r in rec_rows], [r[3] for r in rec_rows], color="#2f6db5")
    for i, r in enumerate(rec_rows):
        ax.text(i, r[3] + 1, f"{r[3]:.0f}%", ha="center", fontsize=9)
    ax.set_xlabel("How often the gloss occurs in training")
    ax.set_ylabel("Test recall of the gloss (%)")
    ax.set_title(f"Rare glosses are rarely recognised ({a.run}, {len(files)} folds pooled)")
    ax.set_ylim(0, max(r[3] for r in rec_rows) + 10)
    fig.tight_layout()
    fig.savefig(FIG / f"recall_vs_freq_{a.run}.png")
    plt.close(fig)

    L = [f"# Error analysis — {a.run} (test set, {len(files)} fold models pooled)", ""]
    L += ["## Recall by training frequency", "", "| Occurrences in train | Glosses | Test tokens | Recall (%) |",
          "| --- | --- | --- | --- |"] + [f"| {b} | {g} | {n} | {r:.1f} |" for b, g, n, r in rec_rows]
    L += ["", "## Most frequent substitutions (reference → predicted)", "", "| Reference | Predicted | Count |",
          "| --- | --- | --- |"] + [f"| {r} | {h} | {c} |" for (r, h), c in subs.most_common(15)]
    L += ["", "## Most often deleted glosses", "", "| Gloss | Deleted | Seen in test | Train frequency |",
          "| --- | --- | --- | --- |"] + [f"| {g} | {c} | {seen[g]} | {train_freq[g]} |" for g, c in dels.most_common(10)]
    L += ["", "## Most often inserted glosses", "", "| Gloss | Inserted | Train frequency |", "| --- | --- | --- |"]
    L += [f"| {g} | {c} | {train_freq[g]} |" for g, c in ins.most_common(10)]
    L += ["", "## WER by sentence length", "", "| Glosses in sentence | WER (%) | Reference glosses |", "| --- | --- | --- |"]
    L += [f"| {k if k < 8 else '8+'} | {100 * e / n:.1f} | {n} |" for k, (e, n) in sorted(by_len.items())]
    L += ["", "## WER by test signer", "", "| Signer | WER (%) | Reference glosses | Seen in training? |", "| --- | --- | --- | --- |"]
    L += [f"| {s} | {100 * e / n:.1f} | {n} | {'yes (official split overlap)' if s == '08' else 'no'} |"
          for s, (e, n) in sorted(by_signer.items())]
    out = TAB / f"errors_{a.run}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n-> {out}\n-> {FIG / f'recall_vs_freq_{a.run}.png'}")


if __name__ == "__main__":
    main()
