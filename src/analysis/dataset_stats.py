"""
SignBridge-AI - Dataset statistics and figures for the report (CPU only, READ-ONLY).

Answers the course requirement "samples per class": how often each gloss (class) appears
in our train (80%) and test (20%) parts, plus sentence-length and signer distributions.

Run from the project root:
  python src/analysis/dataset_stats.py
Outputs:
  reports/figures/gloss_frequency.png, gloss_rank_frequency.png, sentence_length.png, signer_videos.png
  reports/tables/gloss_counts.csv     (every gloss: train count, test count)
  reports/tables/dataset_stats.md     (summary numbers, ready to paste in the report)
"""

import csv
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "data" / "splits" / "SI_cv5"
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C_TRAIN, C_TEST = "#2f6db5", "#e0803a"


def read(name):
    with open(SPLITS / name, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    train, test = read("all_train.csv"), read("test.csv")
    g_tr = Counter(g for r in train for g in r["gloss"].split())
    g_te = Counter(g for r in test for g in r["gloss"].split())
    vocab = sorted(set(g_tr) | set(g_te), key=lambda g: (-g_tr[g], g))

    with open(TAB / "gloss_counts.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["gloss", "train_count", "test_count"])
        for g in vocab:
            w.writerow([g, g_tr[g], g_te[g]])

    tr_counts = np.array([g_tr[g] for g in vocab if g_tr[g] > 0])
    only_test = [g for g in vocab if g_tr[g] == 0]
    len_tr = [len(r["gloss"].split()) for r in train]
    len_te = [len(r["gloss"].split()) for r in test]
    sent_tr = Counter(r["gloss"] for r in train)
    sent_te = Counter(r["gloss"] for r in test)

    # 1) samples per class (histogram of gloss frequencies)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.logspace(0, np.log10(tr_counts.max() + 1), 30)
    ax.hist(tr_counts, bins=bins, color=C_TRAIN)
    ax.set_xscale("log")
    ax.set_xlabel("Occurrences of a gloss in the training part (log scale)")
    ax.set_ylabel("Number of glosses")
    ax.set_title(f"Samples per class: {len(tr_counts)} glosses, median {int(np.median(tr_counts))} occurrences")
    fig.tight_layout()
    fig.savefig(FIG / "gloss_frequency.png")
    plt.close(fig)

    # 2) rank-frequency (long tail)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    srt = np.sort(tr_counts)[::-1]
    ax.plot(np.arange(1, len(srt) + 1), srt, color=C_TRAIN)
    ax.set_yscale("log")
    ax.set_xlabel("Gloss rank (most to least frequent)")
    ax.set_ylabel("Occurrences (log scale)")
    top10 = srt[:10].sum() / srt.sum()
    ax.set_title(f"Long-tailed classes: top 10 glosses = {top10:.0%} of all gloss tokens")
    fig.tight_layout()
    fig.savefig(FIG / "gloss_rank_frequency.png")
    plt.close(fig)

    # 3) sentence length
    fig, ax = plt.subplots(figsize=(7, 3.6))
    mx = max(len_tr + len_te)
    b = np.arange(0.5, mx + 1.5)
    ax.hist(len_tr, bins=b, color=C_TRAIN, alpha=0.85, label=f"train (n={len(train)})", density=True)
    ax.hist(len_te, bins=b, color=C_TEST, alpha=0.6, label=f"test (n={len(test)})", density=True)
    ax.set_xlabel("Glosses per sentence")
    ax.set_ylabel("Share of videos")
    ax.set_title(f"Sentence length: train mean {np.mean(len_tr):.2f}, test mean {np.mean(len_te):.2f}")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "sentence_length.png")
    plt.close(fig)

    # 4) videos per signer and part
    s_tr, s_te = Counter(r["signer"] for r in train), Counter(r["signer"] for r in test)
    signers = sorted(set(s_tr) | set(s_te))
    x = np.arange(len(signers))
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(x - 0.2, [s_tr[s] for s in signers], 0.4, color=C_TRAIN, label="train (80%)")
    ax.bar(x + 0.2, [s_te[s] for s in signers], 0.4, color=C_TEST, label="test (20%)")
    ax.set_xticks(x, signers)
    ax.set_xlabel("Signer ID")
    ax.set_ylabel("Videos")
    ax.set_title("Videos per signer: signer 08 is in both parts (official split)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "signer_videos.png")
    plt.close(fig)

    lines = [
        "| Statistic | Train (80%) | Test (20%) |",
        "| --- | --- | --- |",
        f"| Videos | {len(train)} | {len(test)} |",
        f"| Signers | {len(s_tr)} | {len(s_te)} |",
        f"| Gloss tokens | {sum(g_tr.values())} | {sum(g_te.values())} |",
        f"| Distinct glosses (classes present) | {len(g_tr)} | {len(g_te)} |",
        f"| Distinct gloss sentences | {len(sent_tr)} | {len(sent_te)} |",
        f"| Test sentences also in train | — | {sum(1 for s in sent_te if s in sent_tr)} of {len(sent_te)} |",
        f"| Glosses per sentence (mean / max) | {np.mean(len_tr):.2f} / {max(len_tr)} | {np.mean(len_te):.2f} / {max(len_te)} |",
        f"| Occurrences per gloss (min / median / max) | {tr_counts.min()} / {int(np.median(tr_counts))} / {tr_counts.max()} | — |",
        f"| Glosses seen < 5 times in train | {int((tr_counts < 5).sum())} | — |",
        f"| Test glosses never seen in train | — | {len(only_test)} |",
        f"| Share of tokens from top 10 glosses | {top10:.1%} | — |",
    ]
    top = ", ".join(f"{g} ({g_tr[g]})" for g in vocab[:10])
    text = "\n".join(lines) + f"\n\nMost frequent glosses in train: {top}\n"
    (TAB / "dataset_stats.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"figures -> {FIG}\ntables  -> {TAB}")


if __name__ == "__main__":
    main()
