"""
SignBridge-AI - Collect all experiment results into report-ready tables and figures (CPU only).

Re-run any time; it reads whatever runs exist in experiments/runs/:
  python src/analysis/make_results.py
Outputs:
  reports/tables/results.md               main comparison table (ours vs paper, SI Dev = our test)
  reports/figures/wer_comparison.png      test WER: ours vs paper baselines
  reports/figures/curves_<run>.png        training loss and validation WER per fold
  reports/figures/errors_<run>.png        substitution / deletion / insertion breakdown
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "experiments" / "runs"
FIG = ROOT / "reports" / "figures"
TAB = ROOT / "reports" / "tables"
plt.rcParams.update({"figure.dpi": 150, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C_OURS, C_PAPER = "#2f6db5", "#b9b9b9"

# Isharah-Selfie paper, Table 3, Signer-Independent protocol, Dev WER (%) - same 1,500 videos as our test set
PAPER_SI_DEV = [("CorrNet+", "RGB", 40.10), ("TLP", "RGB", 55.87), ("MSLR-Pose", "Pose", 58.48),
                ("VIPL-SLP", "Pose", 69.10), ("SlowFastSign", "RGB", 70.36), ("Swin-MSTP", "RGB", 84.61),
                ("USTM", "RGB", 85.00)]
NICE = {"pose": "Pose", "rgb": "RGB", "pose+rgb": "Pose+RGB"}


def load_json(p):
    return json.loads(p.read_text()) if p.exists() else None


def collect():
    rows = []
    for run in sorted(p for p in RUNS.iterdir() if p.is_dir()):
        folds = sorted(run.glob("fold*"))
        cfg = load_json(folds[0] / "config.json") if folds else None
        if not cfg:
            continue
        val = [load_json(f / "val_metrics.json") for f in folds]
        val = [v["WER"] for v in val if v]
        extras = [k for k in ("augment", "velocity", "canonical_hand") if cfg.get(k)]
        rows.append({
            "run": run.name,
            "input": NICE.get(cfg["features"], cfg["features"]),
            "seq": "BiLSTM" if cfg["seq"] == "bilstm" else "Transformer",
            "extras": ", ".join(extras) or "-",
            "folds_done": len(val),
            "val": (np.mean(val), np.std(val)) if val else None,
            "test": load_json(run / "test_summary.json"),
            "ens": load_json(run / "test_ensemble.json"),
        })
    return rows


def label(r):
    s = f"Ours: {r['input']} + {r['seq']}"
    return s + (f" ({r['extras']})" if r["extras"] != "-" else "")


def write_table(rows):
    lines = ["## Main results — SI protocol (our test = official SI Dev, 1,500 videos)", "",
             "| Model | Input | Val WER (5-fold CV) | Test WER (mean ± std, 5 models) | Test WER (5-fold ensemble) "
             "| SER | Precision | Recall | F1 | Params (M) | Source |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        v = f"{r['val'][0]:.2f} ± {r['val'][1]:.2f} ({r['folds_done']} folds)" if r["val"] else "-"
        t = r["test"]
        tw = f"**{t['WER']['mean']:.2f} ± {t['WER']['std']:.2f}**" if t else "pending (still training)"
        e = f"{r['ens']['WER']:.2f}" if r["ens"] else "-"
        more = (f"{t['SER']['mean']:.2f} | {t['precision']['mean']:.2f} | {t['recall']['mean']:.2f} | "
                f"{t['F1']['mean']:.2f} | {t['params_M']['mean']:.2f}") if t else "- | - | - | - | -"
        lines.append(f"| {label(r)} | {r['input']} | {v} | {tw} | {e} | {more} | this work |")
    for name, inp, w in PAPER_SI_DEV:
        lines.append(f"| {name} | {inp} | - | {w:.2f} | - | - | - | - | - | - | paper, Table 3 |")
    lines += ["", "WER: lower is better. Paper models are single runs trained end-to-end; ours use cached features "
              "(6 GB GPU) and report mean ± std over 5 fold models."]
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def plot_comparison(rows):
    ours = [(label(r), r["test"]["WER"]["mean"], r["test"]["WER"]["std"]) for r in rows if r["test"]]
    ours += [(label(r) + " — ensemble", r["ens"]["WER"], 0) for r in rows if r["ens"]]
    items = [(n, w, 0, False) for n, _, w in PAPER_SI_DEV] + [(n, w, s, True) for n, w, s in ours]
    items.sort(key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(items) + 1.2))
    y = np.arange(len(items))
    ax.barh(y, [i[1] for i in items], xerr=[i[2] for i in items], capsize=3,
            color=[C_OURS if i[3] else C_PAPER for i in items])
    for yi, it in zip(y, items):
        ax.text(it[1] + it[2] + 1, yi, f"{it[1]:.1f}", va="center", fontsize=9)
    ax.set_yticks(y, [i[0] for i in items])
    ax.invert_yaxis()
    ax.set_xlabel("WER (%) on SI Dev = our test set  (lower is better)")
    ax.set_title("Our models (blue) vs Isharah-Selfie paper baselines (grey)")
    ax.set_xlim(0, max(i[1] + i[2] for i in items) + 12)
    fig.tight_layout()
    fig.savefig(FIG / "wer_comparison.png")
    plt.close(fig)


def plot_curves(run_dir):
    hs = []
    for f in sorted(run_dir.glob("fold*")):
        p = f / "history.csv"
        if p.exists():
            with open(p) as fh:
                hs.append((f.name, list(csv.DictReader(fh))))
    if not hs:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.4))
    for name, h in hs:
        ep = [int(r["epoch"]) for r in h]
        a1.plot(ep, [float(r["train_loss"]) for r in h], lw=1, label=f"{name} train")
        a1.plot(ep, [float(r["val_loss"]) for r in h], lw=1, ls="--", color=a1.lines[-1].get_color())
        a2.plot(ep, [float(r["val_WER"]) for r in h], lw=1.2, label=name)
    a1.set_title("CTC loss (solid = train, dashed = validation)")
    a1.set_xlabel("epoch")
    a2.set_title("Validation WER (%)")
    a2.set_xlabel("epoch")
    a2.legend(frameon=False, fontsize=8)
    fig.suptitle(run_dir.name)
    fig.tight_layout()
    fig.savefig(FIG / f"curves_{run_dir.name}.png")
    plt.close(fig)


def plot_errors(rows):
    rs = [r for r in rows if r["test"]]
    if not rs:
        return
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(rs) + 1.4))
    y = np.arange(len(rs))
    left = np.zeros(len(rs))
    for key, name, c in [("sub_rate", "substitutions", "#2f6db5"), ("del_rate", "deletions", "#e0803a"),
                         ("ins_rate", "insertions", "#6aa84f")]:
        vals = np.array([r["test"][key]["mean"] for r in rs])
        ax.barh(y, vals, left=left, color=c, label=name)
        left += vals
    ax.set_yticks(y, [label(r) for r in rs])
    ax.set_xlabel("% of reference glosses (sum = WER)")
    ax.set_title("Where the errors come from (test set)")
    ax.legend(frameon=False, ncol=3, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "errors_breakdown.png")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rows = collect()
    write_table(rows)
    plot_comparison(rows)
    plot_errors(rows)
    for r in rows:
        plot_curves(RUNS / r["run"])
    print(f"\nfigures -> {FIG}\ntables  -> {TAB / 'results.md'}")


if __name__ == "__main__":
    main()
