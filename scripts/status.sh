#!/usr/bin/env bash
# SignBridge-AI - one-screen project status.   Run:  bash scripts/status.sh
cd "$(dirname "$0")/.."
python3 - <<'EOF'
import csv, json, subprocess
from pathlib import Path

runs = Path("experiments/runs")
print("=" * 78)
print(" SignBridge-AI — training status")
print("=" * 78)
print(f"{'run':24s} {'fold':5s} {'epoch':>7s} {'best val WER':>13s} {'at ep':>6s} {'test WER':>9s}")
for run in sorted(p for p in runs.iterdir() if p.is_dir()):
    for fd in sorted(run.glob("fold*")):
        h = fd / "history.csv"
        if not h.exists():
            continue
        rows = list(csv.DictReader(open(h)))
        if not rows:
            continue
        best = min(rows, key=lambda r: float(r["val_WER"]))
        cfg = json.loads((fd / "config.json").read_text()) if (fd / "config.json").exists() else {}
        tm = fd / "test_metrics.json"
        test = f"{json.loads(tm.read_text())['WER']:.2f}" if tm.exists() else "-"
        print(f"{run.name:24s} {fd.name[4:]:5s} {rows[-1]['epoch']:>3s}/{cfg.get('epochs', '?'):<3} "
              f"{float(best['val_WER']):>13.2f} {best['epoch']:>6s} {test:>9s}")
    ts = run / "test_summary.json"
    if ts.exists():
        s = json.loads(ts.read_text())
        print(f"{'':24s} TEST mean over folds: WER {s['WER']['mean']:.2f} ± {s['WER']['std']:.2f}")
    te = run / "test_ensemble.json"
    if te.exists():
        print(f"{'':24s} TEST 5-fold ensemble: WER {json.loads(te.read_text())['WER']:.2f}")

print("\n--- running now ---")
ps = subprocess.run(["bash", "-c", "ps aux | grep -E 'train_cslr|evaluate_cslr|ensemble_runs|make_results|scripts/queue_' | grep -v grep"],
                    capture_output=True, text=True).stdout.strip().splitlines()
for line in ps:
    parts = line.split()
    name = next((parts[i + 1] for i, p in enumerate(parts) if p == "--run-name"), None)
    fold = next((parts[i + 1] for i, p in enumerate(parts) if p == "--fold"), "")
    q = next((p for p in parts if p.startswith("scripts/queue_")), None)
    what = name or (q.replace("scripts/", "") if q else parts[-1])
    print(f"  pid {parts[1]:>7s}  {what} {('fold ' + fold) if fold else ''}")
if not ps:
    print("  nothing is running")

logs = sorted(Path(".").glob("queue*_log.txt"), key=lambda p: p.stat().st_mtime)
if logs:
    q = logs[-1]
    lines = [l for l in q.read_text(errors="ignore").splitlines() if l.startswith("[")]
    print(f"\n--- queue ({q.name}) ---\n  " + (lines[-1] if lines else "(no steps yet)"))
mem = subprocess.run(["bash", "-c", "free -h | grep Mem"], capture_output=True, text=True).stdout.split()
if mem:
    print(f"\n--- RAM --- used {mem[2]} of {mem[1]}, available {mem[-1]}")
print("=" * 78)
EOF
