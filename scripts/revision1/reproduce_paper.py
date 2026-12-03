"""Reproduce every revised-manuscript table, figure and audit from the processed data.

    py -3.11 scripts/revision1/reproduce_paper.py          # fast path: uses the committed, gate-verified base-model
                                                           # predictions (no neural training; tens of minutes on a laptop CPU)
    py -3.11 scripts/revision1/reproduce_paper.py --full   # also retrains every forecaster (TCN seed 42, 10 TCN seeds,
                                                           # regions R1-R5, Quantile-TCN) and re-times Phase 6 (several hours)

Each step is a script in this folder; the run stops at the first failing step (every audit and gate exits non-zero
on failure). At the end it lists the tracked result/figure/table files that changed. A clean list means the run
reproduced the committed outputs byte for byte. Phase 6 latency timings are machine-dependent and are expected to
change under --full.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FULL = "--full" in sys.argv[1:]

# (script, args, needs training). Order respects data dependencies.
STEPS = [
    ("make_data_figures.py", [], False),
    ("phase1_cache_base_preds.py", [], True),
    ("phase1_calibration.py", [], False),
    ("phase1_cost_impact.py", [], False),
    ("phase1_plots.py", [], False),
    ("audit_phase1.py", [], False),
    ("phase2_frontier.py", [], False),
    ("phase2_plots.py", [], False),
    ("audit_phase2.py", [], False),
    ("phase3_train_seeds.py", [], True),
    ("phase3_seed_stats.py", [], False),
    ("phase3_bootstrap.py", [], False),
    ("audit_phase3.py", [], False),
    ("phase4_cache_regions.py", [], True),
    ("phase4_quantile_tcn.py", [], True),
    ("phase4_comparators.py", [], False),
    ("phase4_regions.py", [], False),
    ("phase4_plots.py", [], False),
    ("audit_phase4.py", [], False),
    ("phase5_shift.py", [], False),
    ("phase5_plots.py", [], False),
    ("audit_phase5.py", [], False),
    ("phase6_benchmark.py", [], True),
    ("audit_phase6.py", [], False),
    ("phase7_paper_tables.py", [], False),
    ("phase7_figures.py", [], False),
    ("verify_paper_numbers.py", [], False),
    ("check_tex.py", [str(ROOT / "paper/Part1_reviewed.tex")], False),
]

TEX = ROOT / "paper/Part1_reviewed.tex"   # the manuscript is not part of the public release
t_all = time.time()
for script, args, trains in STEPS:
    if trains and not FULL:
        print(f"-- skip {script} (training; use --full)", flush=True)
        continue
    if script in ("verify_paper_numbers.py", "check_tex.py") and not TEX.exists():
        print(f"-- skip {script} (manuscript source not present)", flush=True)
        continue
    t0 = time.time()
    print(f"== {script}", flush=True)
    r = subprocess.run([sys.executable, str(HERE / script), *args], cwd=ROOT,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    tail = "\n".join(r.stdout.strip().splitlines()[-3:])
    print(f"   {time.time() - t0:7.1f}s  exit {r.returncode}\n   " + tail.replace("\n", "\n   "), flush=True)
    if r.returncode != 0:
        print(r.stdout[-4000:])
        sys.exit(f"FAILED at {script}")

print(f"\nAll steps passed in {(time.time() - t_all) / 60:.1f} min.")
try:
    out = subprocess.run(["git", "status", "--porcelain", "--", "results/revision1", "graphs/revision1", "data"],
                         cwd=ROOT, capture_output=True, text=True).stdout.strip()
    print("Changed tracked outputs:\n" + out if out else "No tracked output changed: committed results reproduced exactly.")
except FileNotFoundError:
    print("git not available: compare results/revision1 and graphs/revision1 with the release manually.")
