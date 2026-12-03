# Revision 1, Phase 8: Replication package

Date: 2026-12-04 · Release `v13-revision1`

## What the release contains

- **One-command reproduction.** `scripts/revision1/reproduce_paper.py` runs the whole revision pipeline in dependency order and stops at the first failing audit or gate. At the end it reports which tracked outputs changed.
  - Fast path (default): uses the committed, gate-verified base-model predictions, no training.
  - `--full`: retrains every forecaster.
- **Data.** `data/processed/` holds the minute-level Azure and Huawei series and their splits. They are redistributed under CC BY 4.0. [`data/README.md`](../../data/README.md) gives the sources, licences, required citations, the changes made (CC BY §3(a)(1)(B)) and the commands to rebuild the series from the raw traces.
- **Environment.** `requirements.txt` pins numpy, pandas, scipy, scikit-learn, torch (CPU) and matplotlib, for Python 3.11.6.
- **README.** Rewritten for the revised method. The original (v12) pipeline is kept frozen and documented as such.

## Verification for this release

| check | result |
|---|---|
| fast-path reproduction (`reproduce_paper.py`), 22 steps incl. audits of Phases 1–6 | all pass in 5.9 min (laptop CPU); **every tracked file under `results/revision1/`, `graphs/revision1/` and `data/` reproduced byte for byte** |
| processed full series → train/val/test splits (`scripts/regenerate_features.py`, `scripts/preprocess_huawei.py`) | committed splits reproduced exactly |
| raw trace → full series (`preprocessing/preprocess_{azure,huawei}.py`) | **not re-executed**: the raw traces are not stored in the repository. The scripts' path constants were corrected (they pointed to a pre-restructuring `preprocessing/dataset/` folder) |
| retraining (`--full`) | not re-run for the release. Each cached prediction set was gate-checked when it was produced: retraining reproduces it exactly (Phases 1, 3, 4, 6) |

## Repository hygiene

- 19 committed `__pycache__/*.pyc` files were removed. `.gitignore` now excludes bytecode and no longer starts with a byte-order mark.
- `paper/` (manuscript sources and review correspondence) is excluded from the public repository.

## Licences

- Data: both source traces are CC BY 4.0 (Azure Public Dataset LICENSE file; the Huawei sir-lab release states CC BY 4.0 in its README).
- Code: no licence file is included yet. The authors should choose one (for example MIT) if third parties are to reuse the code beyond replication.
