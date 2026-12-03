# Data

This folder holds the minute-level demand series used in the paper. They are derived from two public traces.

The processed series are committed, so every experiment runs without downloading anything. The raw traces are not committed: `data/raw/` is git-ignored. They are needed only to re-run the preprocessing step.

## Sources, licences and attribution

| dataset | source | licence | cite |
|---|---|---|---|
| Azure Functions 2019 trace | Azure Public Dataset, <https://github.com/Azure/AzurePublicDataset> (`AzureFunctionsDataset2019.md`) | Creative Commons Attribution 4.0 International (CC BY 4.0) | M. Shahrad, R. Fonseca, Í. Goiri, G. Chaudhry, P. Batum, J. Cooke, E. Laureano, C. Tresness, M. Russinovich, R. Bianchini, "Serverless in the Wild: Characterizing and Optimizing the Serverless Workload at a Large Cloud Provider," USENIX ATC 2020. |
| Huawei Cloud 2025 serverless traces | Huawei Cloud / sir-lab data release, <https://github.com/sir-lab/data-release> (`README_data_release_2025.md`) | CC BY 4.0 (stated in the repository README) | A. Joosen et al., "Serverless Cold Starts and Where to Find Them," EuroSys 2025 (arXiv:2410.06145). |

Every file under `data/processed/` is an **adapted work** of the traces above. It is redistributed under CC BY 4.0 with attribution to the original authors. The changes are listed in the next section. The original data owners do not endorse this repository.

## What was changed (CC BY 4.0 §3(a)(1)(B))

**Azure** (`data/processed/azure/`):
- the per-function, per-minute invocation counts of the 14 daily files (`invocations_per_function_md.anon.d01.csv` … `d14.csv`) are **summed over all functions** into one series of total invocations per minute (20,160 minutes);
- lag features `lag_1` … `lag_10` and `lag_1440` are added;
- the first 1,440 minutes are dropped (burn-in for `lag_1440`);
- the result is split chronologically 60/20/20 into train / val / test (11,232 / 3,744 / 3,744).

**Huawei** (`data/processed/huawei/{R1..R5,combined}/`):
- the event-level request tables of regions R1–R5 (31 days) are **counted per 60-second window** into one series per region, gap-filled with zeros. `combined` is the sum of R1–R5 (44,640 minutes each);
- the same lag features, burn-in and 60/20/20 split are applied (25,920 / 8,640 / 8,640);
- `split_info.json` records the split boundaries and summary statistics.

The processed files contain only aggregate counts. No function, application, user or request identifiers are kept.

## Regenerating the processed data from the raw traces

1. Download the raw files into:
   - `data/raw/azure/invocations_per_function_md.anon.d01.csv` … `d14.csv`, from `azurefunctions-dataset2019.tar.xz` in the Azure Public Dataset;
   - `data/raw/huawei/R{1..5}/day_00.csv` … `day_30.csv`. These are the per-region request tables of the 2025 Huawei release. `preprocessing/preprocess_huawei.py` reads the cumulative-seconds column `time` (and `requestID` for one integrity check).
2. Run from the repository root:

   ```
   py -3.11 preprocessing/preprocess_azure.py     # -> data/processed/azure/full_series.csv
   py -3.11 scripts/regenerate_features.py        # -> azure train/val/test.csv (lags, burn-in, split)
   py -3.11 preprocessing/preprocess_huawei.py    # -> data/processed/huawei/*/full_series.csv
   py -3.11 scripts/preprocess_huawei.py          # -> huawei */train/val/test.csv + split_info.json
   ```

`preprocessing/feature_engineering.py` is the original lag-only script. It is kept for history and is not part of the pipeline.

Verified for the revision (2026-12-04): re-running the two split scripts on the committed `full_series.csv` files reproduces the committed train/val/test files exactly. The raw → `full_series.csv` step was not re-executed for the revision, because the raw traces are not stored in this repository.
