# Phase 0: review of Part 1 and corrections

**Input:** `paper/Part1_changes.tex` (Part 1 text edits). **Output:** `paper/Part1_reviewed.tex`.
`Part1_changes.tex` is left exactly as it was; all corrections are in the new file.

Every number below was recomputed from the stored results in `results/` (frozen v12), not copied from the text.

## What was kept
Most of Part 1 is kept as written: the scale-to-zero paragraph (R2.1), the Static-P90 rationale (R2.3), the Results roadmap (R2.4), the Gaussian Safety Baseline subsection (R2.5), the CVaR_z interpretation (R2.7), Future Work (R2.8), the Table II references (R2.9), the dataset citations (R2.10), the Phase 1 Static P90 correction (R1.5), the unit renaming (R1.8, R2.17), the limitations, and the housekeeping fixes. All seven new bibliography entries were checked against Crossref and are correct.

## What was changed, and why

| # | Change | Reason (with evidence) |
|---|---|---|
| 1 | **Citations in §I–II remapped** (about 20 `\cite` keys) | The body text cited an old numbering of the bibliography. Examples: PipeCo cited Pickands (ref29 → ref20), FaaSLight cited the autoscaling taxonomy (ref27 → ref11), SLIMSTART cited Zero-Touch (ref28 → ref15), EVT cited SLIMSTART (ref15 → ref29), DFAAS / delay-tolerant FaaS cited the MPC paper (ref31 → ref17, Segarra). The "LLM reasoning in Knative" sentence had no matching reference, so it was replaced with HotC (ref10), which was in Table I but never cited in the text. All 38 entries are now cited and correctly matched. **Please check** that ref17 (Segarra, SoCC '24) is the right source for "DFAAS". |
| 2 | Ablation ranges corrected | "Dynamic volatility trims cost by 2.8–5.5%" was wrong: TCN C1→C2 is 239.1M → 235.8M = **−1.4%**, so the range is **1.4–5.5%**. The extreme-SLA loss range is **0.30–0.41 pp** (not 0.33–0.41; Reactive C3→C4 is 0.30). Dynamic σ lowers extreme SLA in **all four** pairs; the text now says so. |
| 3 | "Accounts for 94% of cold-start reductions" reworded | C0→C1 removes **94.4%** of TCN's unbuffered cold starts, which is **96.5%** of the total reduction achieved by C4. The text now says "removes about 94% of unbuffered cold starts". |
| 4 | Huawei claims limited to **Combined** (abstract, §VIII-C, conclusion) | Only Huawei Combined was ever simulated. `results/phase2/huawei/R1–R5/` contain only EVT parameters, so "95–99% on six Huawei series" was unsupported. R1–R5 remain in the ξ / ratio analysis (14 pairs), which *is* supported. Full R1–R5 runs are planned in Phase 4. |
| 5 | **Huawei section rewritten**; Table X gains **Total Cost + Cold Start Rate**; new **Huawei Phase 1 table** | The data already existed (`results/phase*/huawei/combined/comparison.csv`), so writing "Table X omits cost" was unnecessary. Key facts: RiskAware(TCN) costs **3.47M** against **5.81M** for RiskAware(Reactive), i.e. **40% cheaper**. On Huawei, wrapping **raises** cost for every model (unbuffered request SLA is only 0.80–0.93). |
| 6 | TCN-vs-Reactive explanation replaced with measured facts | The old explanation ("mean-reverting inertia", "higher ξ leaves it more exposed") was **wrong**. Per-timestep diagnostics show the TCN base forecast is *more* accurate on the 151 extreme steps (mean under-prediction 374 vs. 543). Reactive wins only because its σ_t is 2.4× larger, so its buffer is 1.7× larger. Higher ξ gives a *larger* multiplier, not more exposure. About 90% of all cold starts fall in the 1.75% of extreme minutes. |
| 7 | **Selection rule removed** (SLA_req ≥ 0.9995 and SLA_ext ≥ 0.994) | The threshold of 0.994 sits just under C4's 0.9944, so it looks reverse-engineered. It will be re-derived from the full EVT/Gaussian frontier (Phase 2). The C2/C3/C4 trade-off is now stated factually. |
| 8 | **Concessions on EVT-vs-Gaussian held back** (abstract, §VIII-B, conclusion) | Statements such as "should be understood as … rather than demonstrated superiority in calibration" pre-empted the calibration backtest (Phase 1), which is the test the reviewer asks for. The structural fact that both methods lie on one K-curve is kept (it is true, and the reviewer already knows it). The conclusion is marked `% PLACEHOLDER`. Matching value checked: Gaussian needs **α ≈ 0.99998** (not 0.99997) to reach K = 4.2949. |
| 9 | McNeil–Frey sentence softened | The code standardizes training residuals by the **global** σ_train (`models/risk_aware.py` L139–150) and applies the **rolling** σ_t only at inference. That is not McNeil–Frey's conditional standardization; the text now says "inspired by" and states the difference. |
| 10 | **Figures 2, 3, 4 added** (they were referenced but did not exist) | New plots from stored data (`scripts/revision1/make_data_figures.py` → `graphs/revision1/phase0/`): the Azure series with split boundaries; the Azure train/test distribution with train P90/P99 (the old plot marked the full-series P99 of 778,696, not the train P99 of 785,458 used in the paper); Huawei R1–R5 + Combined as small multiples (the old stacked plot was unreadable). All axes say "invocations per minute" (R1.8). |
| 11 | Cold-start reduction figure regenerated | The old figure's own title said "> 98% on both datasets", but Huawei TCN is −95.5%. The new figure shows all 5 models, and the caption now gives the correct ranges (Azure 88.6–98.2%, Huawei 95.5–98.7%). |
| 12 | Static P90 added as a reference row in Table V | R1.5 asked for it to be in the head-to-head comparison. A full treatment comes in Phase 4. |
| 13 | Code availability now gives the public GitHub URL | The repository is public. Release tag / DOI to follow in Phase 8. |
| 14 | Minor | Joosen pages 938–953 added; O(1) → "O(W), constant for fixed W"; Huawei mean demand stated as 289 vs. 651,017 invocations/min (more than three orders of magnitude); "Figure 1" → `\ref{fig:architecture}`. |

## Verification
- `py -3.11 scripts/revision1/check_tex.py paper/Part1_reviewed.tex`: no structural problems. Environments and braces are balanced, all 47 `\ref` targets and all 38 `\cite` keys resolve, all images exist, there are no control characters, and there are no hard-coded figure numbers.
- No TeX compiler is installed on this machine, so the PDF has **not** been compiled. Compile it in Overleaf / TeX before submission.
- Seven `% PLACEHOLDER-…` markers flag text that depends on later phases (calibration backtest, frontier, Gate A, release tag).

## New facts worth keeping for later phases
- In all four ablation pairs, dynamic σ_t costs extreme SLA (−0.30 to −0.41 pp). This is a hypothesis to test in Phase 1: the rolling σ may lag at spike onset.
- The Huawei test-max / train-P99 ratio by region: R1 6.82×, R2 5.00×, R4 2.85×, R5 1.42×, R3 1.29×, Combined 5.02×. This gives a natural shift gradient for Phase 5.
- Extreme-set sizes for a broader tail definition (Phase 3): train-P95 gives |E| = **288** on Azure and **540** on Huawei (not ≈187).
