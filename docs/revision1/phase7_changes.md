# Revision 1, Phase 7: Manuscript integration

Date: 2026-12-04 · Branch `revision-1` · File: `paper/Part1_reviewed.tex` (1,882 → about 2,160 lines; diff +556 / −276)

This note is for the authors reviewing the revised manuscript. It lists what changed where, what was removed, and what still needs a human decision before submission.

## 1. Checks (all pass)

| check | script | result |
|---|---|---|
| every number in the prose, recomputed from the frozen revision1 CSVs and matched at the printed precision; every generated table present verbatim; stale-string sweep | `scripts/revision1/verify_paper_numbers.py` | **240/240** |
| environments, braces, `\ref`/`\cite` targets, unused bibitems, images resolvable via `\graphicspath`, placeholders, hard-coded Fig./Table numbers | `scripts/revision1/check_tex.py` | no problems; only `PLACEHOLDER-PHASE8` (code availability, line ~1942) remains |
| tables | `scripts/revision1/phase7_paper_tables.py` → `results/revision1/phase7_paper/tables/*.tex` | 17 tables; gate: θ = P90 reproduces the headline |
| figures | `scripts/revision1/phase7_figures.py` → `graphs/revision1/phase7/` | `dynamic_buffer.png`, `cold_start_reduction.png` |

**Not done here:** pdflatex compile. There is no TeX installation on this machine, so compile in Overleaf. Upload `graphs/revision1/phase0,1,2,4,5,7/` next to the paper's relative path `../graphs/revision1/...`, or flatten the `\graphicspath`.

Re-run `verify_paper_numbers.py` after any manual edit to the prose.

## 2. What changed, section by section

| section | change |
|---|---|
| Abstract | Rewritten around the fixed calibration: calibration result (Gaussian 3.7× nominal; EVT 1.34% / 0.91%), headline SLA and cold-start numbers, cost as an SLA instrument (break-even 13.4:1 / 16.1:1), frontier framing, CQR comparison, recalibration, < 4 ms per decision. Placeholder removed. |
| Contributions | Four bullets: consistent conditional-EVT fit; out-of-sample backtest; matched-SLA frontier comparisons; generalization and robustness. |
| §V Method | Steps 2–3 now standardize by the causal rolling σ (W = 30, n − W residuals); the McNeil–Frey paragraph explains the change from the submitted σ_train fit; algorithm line updated; `\label{sec:method}` added; Gaussian-baseline pointer uses `\ref`. |
| §V complexity | Measured overhead added (TCN 1.35 ms median, wrapper 23 µs, < 4 ms p99, training 1.9–3.6 min, GPD ~10 ms), plus the streaming-controller equivalence. |
| §VI Setup | Reproducibility row says "GPD on z = ε/σ^(W)". The extreme-threshold paragraph adds the P95 sets (|E| = 288 / 540) and the bootstrap. "Experimental Phases" is replaced by an "Experiments" list plus an audit paragraph. |
| §VII Results | New roadmap. The "Phase N" headings are gone. The new subsection order is listed below. |
| §VIII Discussion | Rewritten: any buffer does most of the work; when EVT adds value; cost is an SLA instrument; comparison with Gaussian (by outcomes); cross-provider; sensitivity. Limitations updated (calibration item rewritten around the Phase 5 result; new "cost efficiency on stationary workloads" item; simulation item cites the controller equivalence). Future work: 5 items (burst-aware tails, hybrid quantile + GPD, concurrency, multi-step, live testbed / DRO). |
| Conclusion | Rewritten to match the evidence above. |
| References | ref39 Kupiec 1995; ref40 Christoffersen 1998; ref41 Lei et al. 2018 (split conformal); ref42 Gibbs & Candès 2021 (ACI); ref43 Romano et al. 2019 (CQR). `thebibliography{43}`. |

The new subsection order in §VII Results:
1. Forecasting baselines (Azure).
2. Risk-aware EVT–CVaR provisioning: Table `phase2_results`, Fig. `dynamic_buffer`, Table `evt_azure`, CVaR_z interpretation.
3. Out-of-sample calibration backtest: Tables `calibration_alpha` and `calibration`, Fig. `reliability_tcn`.
4. Cost–SLA frontier and 2×2 ablation: Table `ablation_results_sla_cost`, Fig. `frontier_extreme_sla`, Table `sigma_matched`, selection rule, Fig. `regions_selection`.
5. Sensitivity (α, W, θ).
6. Statistical robustness: seeds and bootstrap tables.
7. Comparators: Table `static_baselines`, Table `comparators`, Fig. `comparators_tcn`.
8. Generalization (Huawei): the existing Huawei baseline table (kept verbatim, retitled), the new wrapped table, Fig. `cold_start_reduction`, Table `regions`, Table `extreme_diag`.
9. Distribution shift and recalibration: Table `recalibration`, Fig. `recalibration`.
10. Cross-dataset tail analysis: Table `evt_gaussian_ratio`.
11. Cost-ratio sensitivity: Table `cost_ratio_sensitivity`.

### Removed from the submitted version
- **Figures:** `sensitivity_curves`, `interaction_plots`, `tail_heaviness` and `evt_multiplier`. All four were computed with the original σ_train fit; their content is now carried by the sensitivity, tail-ratio and calibration tables.
- **Table:** `tab:bootstrap_ci`, which was superseded by the seed and bootstrap tables.
- **Text:** the Phase 1/2 and Gate A placeholders.

### Plot relabelling
The Phase 1/2/4 plot scripts were re-run with the labels "original fit" (v12) and "fixed fit"; "Phase" wording was dropped. This changed 6 PNGs under `graphs/revision1/phase1,2,4/`.

## 3. Errors caught by the number check (fixed in the manuscript)

| draft claim | corrected | source |
|---|---|---|
| Seasonal Naive exceedance 0.21 "under every method" | 0.21 is the *original* fit; under the fixed fit: EVT 4.2%, empirical 3.9%, Gaussian 24%. The ~3% level bias was confirmed (mean test error 19,441 ≈ 3.0% of demand). | calibration_long.csv |
| all-model regional VaR exceedance 0.09–1.25% | 0.09–1.26% | region_evt.csv |
| Huawei TCN McNeil–Frey p = 0.009 | p < 0.01 (bootstrap p = 0.0095) | calibration_long.csv |
| Azure extreme SLA "at least 0.9960" | at least 0.9959 (Seasonal Naive 0.99598) | headline.csv |
| C4 vs C2 cost, Huawei: +97.0% | +96.9% | ablation.csv |
| "static σ reaches the same SLA 12–21% more cheaply" | dynamic costs 12–21% *more* than static. The two phrasings have different bases; static is 11–17% cheaper. | matched.csv |
| always-dynamic regret 4–6% | 4–5% | selection_rule.csv |
| CQR cheaper than EVT on Azure by 22–25% (4 places, abstract included) | 17–25%. Request targets go as low as 17%. | phase4 matched.csv |
| LS/SN cheaper than TCN by 2–13% (2 places) | 2–22% (R2 up to 22%) | model_matched.csv |
| "1.1–2.0× the unbuffered cost" (all models) | true for the TCN only (1.10–1.97×); across all models it is 0.71–4.36×. Now stated for the TCN. | region_results.csv |

## 4. Open items for the authors

1. **Compile in Overleaf.** Check float placement: 6 wide tables/figures use `table*`/`figure*`. The manuscript is now ~280 lines longer, so check the journal's length guidance.
2. **Reference page numbers.** For ref42 (NeurIPS 34, pp. 1660–1672) and ref43 (NeurIPS 32, pp. 3543–3553), the titles, authors and years were verified against arXiv, but the proceedings page numbers were not. Check them, or drop the page numbers.
3. **ref17 (Segarra):** confirm that it is the right citation for asynchronous / delay-tolerant workloads in Limitations item 1.
4. **Wording you may want to tone down:**
   - The abstract and conclusion now state plainly that the buffer costs more than no buffer at 10:1, and that a conformalized Quantile-TCN is 17–25% cheaper on Azure. These are the honest results and the reviewers asked for them (R1.2, R1.5), but they change the paper's pitch.
   - The response letter (Phase 9) should present them as a reframing: an SLA instrument that is calibrated and robust under shift.
5. **Code availability:** `PLACEHOLDER-PHASE8` (release tag / Zenodo DOI) is left for Phase 8.
