# Success thresholds: frozen 2026-10-19 before any validation-seed (30-39) or fresh-seed result was seen

Primary statistic: the per-seed paired difference (candidate minus reference), averaged over the 8 scenarios. We report the 95% paired t-interval and apply Holm correction across the primary confirmatory family.

| Cat | Applies to | PASS requires (all conditions) |
|---|---|---|
| A: service | idea 1, idea 5 | Affected-zone service rate (service_A) ≥ ref + 2.0 pp (Holm-adjusted lower CI > 0), AND profit ≥ ref − 0.5%, where ref = the service-weighted CUSUM-SMPC config whose mean validation profit is closest to the candidate's while not lower. |
| B: systems | idea 2, idea 3 | Isolated serial p95 decision latency ≤ 0.70 × ref, AND profit lower CI ≥ −1% of ref, where ref = frozen CUSUM-SMPC (H=20,S=5). If a fixed-H config reaches the same latency, the candidate must also beat that fixed-H at matched compute (profit CI excludes 0) to count as an *innovation* and not just as retuning. |
| C: fairness | idea 5 | Worst-zone service ≥ ref + 2 pp, AND max deprivation ≤ ref − 2 pp, AND profit ≥ ref − 1%, with ref = the service-weighted baseline at matched profit. |
| D: robustness | idea 4 | Profit ≥ ref in at least 6 of 8 scenarios and in no scenario worse than −1%. |
| E: decentralised | idea 6 | Profit ≥ 97% of centralised CUSUM-SMPC, AND a ≥1.5x misreport gives the misreporting zone < +1% gain (a manipulation check, not an IC proof). |
| F: queue | idea 7 | Inside the queue environment (p=0.3): mean wait −10% OR abandonments −5%, at profit ≥ ref − 0.5% vs queue-env CUSUM-SMPC, AND the same direction at p=0.6 and with a mis-specified p_plan (robustness). Comparisons are only valid within the queue environment. |

A candidate that PASSes still needs: no solver failures, vehicle conservation error < 1e-6, and passenger conservation error < 1e-6 (queue env).
Choosing P7 (decision A/B) requires at least one PASS on fresh seeds in Brooklyn, with the same sign in Shenzhen.
Otherwise the decision is C/D/E, as defined in the brief.
