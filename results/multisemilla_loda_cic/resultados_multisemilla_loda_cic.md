# LODA on NF-CSE-CIC-IDS2018 with the online protocol

Twelve runs (seeds 0-11) of LODA on the shuffled NF-CSE-CIC-IDS2018 CSV.
The threshold is selected on the validation set, and the test set is evaluated
once while the model updates online using flows it does not flag as anomalous.

## Configuration

| Parameter | Value |
|---|---|
| `scaling_type` | `Normalizer` |
| `n_bins` | 5 |
| `n_random_cuts` | 100 |
| Warm-up flows | 100000 |
| Selection criterion | Validation F1 |
| Quantile grid | 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99 |
| Seeds | 0-11 |

The configuration was chosen in a prior sweep of 45 combinations
(5 scalers × 3 `n_bins` values × 3 `n_random_cuts` values) using seed 42
(`resultados/barrido_loda_cic/`).

## Aggregate results (mean ± standard deviation)

| Split | Accuracy | Recall | FPR | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| Validation | 90.4025 ± 4.2028% | 91.9228 ± 2.0002% | 11.1178 ± 9.5557% | 89.8450 ± 6.5847% | 90.6951 ± 3.2472% |
| Test | 90.3442 ± 4.1900% | 91.8797 ± 1.9985% | 11.1913 ± 9.5363% | 89.7759 ± 6.5839% | 90.6385 ± 3.2366% |

Selected threshold: q = 0.9167 ± 0.0718. Test time: 0.0956 ± 0.0037 ms/flow.

## Per-seed results

| Seed | q | Threshold | Validation F1 | Validation FPR | Test F1 | Test FPR |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.95 | -3.316768 | 91.2950% | 10.3339% | 91.2689% | 10.3346% |
| 1 | 0.90 | -3.007146 | 90.1240% | 13.0641% | 90.0810% | 13.1004% |
| 2 | 0.90 | -3.684186 | 90.6557% | 11.8147% | 90.6317% | 11.8028% |
| 3 | 0.95 | -2.705487 | 93.4056% | 5.4735% | 93.3990% | 5.4490% |
| 4 | 0.95 | -3.677108 | 90.9584% | 6.1809% | 90.9846% | 6.1454% |
| 5 | 0.95 | -3.292766 | 92.7901% | 6.9230% | 92.7732% | 6.9107% |
| 6 | 0.95 | -3.189214 | 89.9223% | 9.9356% | 89.9438% | 9.6008% |
| 7 | 0.95 | -2.808453 | 92.0737% | 8.5531% | 92.0511% | 8.5626% |
| 8 | 0.70 | -3.524685 | 80.9410% | 40.2944% | 80.9223% | 40.2364% |
| 9 | 0.95 | -2.233785 | 91.8916% | 3.9929% | 91.9384% | 3.9180% |
| 10 | 0.90 | -3.151870 | 91.7974% | 9.1897% | 91.2020% | 10.5804% |
| 11 | 0.95 | -3.202862 | 92.4863% | 7.6577% | 92.4658% | 7.6544% |

## Comparison with the previous protocol

The previously published LODA results for CIC (F1 ≈ 83.94%, FPR ≈ 30.17%)
were obtained with the detector frozen during validation and configured with
`StandardScaler`, `n_bins=10`, and `n_random_cuts=100`. With the online
protocol and `Normalizer`, `n_bins=5`, and `n_random_cuts=100`, mean F1
rises to 90.64% and mean FPR falls to 11.19%. Variability across seeds is
high, however: the standard deviation is 3.24 percentage points for F1 and
9.54 for FPR.

## Seed 8 is an outlier

Eleven of the twelve seeds select q ≥ 0.90 and fall within a narrow range:

- Test F1: 89.94-93.40%
- Test FPR: 3.92-13.10%

Seed 8 selects q = 0.70 on the validation set and is a clear outlier: F1 80.92%,
FPR 40.24%. Excluding it, the other seeds yield F1 **91.52 ± 1.11%** and FPR
**8.55 ± 2.83%**.

The same pattern appears in NF-UNSW-NB15-v2: the model is stable, but
validation can select a quantile that yields an overly permissive threshold.
Fixing q in the 0.90-0.95 range would eliminate much of the spread. This is
left for future analysis to keep the main protocol unchanged.

The sweep also showed that `Normalizer` outperforms the other scalers on
this dataset. The remaining configurations achieve roughly 82-85% F1
with roughly 29-36% FPR.

## Files

- `raw/`: one JSON file per seed.
- `resumen_multisemilla_loda_cic.json`: full aggregate summary.
