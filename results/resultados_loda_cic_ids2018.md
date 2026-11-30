# LODA on NF-CSE-CIC-IDS2018 (online protocol)

Evaluation of `river.anomaly.LODA` on NF-CSE-CIC-IDS2018 v1 with the online
protocol. The model learns from benign warm-up flows, the threshold is
selected on the validation set, and during evaluation the detector is updated
with each flow it does not flag as anomalous. The test set is evaluated once.

A hyperparameter sweep was run on the dataset before the repeated runs.
This document supersedes the earlier LODA results on CIC, which were
obtained with a frozen detector and are no longer comparable.

## Metadata

| Field | Value |
|---|---|
| Run date | 2026-11-10 |
| Branch | `loda-online-evaluation` |
| Base commit | `303f735` |
| Scripts | `loda_detector.py`, `multiexecution_cic.py` |
| Sweep | 45 configurations (5 scalers × 3 `n_bins` × 3 `n_random_cuts`), seed 42 |
| Multi-seed evaluation | 12 runs (seeds 0-11) with the best configuration |
| Python | 3.12.3 |
| river | 0.26.1 |
| pandas | 3.1.0 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |

## Dataset and splits

| Dataset | Total flows | Benign flows | Anomalies | Size |
|---|---:|---:|---:|---:|
| NF-CSE-CIC-IDS2018 (v1) | 8,392,399 | 7,373,196 | 1,019,203 | 592 MB |

| Set | Flows |
|---|---:|
| Scaler | 1,000 benign flows |
| Training (warm-up) | 100,000 benign flows |
| Validation | 509,602 benign flows + 509,602 anomalies |
| Test | 509,601 benign flows + 509,601 anomalies |

Features (`FEATURES` in `config.yaml`):

```text
IPV4_SRC_ADDR, IPV4_DST_ADDR, L4_DST_PORT, L4_SRC_PORT, PROTOCOL,
IN_BYTES, OUT_BYTES, FLOW_DURATION_MILLISECONDS, Label
```

The `Attack` column is dropped before creating the splits.

## Protocol

| Parameter | Value |
|---|---|
| `FILENAME` | `/tmp/opencode/NF-CSE-CIC-IDS2018-shuffled.csv` |
| CSV shuffling | `random.seed(42)` |
| `FLOWS_TRAIN_SCALER` | 1,000 |
| `FLOWS_TRAIN_OML` | 100,000 |
| `SELECTION_METRIC` | F1 |
| Quantile grid | `0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99` |
| Threshold | quantile `q` of the training scores |
| Updates | online using flows not flagged as anomalous |

The CSV is shuffled once, so each flow is assigned to a fixed set. Each seed
changes the order within the sets and LODA's random projections. The standard
deviation therefore measures sensitivity to the online learning order rather
than variability of the split.

## Hyperparameter sweep

Full grid of 45 configurations using seed 42:

- 5 scalers: `MaxAbsScaler`, `MinMaxScaler`, `Normalizer`, `RobustScaler`,
  `StandardScaler`.
- 3 values for `n_bins`: 5, 10, 20.
- 3 values for `n_random_cuts`: 50, 100, 200.

Best configuration by scaler based on validation F1:

| Scaler | Bins | Cuts | q | Validation F1 | Test F1 | Test FPR |
|---|---:|---:|---:|---:|---:|---:|
| **Normalizer** | **5** | **100** | **0.90** | **90.2930%** | **90.2535%** | **12.6707%** |
| Normalizer | 5 | 200 | 0.85 | 88.5799% | 88.5396% | 17.1754% |
| RobustScaler | 5 | 200 | 0.70 | 84.6949% | 84.6487% | 29.0357% |
| StandardScaler | 20 | 50 | 0.70 | 84.2154% | 84.1552% | 29.6304% |
| MinMaxScaler | 10 | 200 | 0.70 | 83.1539% | 83.1084% | 30.2474% |
| MaxAbsScaler | 20 | 200 | 0.60 | 81.8964% | 81.8377% | 36.3504% |

All seven top configurations by validation F1 use `Normalizer`, so the choice
does not hinge on a close tie. The other scalers achieve roughly 82-85% F1
with roughly 29-36% FPR.

Selected configuration: **`Normalizer`, `n_bins=5`, `n_random_cuts=100`**.

The full sweep is in `resultados/barrido_loda_cic/`:

- `resumen_barrido_loda_cic.json`
- `resultados_barrido_loda_cic.md` (all 45 configurations)
- `part1/raw/` and `part2/raw/` (one JSON file per configuration)

## Results across 12 seeds

| Split | Accuracy | Recall | FPR | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| Validation | 90.4025 ± 4.2028% | 91.9228 ± 2.0002% | 11.1178 ± 9.5557% | 89.8450 ± 6.5847% | 90.6951 ± 3.2472% |
| Test | 90.3442 ± 4.1900% | 91.8797 ± 1.9985% | 11.1913 ± 9.5363% | 89.7759 ± 6.5839% | 90.6385 ± 3.2366% |

Selected threshold: q = 0.9167 ± 0.0718. Test time: 0.0956 ± 0.0037
ms/flow.

### Per-seed results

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

### Seed 8 is an outlier

Eleven of the twelve seeds select q ≥ 0.90 and fall within a narrow range:

- Test F1: 89.94-93.40%.
- Test FPR: 3.92-13.10%.

Seed 8 selects q = 0.70 on the validation set and is a clear outlier: F1 80.92%,
FPR 40.24%. Excluding it, the other seeds yield F1 **91.52 ± 1.11%** and FPR
**8.55 ± 2.83%**.

The model is stable; what varies is which quantile validation selects. The same
pattern was observed on NF-UNSW-NB15-v2. Fixing q in the 0.90-0.95 range would
reduce much of the spread. This is left for future analysis to keep the main
protocol unchanged.

## Comparison with the previous protocol

The previously published LODA results for CIC (F1 ≈ 83.94%, FPR ≈ 30.17%)
were obtained with the detector frozen during validation and configured with
`StandardScaler`, `n_bins=10`, and `n_random_cuts=100`. With the online
protocol and `Normalizer`, `n_bins=5`, and `n_random_cuts=100`, mean F1 rises
to 90.64% and mean FPR falls to 11.19%, with greater variability.

## Files

- `resultados/multisemilla_loda_cic/`: final results.
  - `raw/`: one JSON file per seed.
  - `resumen_multisemilla_loda_cic.json`: full aggregate summary.
  - `resultados_multisemilla_loda_cic.md`: tables from this document.
- `resultados/barrido_loda_cic/`: hyperparameter sweep.
- `loda_detector.py`: implementation of the online protocol.
- `multiexecution_cic.py`: driver for repeated runs; LODA uses `Normalizer`, 5, 100.
