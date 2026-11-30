# Repeated runs of SAD and LODA on NF-UNSW-NB15 and NF-UNSW-NB15-v2 with multiple seeds

Evaluation of `river.anomaly.StandardAbsoluteDeviation` (SAD) and
`river.anomaly.LODA` with 12 runs per model and dataset, following the
`multiexecution.py` scheme: each flow stays in its assigned scaler, training,
validation, or test set. Each seed changes only the order within those sets.
For LODA, the same seed also controls the model's random projections.

The goal is to supplement the single-run results in `resultados_sad_unsw.md`,
`resultados_loda_unsw.md`, and `resultados_loda_unsw_v2.md` with mean ± standard
deviation, as the main pipeline does for One-Class SVM.

## Metadata

| Field | Value |
|---|---|
| Run date | 2026-11-03 |
| Branch | `feature/more-models` |
| Commit | `dfde77c` + local changes (`sad_detector.py`, `multiexecution_sad_loda.py`, this document) |
| Script | `multiexecution_sad_loda.py` |
| Runs | 48 (12 seeds × 2 models × 2 datasets) |
| Seeds | `0`–`11` |
| Total duration | 2,693.02 s (44 min 53 s) |
| Python | 3.12.3 |
| river | 0.26.1 |
| pandas | 3.1.0 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| PyYAML | 6.0.3 |

## Protocol

Each run is a separate process that calls the model script with `--seed <s>`
and `--output-json`. The protocol is the same as previously documented:

- **SAD**: one detector per feature, `max` aggregation, and `MaxAbsScaler`.
  The threshold is selected on the validation set from a grid of 0.0–10.0σ
  in steps of 0.1 (104 candidates). The model is reevaluated online, and the
  test set is evaluated once.
- **LODA**: direct training on the 100,000 benign flows, with
  `StandardScaler`, `n_bins=10`, and `n_random_cuts=100`. The threshold is
  selected as a quantile of the training scores from the grid
  `0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99`. The detector is frozen during
  validation and testing.

Common parameters:

| Parameter | Value |
|---|---|
| `FLOWS_TRAIN_SCALER` | 1,000 |
| `FLOWS_TRAIN_OML` | 100,000 |
| `VALIDATION_RATIO` | 0.5 |
| `SELECTION_METRIC` | `f1` |
| Splits | Same as in `hyperparameter_optimization.py` (see the following table) |

| Dataset | Total flows | Benign flows | Anomalies | Validation (benign/anomalous) | Test (benign/anomalous) |
|---|---:|---:|---:|---:|---:|
| NF-UNSW-NB15 | 1,623,118 | 1,550,712 | 72,406 | 36,203 / 36,203 | 36,203 / 36,203 |
| NF-UNSW-NB15-v2 | 2,390,275 | 2,295,222 | 95,053 | 47,526 / 47,526 | 47,527 / 47,527 |

> **What the standard deviation measures.** As in `multiexecution.py`, the
> split is fixed across seeds: each flow stays in the same set. The standard
> deviation measures the effect of the online learning order and, for LODA,
> the random projections. Measuring split variability would require shuffling
> the CSV with a different seed for each run.

## Aggregate results (mean ± standard deviation, n = 12)

### SAD

| Dataset | Parameter | Set | Accuracy | Recall | FPR | Precision | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| NF-UNSW-NB15 | threshold 4.8250σ ± 0.1288σ | Validation | 98.0871 ± 0.4059% | 100.0000 ± 0.0000% | 3.8259 ± 0.8118% | 96.3205 ± 0.7498% | 98.1244 ± 0.3899% |
| NF-UNSW-NB15 | | **Test** | **97.6051 ± 0.3651%** | **100.0000 ± 0.0000%** | **4.7899 ± 0.7302%** | **95.4333 ± 0.6622%** | **97.6622 ± 0.3475%** |
| NF-UNSW-NB15-v2 | threshold 6.2500σ ± 0.7416σ | Validation | 99.8176 ± 0.0044% | 100.0000 ± 0.0000% | 0.3647 ± 0.0087% | 99.6366 ± 0.0087% | 99.8180 ± 0.0043% |
| NF-UNSW-NB15-v2 | | **Test** | **99.8894 ± 0.0047%** | **100.0000 ± 0.0000%** | **0.2213 ± 0.0094%** | **99.7792 ± 0.0094%** | **99.8895 ± 0.0047%** |

### LODA

| Dataset | Parameter | Set | Accuracy | Recall | FPR | Precision | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| NF-UNSW-NB15 | q 0.9042 ± 0.0144 | Validation | 96.0733 ± 0.4651% | 99.6713 ± 1.1387% | 7.5247 ± 1.4501% | 93.0050 ± 1.2380% | 96.2109 ± 0.4337% |
| NF-UNSW-NB15 | | **Test** | **95.0337 ± 0.4223%** | **99.6962 ± 1.0525%** | **9.6288 ± 1.3981%** | **91.2137 ± 1.1336%** | **95.2561 ± 0.3819%** |
| NF-UNSW-NB15-v2 | q 0.9533 ± 0.0115 | Validation | 98.6617 ± 0.3714% | 99.9995 ± 0.0018% | 2.6761 ± 0.7444% | 97.3984 ± 0.7178% | 98.6806 ± 0.3646% |
| NF-UNSW-NB15-v2 | | **Test** | **98.8770 ± 0.3137%** | **99.9998 ± 0.0006%** | **2.2459 ± 0.6279%** | **97.8068 ± 0.6098%** | **98.8903 ± 0.3091%** |

## Per-run results (test)

### SAD — NF-UNSW-NB15

| Seed | Threshold | Validation F1 | Validation FPR | Test accuracy | Test recall | Test FPR | Test precision | Test F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4.5σ | 98.4218% | 3.2069% | 97.8800% | 100.0000% | 4.2400% | 95.9325% | 97.9240% |
| 1 | 4.9σ | 97.5559% | 5.0106% | 97.0707% | 100.0000% | 5.8586% | 94.4656% | 97.1541% |
| 2 | 4.9σ | 98.4218% | 3.2069% | 97.8800% | 100.0000% | 4.2400% | 95.9325% | 97.9240% |
| 3 | 4.9σ | 97.5546% | 5.0134% | 97.0610% | 100.0000% | 5.8780% | 94.4484% | 97.1449% |
| 4 | 4.9σ | 98.4085% | 3.2345% | 97.8676% | 100.0000% | 4.2648% | 95.9096% | 97.9121% |
| 5 | 4.9σ | 97.5993% | 4.9195% | 97.1121% | 100.0000% | 5.7758% | 94.5396% | 97.1932% |
| 6 | 4.8σ | 98.4218% | 3.2069% | 97.8800% | 100.0000% | 4.2400% | 95.9325% | 97.9240% |
| 7 | 4.9σ | 98.4433% | 3.1627% | 97.8980% | 100.0000% | 4.2041% | 95.9655% | 97.9412% |
| 8 | 4.7σ | 98.4218% | 3.2069% | 97.8814% | 100.0000% | 4.2372% | 95.9350% | 97.9253% |
| 9 | 4.7σ | 98.4218% | 3.2069% | 97.8800% | 100.0000% | 4.2400% | 95.9325% | 97.9240% |
| 10 | 4.9σ | 97.7825% | 4.5355% | 97.2778% | 100.0000% | 5.4443% | 94.8368% | 97.3500% |
| 11 | 4.9σ | 98.0394% | 3.9997% | 97.5720% | 100.0000% | 4.8560% | 95.3689% | 97.6296% |

### SAD — NF-UNSW-NB15-v2

| Seed | Threshold | Validation F1 | Validation FPR | Test accuracy | Test recall | Test FPR | Test precision | Test F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.3σ | 99.8162% | 0.3682% | 99.8874% | 100.0000% | 0.2251% | 99.7754% | 99.8876% |
| 1 | 5.7σ | 99.8162% | 0.3682% | 99.8874% | 100.0000% | 0.2251% | 99.7754% | 99.8876% |
| 2 | 7.4σ | 99.8309% | 0.3388% | 99.9022% | 100.0000% | 0.1957% | 99.8047% | 99.9023% |
| 3 | 5.7σ | 99.8162% | 0.3682% | 99.8874% | 100.0000% | 0.2251% | 99.7754% | 99.8876% |
| 4 | 6.5σ | 99.8162% | 0.3682% | 99.8874% | 100.0000% | 0.2251% | 99.7754% | 99.8876% |
| 5 | 5.7σ | 99.8162% | 0.3682% | 99.8874% | 100.0000% | 0.2251% | 99.7754% | 99.8876% |
| 6 | 6.3σ | 99.8162% | 0.3682% | 99.8874% | 100.0000% | 0.2251% | 99.7754% | 99.8876% |
| 7 | 6.4σ | 99.8162% | 0.3682% | 99.8874% | 100.0000% | 0.2251% | 99.7754% | 99.8876% |
| 8 | 7.2σ | 99.8215% | 0.3577% | 99.8958% | 100.0000% | 0.2083% | 99.7921% | 99.8960% |
| 9 | 7.4σ | 99.8173% | 0.3661% | 99.8874% | 100.0000% | 0.2251% | 99.7754% | 99.8876% |
| 10 | 5.7σ | 99.8162% | 0.3682% | 99.8874% | 100.0000% | 0.2251% | 99.7754% | 99.8876% |
| 11 | 5.7σ | 99.8162% | 0.3682% | 99.8874% | 100.0000% | 0.2251% | 99.7754% | 99.8876% |

### LODA — NF-UNSW-NB15

| Seed | q | Validation F1 | Validation FPR | Test accuracy | Test recall | Test FPR | Test precision | Test F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.90 | 95.3714% | 9.7064% | 94.1055% | 100.0000% | 11.7891% | 89.4542% | 94.4336% |
| 1 | 0.90 | 95.9668% | 8.4054% | 94.8651% | 100.0000% | 10.2699% | 90.6866% | 95.1159% |
| 2 | 0.90 | 96.2104% | 7.8778% | 94.9604% | 100.0000% | 10.0793% | 90.8436% | 95.2022% |
| 3 | 0.90 | 96.9550% | 6.2812% | 95.6937% | 100.0000% | 8.6125% | 92.0704% | 95.8715% |
| 4 | 0.90 | 95.7131% | 8.9578% | 94.5460% | 100.0000% | 10.9079% | 90.1649% | 94.8281% |
| 5 | 0.90 | 96.1235% | 8.0656% | 95.1275% | 100.0000% | 9.7450% | 91.1203% | 95.3539% |
| 6 | 0.90 | 96.3268% | 7.6264% | 95.1192% | 100.0000% | 9.7616% | 91.1065% | 95.3463% |
| 7 | 0.90 | 96.2628% | 7.7645% | 94.9728% | 100.0000% | 10.0544% | 90.8641% | 95.2134% |
| 8 | 0.90 | 96.7258% | 6.7702% | 95.4189% | 100.0000% | 9.1622% | 91.6068% | 95.6196% |
| 9 | 0.90 | 96.2040% | 7.8916% | 94.9686% | 100.0000% | 10.0627% | 90.8573% | 95.2097% |
| 10 | 0.90 | 96.6380% | 6.9580% | 95.4921% | 100.0000% | 9.0158% | 91.7298% | 95.6865% |
| 11 | 0.95 | 96.0330% | 3.9914% | 95.1344% | 96.3539% | 6.0851% | 94.0598% | 95.1930% |

### LODA — NF-UNSW-NB15-v2

| Seed | q | Validation F1 | Validation FPR | Test accuracy | Test recall | Test FPR | Test precision | Test F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.95 | 98.6682% | 2.6996% | 98.7986% | 100.0000% | 2.4028% | 97.6535% | 98.8128% |
| 1 | 0.95 | 98.3670% | 3.3203% | 98.6902% | 100.0000% | 2.6196% | 97.4473% | 98.7072% |
| 2 | 0.95 | 98.6938% | 2.6470% | 98.8775% | 100.0000% | 2.2450% | 97.8043% | 98.8899% |
| 3 | 0.99 | 99.7565% | 0.4818% | 99.8296% | 99.9979% | 0.3388% | 99.6624% | 99.8299% |
| 4 | 0.95 | 98.5516% | 2.9394% | 98.8112% | 100.0000% | 2.3776% | 97.6776% | 98.8252% |
| 5 | 0.95 | 98.5270% | 2.9899% | 98.7649% | 100.0000% | 2.4702% | 97.5894% | 98.7800% |
| 6 | 0.95 | 98.4719% | 3.1036% | 98.7544% | 100.0000% | 2.4912% | 97.5693% | 98.7697% |
| 7 | 0.95 | 98.4271% | 3.1961% | 98.5850% | 100.0000% | 2.8300% | 97.2479% | 98.6048% |
| 8 | 0.95 | 98.5526% | 2.9373% | 98.8112% | 100.0000% | 2.3776% | 97.6776% | 98.8252% |
| 9 | 0.95 | 98.8735% | 2.2788% | 98.9511% | 100.0000% | 2.0978% | 97.9453% | 98.9620% |
| 10 | 0.95 | 98.6180% | 2.8027% | 98.7996% | 100.0000% | 2.4007% | 97.6555% | 98.8139% |
| 11 | 0.95 | 98.6600% | 2.7164% | 98.8501% | 100.0000% | 2.2997% | 97.7520% | 98.8632% |

## Timings (mean ± standard deviation, n = 12)

### SAD

| Dataset | Threshold search | Final training | Test | Per-flow test cost | Full run |
|---|---:|---:|---:|---:|---:|
| NF-UNSW-NB15 | 61.2545 ± 0.5415 s | 0.1911 ± 0.0038 s | 0.3764 ± 0.0160 s | 0.0052 ± 0.0002 ms | 70.04 ± 0.57 s |
| NF-UNSW-NB15-v2 | 72.6410 ± 0.6755 s | 0.1892 ± 0.0034 s | 0.5005 ± 0.0157 s | 0.0053 ± 0.0002 ms | 84.38 ± 0.71 s |

### LODA

| Dataset | Training | Training scoring | Validation scoring | Threshold selection | Test scoring | Per-flow test cost | Full run |
|---|---:|---:|---:|---:|---:|---:|---:|
| NF-UNSW-NB15 | 6.0304 ± 0.0460 s | 7.1017 ± 0.1045 s | 5.1351 ± 0.0685 s | 0.0300 ± 0.0011 s | 5.1056 ± 0.0706 s | 0.0705 ± 0.0010 ms | 31.86 ± 0.19 s |
| NF-UNSW-NB15-v2 | 6.0252 ± 0.2162 s | 7.1066 ± 0.1021 s | 6.7462 ± 0.0858 s | 0.0371 ± 0.0004 s | 6.7267 ± 0.1132 s | 0.0708 ± 0.0012 ms | 38.14 ± 0.20 s |

## Comparison with the One-Class SVM pipeline

The One-Class SVM values come from
`resultados_split_entrenamiento_validacion_test.md` (12 runs, mean ±
standard deviation). Both experiments now repeat runs with a fixed split and
vary only the order within the sets. This makes the comparison more direct,
although the library versions differ (river 0.21.1 versus 0.26.1).

| Dataset | Model | Accuracy | Recall | FPR | F1 |
|---|---|---:|---:|---:|---:|
| NF-UNSW-NB15 | One-Class SVM | 97.7703 ± 0.1057% | 99.5007 ± 0.2249% | **3.9601 ± 0.0140%** | 97.8081 ± 0.1064% |
| NF-UNSW-NB15 | SAD | 97.6051 ± 0.3651% | **100.0000 ± 0.0000%** | 4.7899 ± 0.7302% | 97.6622 ± 0.3475% |
| NF-UNSW-NB15 | LODA | 95.0337 ± 0.4223% | 99.6962 ± 1.0525% | 9.6288 ± 1.3981% | 95.2561 ± 0.3819% |
| NF-UNSW-NB15-v2 | One-Class SVM | 99.7514 ± 0.4200% | 99.5210 ± 0.8463% | **0.0182 ± 0.0082%** | 99.7491 ± 0.4254% |
| NF-UNSW-NB15-v2 | **SAD** | **99.8894 ± 0.0047%** | **100.0000 ± 0.0000%** | 0.2213 ± 0.0094% | **99.8895 ± 0.0047%** |
| NF-UNSW-NB15-v2 | LODA | 98.8770 ± 0.3137% | 99.9998 ± 0.0006% | 2.2459 ± 0.6279% | 98.8903 ± 0.3091% |

## Comparison with the previous single runs

| Dataset | Model | Single run | Multi-seed mean | F1 difference |
|---|---|---|---:|---:|
| NF-UNSW-NB15 | SAD | F1 97.2898%, FPR 5.5714% (4.9σ) | F1 97.6622 ± 0.3475%, FPR 4.7899 ± 0.7302% | +0.3724 |
| NF-UNSW-NB15-v2 | SAD | F1 99.8876%, FPR 0.2251% (5.7σ) | F1 99.8895 ± 0.0047%, FPR 0.2213 ± 0.0094% | +0.0019 |
| NF-UNSW-NB15 | LODA | F1 95.1634%, FPR 10.1649% | F1 95.2561 ± 0.3819%, FPR 9.6288 ± 1.3981% | +0.0927 |
| NF-UNSW-NB15-v2 | LODA | F1 98.7000%, FPR 2.6343% | F1 98.8903 ± 0.3091%, FPR 2.2459 ± 0.6279% | +0.1903 |

The differences are small: the published single runs are representative of
mean performance but do not capture the spread across learning orders.

## Observations

1. **SAD is very stable on UNSW v2.** The standard deviations of F1 and FPR
   are 0.0047 and 0.0094 percentage points, respectively. Across 12 seeds,
   recall stays at 100%, accuracy at 99.8894%, and FPR at 0.2213%, meeting the
   paper's targets.
2. **SAD misses the FPR target on UNSW v1.** Mean FPR is 4.7899% ± 0.7302%,
   above 3.1%. The selected threshold ranges from 4.5σ to 4.9σ and test FPR
   from 4.20% to 5.88%, so the result is sensitive to validation order.
3. **LODA meets the targets on UNSW v2 on average, with greater variability.**
   F1 is 98.8903% ± 0.3091%, FPR is 2.2459% ± 0.6279%, and recall is
   practically 100%. Eleven of the twelve seeds select q = 0.95. Seed 3 selects
   q = 0.99 and yields the best result (99.8299% F1, 0.3388% FPR).
4. **LODA still misses the targets on UNSW v1.** F1 is 95.2561% ± 0.3819%
   and FPR is 9.6288% ± 1.3981%. Seed 11 selects q = 0.95 and recall falls
   to 96.3539%, bringing mean recall down to 99.6962% ± 1.0525%. No threshold
   yields both high recall and low FPR.
5. **In some cases, learning order matters more than model choice.** On SAD
   v1, the same 4.9σ threshold produces test FPRs from 4.20% to 5.88%,
   depending on the seed. On LODA v1, test FPR ranges from 6.09% to 11.79%.
   Reporting a single run can therefore overestimate or underestimate performance.
6. **Comparison with One-Class SVM.** On v1, SAD and One-Class SVM are nearly
   tied on F1 (97.66% vs. 97.81%), but SVM has lower FPR (3.96% vs. 4.79%)
   and lower recall (99.50% vs. 100%). On v2, SAD leads SVM in mean F1
   (99.89% vs. 99.75%) and recall (100% vs. 99.52%), but SVM maintains a
   near-zero FPR (0.02% vs. 0.22%). LODA trails both models on both datasets.
7. **The standard deviation does not measure split variability.** The 12 runs
   keep the same split and change only the order within each set. To obtain
   error bars that reflect split variability, shuffle the CSV with a different
   seed for each run and repeat the experiment.
8. **The validation and test sets are balanced 50/50.** FPR and recall should
   be interpreted in that context. Precision would be lower in real, much more
   imbalanced traffic.

## Reproducibility

From the repository root:

```bash
# All 48 runs (12 seeds × SAD/LODA × UNSW v1/v2)
.venv/bin/python multiexecution_sad_loda.py
```

Available options:

| Option | Default | Description |
|---|---|---|
| `--num-executions` | `12` | Number of seeds per model and dataset |
| `--seed-start` | `0` | Starting seed; subsequent seeds are consecutive integers |
| `--models` | `SAD LODA` | Models to run |
| `--datasets` | `NF-UNSW-NB15 NF-UNSW-NB15-v2` | Datasets to run |
| `--output-dir` | `resultados` | Output directory |
| `--skip-existing` | disabled | Reuse existing per-run JSON files |

Examples:

```bash
# Run only SAD on UNSW v2 with 5 seeds
.venv/bin/python multiexecution_sad_loda.py \
  --models SAD --datasets NF-UNSW-NB15-v2 --num-executions 5

# Resume without repeating runs that have already been saved
.venv/bin/python multiexecution_sad_loda.py --skip-existing
```

Outputs:

- `resultados/multisemilla_sad_loda_unsw.json`: aggregate summary with means,
  standard deviations, timings, and per-run results.
- `resultados/multisemilla_sad_loda/raw/`: one JSON file per model, dataset,
  and seed (48 files), with validation and test metrics and timings.

The script sets the seeds explicitly and launches each run as a separate
process, so the tables can be reproduced with the same library versions.

## References

- Single-run SAD results: `resultados_sad_unsw.md`.
- Single-run LODA results on v1: `resultados_loda_unsw.md`.
- Single-run LODA results on v2: `resultados_loda_unsw_v2.md`.
- One-Class SVM pipeline results: `resultados_split_entrenamiento_validacion_test.md`.
