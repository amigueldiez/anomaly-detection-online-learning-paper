# Results and parameters: training, validation, and test split

Results from runs of the `hyperparameter_optimization.py` pipeline with
disjoint scaler, training, validation, and test sets.

## Metadata

| Field | Value |
|---|---|
| Run date | 2026-10-22 |
| Branch | `feature/train-validation-test-split` |
| Commit | `0b97074` (*Add paper/ directory to .gitignore*) |
| Script | `hyperparameter_optimization.py` |
| Runs | 12 per dataset (separate processes) |
| Seed | No fixed seed; each run shuffles the flow order |
| Python | 3.12.3 |
| river | 0.21.1 |
| pandas | 2.2.2 |
| scikit-learn | 1.5.0 |

## Dataset

| Dataset | Total flows | Benign flows | Anomalies |
|---|---:|---:|---:|
| NF-UNSW-NB15 | 1,623,118 | 1,550,712 | 72,406 |
| NF-UNSW-NB15-v2 | 2,390,275 | 2,295,222 | 95,053 |

## Parameters

Common parameters:

| Parameter | Value |
|---|---|
| `TYPE_IP` | `IPv4` |
| `SIGNIFICANT_PORT` | `False` |
| `BENIGN_FLOWS_ADDITIONAL` | `0` |
| `scaling_type` | `MaxAbsScaler` |
| `nu_value` (ν) | `0.05` |
| `q_value` (q) | `0.99` |
| `FLOWS_TRAIN_SCALER` | `1000` |
| `FLOWS_TRAIN_OML` | `100000` |
| `VALIDATION_RATIO` | `0.5` |
| `SELECTION_METRIC` | `f1` |
| `logs_save` | `[]` (no log files for these runs) |

Learning rate by dataset:

| Dataset | `learning_rate` |
|---|---:|
| NF-UNSW-NB15 | `0.1` |
| NF-UNSW-NB15-v2 | `0.3` |

Features used (`FEATURES`):

```text
IPV4_SRC_ADDR, IPV4_DST_ADDR, L4_DST_PORT, L4_SRC_PORT, PROTOCOL,
IN_BYTES, OUT_BYTES, FLOW_DURATION_MILLISECONDS, Label
```

Data files:

- `NF-UNSW-NB15`: `/home/alberto/Online machine learning/NF-UNSW-NB15.csv`
- `NF-UNSW-NB15-v2`: `/home/alberto/Online machine learning/NF-UNSW-NB15-v2.csv`

## Splits

The four sets are disjoint. The scaler is fitted only on the scaler set and
updated during training. The validation and test sets are only transformed.
Both are balanced 50/50 (equal numbers of benign flows and anomalies).

| Dataset | Scaler | Training | Validation (benign/anomalous) | Test (benign/anomalous) |
|---|---:|---:|---:|---:|
| NF-UNSW-NB15 | 1,000 | 100,000 | 36,203 / 36,203 | 36,203 / 36,203 |
| NF-UNSW-NB15-v2 | 1,000 | 100,000 | 47,526 / 47,526 | 47,527 / 47,527 |

## Aggregate results (mean ± standard deviation, n = 12)

### NF-UNSW-NB15

Configuration: `MaxAbsScaler`, ν = 0.05, q = 0.99, learning rate = `0.1`.

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 98.4114 ± 0.1064% | 97.7703 ± 0.1057% |
| Recall | 99.4413 ± 0.2182% | 99.5007 ± 0.2249% |
| FPR | 2.6186 ± 0.0077% | 3.9601 ± 0.0140% |
| Precision | 97.4343 ± 0.0052% | 96.1724 ± 0.0053% |
| F1 | 98.4275 ± 0.1070% | 97.8081 ± 0.1064% |

### NF-UNSW-NB15-v2

Configuration: `MaxAbsScaler`, ν = 0.05, q = 0.99, learning rate = `0.3`.

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 99.8211 ± 0.3329% | 99.7514 ± 0.4200% |
| Recall | 99.6544 ± 0.6710% | 99.5210 ± 0.8463% |
| FPR | 0.0123 ± 0.0073% | 0.0182 ± 0.0082% |
| Precision | 99.9877 ± 0.0073% | 99.9817 ± 0.0082% |
| F1 | 99.8197 ± 0.3362% | 99.7491 ± 0.4254% |

### Run times

| Dataset | Training (100,000 flows) | Test | µs/flow in testing |
|---|---:|---:|---:|
| NF-UNSW-NB15 | 1.0249 ± 0.0211 s | 0.5299 ± 0.0123 s | 7.32 |
| NF-UNSW-NB15-v2 | 1.0213 ± 0.0149 s | 0.7045 ± 0.0140 s | 7.41 |

## Per-run results (test)

### NF-UNSW-NB15

| Run | Accuracy (%) | Recall (%) | FPR (%) | Precision (%) | F1 (%) |
|---:|---:|---:|---:|---:|---:|
| 1 | 97.8980 | 99.7680 | 3.9720 | 96.1712 | 97.9366 |
| 2 | 97.8040 | 99.5774 | 3.9693 | 96.1667 | 97.8423 |
| 3 | 97.7088 | 99.3675 | 3.9499 | 96.1769 | 97.7461 |
| 4 | 97.7737 | 99.5111 | 3.9638 | 96.1693 | 97.8117 |
| 5 | 97.6148 | 99.1631 | 3.9334 | 96.1848 | 97.6512 |
| 6 | 97.7281 | 99.4089 | 3.9527 | 96.1758 | 97.7656 |
| 7 | 97.6604 | 99.2680 | 3.9472 | 96.1758 | 97.6974 |
| 8 | 97.9035 | 99.7845 | 3.9776 | 96.1666 | 97.9422 |
| 9 | 97.9684 | 99.9199 | 3.9831 | 96.1665 | 98.0073 |
| 10 | 97.7005 | 99.3564 | 3.9555 | 96.1713 | 97.7379 |
| 11 | 97.7336 | 99.4255 | 3.9582 | 96.1713 | 97.7713 |
| 12 | 97.7502 | 99.4586 | 3.9582 | 96.1725 | 97.7880 |

### NF-UNSW-NB15-v2

| Run | Accuracy (%) | Recall (%) | FPR (%) | Precision (%) | F1 (%) |
|---:|---:|---:|---:|---:|---:|
| 1 | 99.3961 | 98.8028 | 0.0105 | 99.9894 | 99.3925 |
| 2 | 99.9695 | 99.9663 | 0.0274 | 99.9726 | 99.9695 |
| 3 | 99.9821 | 99.9937 | 0.0295 | 99.9705 | 99.9821 |
| 4 | 99.7843 | 99.5834 | 0.0147 | 99.9852 | 99.7839 |
| 5 | 99.9558 | 99.9348 | 0.0231 | 99.9768 | 99.9558 |
| 6 | 99.9674 | 99.9558 | 0.0210 | 99.9790 | 99.9674 |
| 7 | 98.5955 | 97.1953 | 0.0042 | 99.9957 | 98.5756 |
| 8 | 99.4603 | 98.9290 | 0.0084 | 99.9915 | 99.4574 |
| 9 | 99.9663 | 99.9495 | 0.0168 | 99.9832 | 99.9663 |
| 10 | 99.9811 | 99.9895 | 0.0274 | 99.9727 | 99.9811 |
| 11 | 99.9884 | 100.0000 | 0.0231 | 99.9769 | 99.9884 |
| 12 | 99.9695 | 99.9516 | 0.0126 | 99.9874 | 99.9695 |

## Observations

1. **NF-UNSW-NB15: test performance is worse than validation performance.**
   Accuracy drops from 98.4114% to 97.7703%, and FPR rises from 2.6186%
   to 3.9601%. The FPR standard deviation across runs is very small
   (0.0140 percentage points), so the difference is systematic rather than
   sampling noise. Benign validation and test flows come from consecutive CSV
   blocks (approximately rows 109k–148k and 148k–186k), while anomalies are
   spread across the file, introducing drift between the two blocks.

2. **The 12 runs use the same split.** `split_flows` fixes the assignment of
   each flow to the scaler, training, validation, or test set and shuffles only
   the order within each set. The standard deviation therefore reflects the
   effect of the online learning order rather than variability of the split.
   To obtain error bars that reflect split variability, repeat the experiment
   with different randomized splits.

3. **NF-UNSW-NB15-v2 is nearly perfect on average but unstable.** In 4 of the
   12 runs, test recall drops to 97.20–99.58% (the threshold is too high and
   FPR is near zero), while it is around 99.9% in the other 8. This explains
   the recall standard deviation of 0.8463 percentage points. A frozen
   threshold or one calibrated on benign validation flows might make the
   results more stable.

4. **Implications for the abstract.** v2 meets accuracy > 98% and FPR < 3.1%,
   but mean recall is 99.5210%; only 1 of the 12 runs achieved exactly 100%.
   With the new split, v1 test accuracy is 97.7703% and FPR is 3.9601%, so
   the overall figures in the abstract need qualification.

5. **Hyperparameter selection.** Only one combination was evaluated per dataset,
   so the validation selection phase is trivial. To confirm that these remain
   the best configurations with the new split, run the full grid search.

## Reproducibility

Each run started as a new process with the corresponding `config.yaml` (one
combination per dataset):

```bash
python3 hyperparameter_optimization.py
```

The summary logs for the 12 runs used in this document are in:

- `/tmp/oml_runs/nf15/summary.log`
- `/tmp/oml_runs/nf15v2/summary.log`
