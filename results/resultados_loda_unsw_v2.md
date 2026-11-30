# LODA on NF-UNSW-NB15-v2 (direct training on benign flows)

Functional test of `river.anomaly.LODA` on NF-UNSW-NB15-v2, using the same
protocol as the NF-UNSW-NB15 v1 test (`resultados_loda_unsw.md`): direct training
on benign flows, threshold calibration using quantiles of the training scores,
and evaluation with the detector frozen.

## Metadata

| Field | Value |
|---|---|
| Run date | 2026-10-27 |
| Branch | `feature/more-models` |
| Commit | `7d7e8a3` + local changes (`loda_detector.py`, results reports) |
| Script | `loda_detector.py` |
| Runs | 1 (main configuration) |
| Seed | `42` (splitting and LODA) |
| Python | 3.12.3 |
| river | 0.26.1 |
| pandas | 3.1.0 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| PyYAML | 6.0.3 |

## Dataset and splits

| Dataset | Total flows | Benign flows | Anomalies | Scaler | Training | Validation (benign/anomalous) | Test (benign/anomalous) |
|---|---:|---:|---:|---:|---:|---:|---:|
| NF-UNSW-NB15-v2 | 2,390,275 | 2,295,222 | 95,053 | 1,000 | 100,000 | 47,526 / 47,526 | 47,527 / 47,527 |

Features (`FEATURES` in `config.yaml`):

```text
IPV4_SRC_ADDR, IPV4_DST_ADDR, L4_DST_PORT, L4_SRC_PORT, PROTOCOL,
IN_BYTES, OUT_BYTES, FLOW_DURATION_MILLISECONDS, Label
```

## Configuration

| Parameter | Value |
|---|---|
| `FILENAME` | `../NF-UNSW-NB15-v2.csv` |
| `TYPE_IP` | `IPv4` |
| `SIGNIFICANT_PORT` | `False` |
| `BENIGN_FLOWS_ADDITIONAL` | `0` |
| `VALIDATION_RATIO` | `0.5` |
| `FLOWS_TRAIN_SCALER` | `1000` |
| `FLOWS_TRAIN_OML` | `100000` |
| `scaling_type` | `StandardScaler` |
| `n_bins` | `10` |
| `n_random_cuts` | `100` |
| `seed` | `42` |
| `SELECTION_METRIC` | `f1` |
| Quantile grid | `0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99` |
| Threshold | quantile `q` of the training scores |
| Evaluation | frozen detector; test set evaluated once |

The protocol is the same as for v1: LODA is trained exclusively on the 100,000
benign flows and is not updated during validation or testing. The threshold is
selected on the validation set without using the test set.

## Results

Quantile selected on the validation set: **q = 0.95** (threshold `1.861260`).

| Set | Accuracy | Recall | FPR | Precision | F1 | TP / TN / FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 98.3904% | 100.0000% | 3.2193% | 96.8811% | 98.4159% | 47,526 / 45,996 / 1,530 / 0 |
| **Test (held-out)** | **98.6829%** | **100.0000%** | **2.6343%** | **97.4333%** | **98.7000%** | 47,527 / 46,275 / 1,252 / 0 |

The five best quantiles on the validation set were:

| q | Threshold | Accuracy | Recall | FPR | Precision | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| **0.95** | **1.861260** | **98.3904%** | **100.0000%** | **3.2193%** | **96.8811%** | **98.4159%** |
| 0.90 | 1.677644 | 96.2705% | 100.0000% | 7.4591% | 93.0587% | 96.4046% |
| 0.85 | 1.612350 | 94.0906% | 100.0000% | 11.8188% | 89.4304% | 94.4203% |
| 0.80 | 1.569013 | 92.4547% | 100.0000% | 15.0907% | 86.8880% | 92.9840% |
| 0.70 | 1.519147 | 87.4406% | 100.0000% | 25.1189% | 79.9240% | 88.8419% |

Timings:

| Phase | Time |
|---|---:|
| Training (100,000 flows) | 5.99 s |
| Training scoring (100,000) | 7.26 s |
| Validation scoring (95,052) | 6.86 s |
| Threshold search (8 quantiles) | 0.04 s |
| Test scoring (95,054) | 6.91 s |
| Per-flow test cost | 0.07 ms/flow |

## Comparison with v1 and other models

| Dataset | Model | Protocol | Accuracy | Recall | FPR | Precision | F1 |
|---|---|---|---:|---:|---:|---:|---:|
| NF-UNSW-NB15 | LODA | 100 cuts, 1 run | 94.9175% | 100.0000% | 10.1649% | 90.7730% | 95.1634% |
| **NF-UNSW-NB15-v2** | **LODA** | **100 cuts, 1 run** | **98.6829%** | **100.0000%** | **2.6343%** | **97.4333%** | **98.7000%** |
| NF-UNSW-NB15-v2 | One-Class SVM | `hyperparameter_optimization.py`, mean across 12 runs | 99.7514% | 99.5210% | 0.0182% | 99.9817% | 99.7491% |
| NF-UNSW-NB15-v2 | SAD | `sad_detector.py`, 1 run, threshold 5.7σ | 99.8874% | 100.0000% | 0.2251% | 99.7754% | 99.8876% |

The One-Class SVM values come from
`resultados_split_entrenamiento_validacion_test.md`; the SAD values come from
`resultados_sad_unsw.md`. The runs differ in protocol, split, and number of
repetitions, so the comparison is approximate.

## Observations

1. **LODA performs substantially better on v2 than on v1.** Test F1 rises from
   95.1634% to 98.7000%, FPR falls from 10.1649% to 2.6343%, and recall stays
   at 100%. The separation between benign flows and anomalies is better on v2.
2. **v2 meets the paper's targets.** The test targets are accuracy > 98%,
   FPR < 3.1%, and recall of 100%; the results are 98.6829%, 2.6343%, and
   100.0000%, respectively.
3. **The optimal quantile rises to 0.95** (from 0.90 on v1). Better class
   separation allows a higher threshold without losing recall. Lowering q to
   0.90 raises the FPR sharply to 7.46%.
4. **LODA still trails One-Class SVM and SAD on v2.** One-Class SVM achieves
   about 99.75% F1 with 0.02% FPR, and SAD about 99.89% F1 with 0.23% FPR. LODA
   meets the targets but is not the best detector tested.
5. **The cost is similar to v1:** about 6 s of training and 0.07 ms per flow
   on the test set with 100 cuts.
6. **One run.** The results are from a fixed split (seed 42); no mean ± standard
   deviation is reported.
7. **The validation and test sets are balanced 50/50.** FPR and recall should
   be interpreted in that context. Precision would be lower in real, much more
   imbalanced traffic.

## Reproducibility

```bash
cd "/home/alberto/Online machine learning/codigo-paper-oml-computer-security"
.venv/bin/python loda_detector.py --filename ../NF-UNSW-NB15-v2.csv
```

Dependencies: `river`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, and
`pyyaml`. The last three are needed because `loda_detector.py` reuses
`hyperparameter_optimization.py`, which imports them at module level.

The script sets `np.random.seed(42)` before creating the splits and uses
`seed=42` for LODA. It does not write a metrics file by default. Use
`--output-json` to save a JSON copy.

## Other datasets

- NF-UNSW-NB15 v1: `resultados_loda_unsw.md`.
- NF-CSE-CIC-IDS2018: `resultados_loda_cic_ids2018.md`. Poor result: about
  83.94% F1 and 30.17% FPR with a randomized split.
- NF-ToN-IoT: `resultados_loda_ton_iot.md`. Best result: about 84.19% F1 and
  37.56% FPR with `MaxAbsScaler`.
- NF-UQ-NIDS: `resultados_loda_uq_nids.md`. Poor result: about 70.61% F1
  and 50.19% FPR with a randomized split.

## Multi-seed runs on UNSW

This document reports a single run. The evaluation with 12 seeds on UNSW v1
and v2 is in `resultados_multisemilla_sad_loda_unsw.md`. Test summary
(mean ± standard deviation, n = 12):

| Dataset | Accuracy | Recall | FPR | F1 |
|---|---:|---:|---:|---:|
| NF-UNSW-NB15 | 95.0337 ± 0.4223% | 99.6962 ± 1.0525% | 9.6288 ± 1.3981% | 95.2561 ± 0.3819% |
| NF-UNSW-NB15-v2 | 98.8770 ± 0.3137% | 99.9998 ± 0.0006% | 2.2459 ± 0.6279% | 98.8903 ± 0.3091% |
