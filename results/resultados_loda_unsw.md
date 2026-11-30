# LODA on NF-UNSW-NB15 (direct training on benign flows)

Functional test of `river.anomaly.LODA` on NF-UNSW-NB15 (v1), training it
**directly on benign flows** and then calibrating the threshold from the
training scores. It uses the same splitting scheme as
`hyperparameter_optimization.py` but bypasses `QuantileFilter` during warm-up
to keep the detector from freezing.

## Metadata

| Field | Value |
|---|---|
| Run date | 2026-10-27 |
| Branch | `feature/more-models` |
| Commit | `7d7e8a3` + local changes (`loda_detector.py`, this document) |
| Script | `loda_detector.py` |
| Runs | 1 main configuration + 3 variantes |
| Seed | `42` (splitting and LODA) |
| Python | 3.12.3 |
| river | 0.26.1 |
| pandas | 3.1.0 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| PyYAML | 6.0.3 |

## Why LODA is trained directly

`hyperparameter_optimization.py` wraps the detector in
`anomaly.QuantileFilter(..., protect_anomaly_detector=True)` from the first
sample. The filter computes the score **before** updating the detector:

1. LODA returns its maximum score (27.63) when a value falls outside all of its
   histograms.
2. The filter's quantile jumps to that maximum score.
3. All subsequent samples are classified as anomalous.
4. With `protect_anomaly_detector=True`, the detector stops learning.

In a check using the first 2,000 benign samples, the filter let the detector
learn from only **2 samples** with `StandardScaler` (versus 1,968 with
`MaxAbsScaler`). The detector froze and flagged everything as anomalous.
The script therefore:

- trains LODA directly on the 100,000 benign flows;
- scores those same benign flows;
- uses quantiles of those scores as candidate thresholds;
- selects the threshold on the validation set and evaluates the test set once.

The detector **is not updated** during evaluation (only `score_one` is called).
This lets all thresholds be compared using the same model and prevents feedback
between thresholding and learning.

## Model

LODA (*Lightweight On-line Detector of Anomalies*) is an ensemble of
one-dimensional histograms built from sparse random projections of the
features. It estimates the density of the projected value for each projection.
The final score is the mean negative log-likelihood. Rare values have low
densities and therefore high scores.

| Parameter | Value |
|---|---|
| `n_bins` | `10` |
| `n_random_cuts` | `100` (script default) |
| `seed` | `42` |
| Features | 8 (the same as in `config.yaml` without `Label`) |
| Training | benign flows only |
| Evaluation | frozen detector; fixed threshold |

## Data and splits

Features (`FEATURES` in `config.yaml`):

```text
IPV4_SRC_ADDR, IPV4_DST_ADDR, L4_DST_PORT, L4_SRC_PORT, PROTOCOL,
IN_BYTES, OUT_BYTES, FLOW_DURATION_MILLISECONDS, Label
```

| Dataset | Total flows | Benign flows | Anomalies | Scaler | Training | Validation (benign/anomalous) | Test (benign/anomalous) |
|---|---:|---:|---:|---:|---:|---:|---:|
| NF-UNSW-NB15 | 1,623,118 | 1,550,712 | 72,406 | 1,000 | 100,000 | 36,203 / 36,203 | 36,203 / 36,203 |

Common parameters:

| Parameter | Value |
|---|---|
| `FILENAME` | `../NF-UNSW-NB15.csv` |
| `TYPE_IP` | `IPv4` |
| `SIGNIFICANT_PORT` | `False` |
| `BENIGN_FLOWS_ADDITIONAL` | `0` |
| `VALIDATION_RATIO` | `0.5` |
| `FLOWS_TRAIN_SCALER` | `1000` |
| `FLOWS_TRAIN_OML` | `100000` |
| `scaling_type` | `StandardScaler` |
| `SELECTION_METRIC` | `f1` |
| Quantile grid | `0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99` |
| Threshold | quantile `q` of the training scores |
| Updates during validation/testing | none |

## How to run

From the repository root:

```bash
# Main configuration (StandardScaler, 100 cuts)
.venv/bin/python loda_detector.py

# Documented variants
.venv/bin/python loda_detector.py --n-random-cuts 200
.venv/bin/python loda_detector.py --n-random-cuts 500
.venv/bin/python loda_detector.py --scaling-type MaxAbsScaler --n-random-cuts 200
```

Available options:

| Option | Default | Description |
|---|---|---|
| `--filename` | `../NF-UNSW-NB15.csv` | Labeled CSV to process |
| `--flows-train-oml` | `100000` | Benign training flows |
| `--scaling-type` | `StandardScaler` | `MaxAbsScaler`, `MinMaxScaler`, `Normalizer`, `RobustScaler` or `StandardScaler` |
| `--n-bins` | `10` | Maximum number of bins per histogram |
| `--n-random-cuts` | `100` | Number of random projections |
| `--q-grid` | `0.5,0.6,0.7,0.8,0.85,0.9,0.95,0.99` | Candidate quantiles |
| `--selection-metric` | `f1` | `accuracy`, `precision`, `recall`, `false_positive` or `f1` |
| `--seed` | `42` | Seed for the split and LODA |
| `--output-json` | disabled | Optional path for saving metrics as JSON |

## Results

### Main configuration: `StandardScaler`, 100 cuts

Quantile selected on the validation set: **q = 0.90** (threshold `1.077823`).

| Set | Accuracy | Recall | FPR | Precision | F1 | TP / TN / FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 95.8733% | 100.0000% | 8.2535% | 92.3758% | 96.0368% | 36,203 / 33,215 / 2,988 / 0 |
| **Test (held-out)** | **94.9175%** | **100.0000%** | **10.1649%** | **90.7730%** | **95.1634%** | 36,203 / 32,523 / 3,680 / 0 |

The five best quantiles on the validation set were:

| q | Threshold | Accuracy | Recall | FPR | Precision | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| **0.90** | **1.077823** | **95.8733%** | **100.0000%** | **8.2535%** | **92.3758%** | **96.0368%** |
| 0.85 | 0.994079 | 93.0351% | 100.0000% | 13.9298% | 87.7734% | 93.4886% |
| 0.80 | 0.957757 | 90.2619% | 100.0000% | 19.4763% | 83.6986% | 91.1260% |
| 0.70 | 0.902884 | 85.5081% | 100.0000% | 28.9838% | 77.5291% | 87.3424% |
| 0.60 | 0.833423 | 79.6909% | 100.0000% | 40.6182% | 71.1146% | 83.1192% |

Timings:

| Phase | Time |
|---|---:|
| Training (100,000 flows) | 5.99 s |
| Training scoring (100,000) | 7.08 s |
| Validation scoring (72,406) | 5.13 s |
| Threshold search (8 quantiles) | 0.03 s |
| Test scoring (72,406) | 5.10 s |
| Per-flow test cost | 0.07 ms/flow |

### Variants tested

Validation results:

| Configuration | q | Threshold | Accuracy | Recall | FPR | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard, 100 cuts | 0.90 | 1.077823 | 95.8733% | 100.0000% | 8.2535% | 92.3758% | 96.0368% |
| Standard, 200 cuts | 0.90 | 1.047319 | 95.5266% | 100.0000% | 8.9468% | 91.7879% | 95.7182% |
| Standard, 500 cuts | 0.90 | 1.132989 | 95.6150% | 100.0000% | 8.7700% | 91.9371% | 95.7992% |
| MaxAbs, 200 cuts | 0.85 | −2.375593 | 92.2189% | 94.9396% | 10.5019% | 90.0401% | 92.4250% |

Test results:

| Configuration | Accuracy | Recall | FPR | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| **Standard, 100 cuts** | **94.9175%** | **100.0000%** | **10.1649%** | **90.7730%** | **95.1634%** |
| Standard, 200 cuts | 94.4397% | 100.0000% | 11.1206% | 89.9923% | 94.7326% |
| Standard, 500 cuts | 94.4880% | 100.0000% | 11.0239% | 90.0707% | 94.7760% |
| MaxAbs, 200 cuts | 91.7479% | 95.0170% | 11.5211% | 89.1859% | 92.0091% |

Timings for the variants:

| Configuration | Training | Test scoring | Per-flow cost |
|---|---:|---:|---:|
| Standard, 100 cuts | 5.99 s | 5.10 s | 0.07 ms |
| Standard, 200 cuts | 11.80 s | 10.19 s | 0.14 ms |
| Standard, 500 cuts | 30.20 s | 26.12 s | 0.36 ms |
| MaxAbs, 200 cuts | 11.98 s | 10.24 s | 0.14 ms |

## Comparison with other models

Reference test values (the runs differ in protocol, split, and number of
repetitions):

| Model | Protocol | Accuracy | Recall | FPR | F1 |
|---|---|---:|---:|---:|---:|
| One-Class SVM | `hyperparameter_optimization.py`, mean across 12 runs | 97.7703% | 99.5007% | 3.9601% | 97.8081% |
| SAD | `sad_detector.py`, 1 run, threshold 4.9σ | 97.2143% | 100.0000% | 5.5714% | 97.2898% |
| **LODA** | `loda_detector.py`, 1 run, 100 cuts | 94.9175% | **100.0000%** | 10.1649% | 95.1634% |

The One-Class SVM values come from
`resultados_split_entrenamiento_validacion_test.md`; the SAD values come from
`resultados_sad_unsw.md`.

## Observations

1. **LODA detects every test anomaly, but with a high FPR.** `StandardScaler`
   with 100 cuts achieves 100% recall and 95.1634% F1, but the FPR of 10.1649%
   exceeds the paper's target (< 3.1%).
2. **100 cuts is the best and fastest variant on this split.** Increasing the
   count to 200 or 500 cuts does not improve test F1 (94.73% and 94.78%) and
   increases the cost severalfold. In exploratory runs using a different
   permutation of the split, 200/500 cuts gave F1 ≈ 95.6%, so the difference
   is small and depends on the training order.
3. **`StandardScaler` clearly outperforms `MaxAbsScaler`.** With MaxAbs,
   recall falls to 95.0170% and F1 to 92.0091%. It also needs a lower quantile
   (0.85) to compensate for the separation between classes.
4. **The optimal quantile is 0.90 for all three `StandardScaler`
   configurations.** Below 0.90, recall stays at 100%, but FPR rises quickly
   (13.9% at q = 0.85 and 19.5% at q = 0.80).
5. **LODA trails One-Class SVM and SAD on this dataset.** One-Class SVM
   achieves about 97.8% F1 with 4.0% FPR, and SAD about 97.3% F1 with 5.6% FPR.
   LODA matches their recall but doubles or triples the FPR.
6. **One run per configuration.** The results use a fixed split (seed 42).
   Reporting mean ± standard deviation would require runs with multiple seeds,
   as in `multiexecution.py`.
7. **The validation and test sets are balanced 50/50.** FPR and recall should
   be interpreted in that context. Precision would be lower in real, much more
   imbalanced traffic.

## Reproducibility

```bash
cd "/home/alberto/Online machine learning/codigo-paper-oml-computer-security"

# Main configuration
.venv/bin/python loda_detector.py

# Variants
.venv/bin/python loda_detector.py --n-random-cuts 200
.venv/bin/python loda_detector.py --n-random-cuts 500
.venv/bin/python loda_detector.py --scaling-type MaxAbsScaler --n-random-cuts 200
```

Virtual environment dependencies: `river`, `pandas`, `numpy`, `scikit-learn`,
`matplotlib`, and `pyyaml`. The last three are needed because `loda_detector.py`
reuses `hyperparameter_optimization.py`, which imports them at module level.

The script sets `np.random.seed(42)` before creating the splits and uses
`seed=42` for LODA, so the tables can be reproduced with the same library
versions. It does not write a metrics file by default. Use `--output-json`
to save a JSON copy.

## Other datasets

The same test on NF-UNSW-NB15-v2 is documented in `resultados_loda_unsw_v2.md`.
LODA improves substantially on v2 (test F1 98.7000%, recall 100%, FPR 2.6343%)
and meets the paper's targets, although it still trails One-Class SVM and SAD.

The test on NF-CSE-CIC-IDS2018 is documented in `resultados_loda_cic_ids2018.md`.
The result is poor: even with a randomized split, LODA reaches only about
83.94% F1 with about 30.17% FPR.

The tests on NF-ToN-IoT and NF-UQ-NIDS are documented in
`resultados_loda_ton_iot.md` and `resultados_loda_uq_nids.md`. ToN-IoT reaches
about 84.19% F1 with 37.56% FPR; UQ-NIDS reaches about 70.61% F1 with 50.19% FPR.

## Multi-seed runs on UNSW

This document reports a single run. The evaluation with 12 seeds on UNSW v1
and v2 is in `resultados_multisemilla_sad_loda_unsw.md`. Test summary
(mean ± standard deviation, n = 12):

| Dataset | Accuracy | Recall | FPR | F1 |
|---|---:|---:|---:|---:|
| NF-UNSW-NB15 | 95.0337 ± 0.4223% | 99.6962 ± 1.0525% | 9.6288 ± 1.3981% | 95.2561 ± 0.3819% |
| NF-UNSW-NB15-v2 | 98.8770 ± 0.3137% | 99.9998 ± 0.0006% | 2.2459 ± 0.6279% | 98.8903 ± 0.3091% |
