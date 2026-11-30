# One-Class SVM on shuffled NF-CSE-CIC-IDS2018

Test of the main pipeline (`hyperparameter_optimization.py`, using River's
One-Class SVM with `QuantileFilter`) on NF-CSE-CIC-IDS2018 v1, using the same
splitting scheme and validation selection protocol as on NF-UNSW-NB15.

The file is shuffled before splitting because CIC-IDS2018 is ordered by capture
day and attack type. The pipeline's positional split would otherwise calibrate
the threshold on a different mix of attacks than the test set contains.

## Metadata

| Field | Value |
|---|---|
| Run date | 2026-11-06 |
| Branch | `feature/more-models` |
| Commit | `474f363` |
| Script | `hyperparameter_optimization.py` |
| Runs | 1 baseline configuration + 48 grid configurations |
| Shuffle seed | `42` (`random.seed(42)` on the full CSV) |
| Internal split seed | Not fixed; `split_flows` shuffles each set with `.sample(frac=1)` |
| Python | 3.12.3 |
| river | 0.26.1 |
| pandas | 3.1.0 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| PyYAML | 6.0.3 |

## Dataset and splits

| Dataset | Total flows | Benign flows | Anomalies | Size |
|---|---:|---:|---:|---:|
| NF-CSE-CIC-IDS2018 (v1) | 8,392,399 | 7,373,196 | 1,019,203 | 592 MB |

Resulting splits:

| Set | Flows |
|---|---:|
| Scaler | 1,000 benign flows |
| Training | 100,000 benign flows |
| Validation | 509,602 benign flows + 509,602 anomalies |
| Test | 509,601 benign flows + 509,601 anomalies |

Features (`FEATURES` in `config.yaml`):

```text
IPV4_SRC_ADDR, IPV4_DST_ADDR, L4_DST_PORT, L4_SRC_PORT, PROTOCOL,
IN_BYTES, OUT_BYTES, FLOW_DURATION_MILLISECONDS, Label
```

## Why the file is shuffled

`split_flows` constructs the validation and test sets from **consecutive
blocks** of the CSV. The benign validation rows follow the training rows,
and the next block is used for testing. Anomalies are assigned in order of
appearance. This works only if consecutive blocks are interchangeable.

They are not interchangeable in CIC-IDS2018. The table shows the composition
of the original file by block (20 blocks of about 419,619 rows):

| Block | Benign | Dominant attacks |
|---|---:|---|
| 0-14 | 96-100% | almost none (Infilteration only) |
| 15 | 71.7% | SlowHTTPTest 24%, Hulk 3% |
| 16 | 46.4% | LOIC-HTTP 30%, Hulk 22% |
| 17 | 43.7% | LOIC-HTTP 56% |
| 18 | 63.6% | FTP-BruteForce 19%, GoldenEye 7% |
| 19 | 50.6% | FTP-BruteForce 26%, SSH-Bruteforce 22% |

With the positional split, the half of the anomalies assigned to validation
and the half assigned to testing come from different attack families:

| Validation (file order) | | Test (file order) | |
|---|---:|---|---:|
| DDoS LOIC-HTTP | 41.9% | FTP-BruteForce | 37.9% |
| DoS Hulk | 21.2% | DDoS LOIC-HTTP | 32.3% |
| DoS SlowHTTPTest | 20.7% | SSH-Bruteforce | 18.5% |
| Infilteration | 12.2% | DoS GoldenEye | 6.4% |
| Bot | 3.1% | DoS Slowloris | 4.5% |

The entire file is therefore shuffled with `random.seed(42)` before running
the pipeline. This makes the validation and test sets i.i.d. samples from the
same dataset, so the threshold is selected on the distribution used for evaluation.

## Configuration

Common parameters:

| Parameter | Value |
|---|---|
| `FILENAME` | `/tmp/opencode/NF-CSE-CIC-IDS2018-shuffled.csv` |
| `TYPE_IP` | `IPv4` |
| `SIGNIFICANT_PORT` | `False` |
| `BENIGN_FLOWS_ADDITIONAL` | `0` |
| `FLOWS_TRAIN_SCALER` | `1,000` |
| `FLOWS_TRAIN_OML` | `100,000` |
| `VALIDATION_RATIO` | `0.5` |
| `SELECTION_METRIC` | `f1` |
| Model | `QuantileFilter(OneClassSVM(nu, intercept_lr=InverseScaling(lr)), q)` |
| Selection | best validation F1; test set evaluated once |

### Baseline configuration (from the paper for UNSW v1)

`MaxAbsScaler`, ν = 0.05, q = 0.99, lr = 0.1.

### Hyperparameter grid

48 combinations:

| Parameter | Values |
|---|---|
| `scaling_type` | `MaxAbsScaler`, `StandardScaler` |
| `nu_value` | 0.05, 0.2, 0.5 |
| `q_value` | 0.5, 0.7, 0.9, 0.99 |
| `learning_rate` | 0.1, 0.3 |

## Results

### Baseline configuration from the paper

| Set | Accuracy | Recall | FPR | Precision | F1 | TP / TN / FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 38.4633% | 2.3036% | 25.3771% | 8.3220% | 3.6083% | 11,739 / 380,280 / 129,322 / 497,863 |
| **Test (held-out)** | **38.4085%** | **2.3903%** | **25.5733%** | **8.5479%** | **3.7359%** | 12,181 / 379,279 / 130,322 / 497,420 |

Timings: training 0.55 s; testing 5.58 s (0.0055 ms/flow).

With the hyperparameters that work on UNSW, the SVM **detects almost no
anomalies** on CIC and still flags 25% of benign flows as anomalous.

### Hyperparameter grid (validation)

Top 10 configurations by validation F1:

| Scaler | ν | q | lr | Accuracy | Recall | FPR | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| StandardScaler | 0.5 | 0.9 | 0.3 | 78.0882% | 69.7566% | 13.5802% | 83.7044% | **76.0967%** |
| StandardScaler | 0.5 | 0.9 | 0.1 | 77.9908% | 69.6218% | 13.6403% | 83.6177% | 75.9806% |
| StandardScaler | 0.5 | 0.7 | 0.3 | 73.1225% | 83.6333% | 37.3884% | 69.1060% | 75.6788% |
| StandardScaler | 0.5 | 0.7 | 0.1 | 73.0028% | 83.3525% | 37.3470% | 69.0579% | 75.5348% |
| StandardScaler | 0.2 | 0.7 | 0.3 | 71.5083% | 79.2128% | 36.1963% | 68.6365% | 73.5464% |
| StandardScaler | 0.2 | 0.7 | 0.1 | 71.4213% | 78.8900% | 36.0473% | 68.6374% | 73.4074% |
| StandardScaler | 0.05 | 0.7 | 0.3 | 70.2814% | 77.0866% | 36.5238% | 67.8517% | 72.1750% |
| StandardScaler | 0.05 | 0.7 | 0.1 | 68.0461% | 74.7101% | 38.6178% | 65.9238% | 70.0425% |
| StandardScaler | 0.2 | 0.5 | 0.1 | 55.3691% | 95.9290% | 85.1908% | 52.9644% | 68.2478% |
| StandardScaler | 0.5 | 0.5 | 0.3 | 54.4164% | 97.4586% | 88.6258% | 52.3733% | 68.1328% |

Best configuration by scaler:

| Scaler | ν | q | lr | Accuracy | Recall | FPR | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MaxAbsScaler | 0.05 | 0.5 | 0.1 | 49.6007% | 98.3526% | 99.1513% | 49.7978% | 66.1185% |
| **StandardScaler** | **0.5** | **0.9** | **0.3** | **78.0882%** | **69.7566%** | **13.5802%** | **83.7044%** | **76.0967%** |

`MaxAbsScaler` is unsuitable for CIC: its best configuration flags **99.15%**
of benign flows as anomalous (66.12% F1). The features have very different
scales, and the scaler divides each column by its absolute maximum:

| Feature | Maximum observed value |
|---|---:|
| IP (integer) | 4,294,967,295 |
| OUT_BYTES | 214,122,854 |
| IN_BYTES | 24,371,270 |
| FLOW_DURATION_MILLISECONDS | 4,294,967 |
| Ports | 65,535 |
| PROTOCOL | 58 |

After applying `MaxAbsScaler`, IP addresses span 0–1, while typical byte counts
and durations are on the order of 10⁻⁶. IP addresses dominate the SVM hyperplane,
reducing the influence of the traffic features.

### Selected configuration and held-out test results

The configuration selected by validation F1 is **`StandardScaler`, ν = 0.5,
q = 0.9, lr = 0.3**.

| Set | Accuracy | Recall | FPR | Precision | F1 | TP / TN / FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 78.0882% | 69.7566% | 13.5802% | 83.7044% | 76.0967% | 355,481 / 440,397 / 69,205 / 154,121 |
| **Test (held-out)** | **78.0588%** | **69.6272%** | **13.5096%** | **83.7502%** | **76.0385%** | 354,821 / 440,756 / 68,845 / 154,780 |

Timings: training 0.50 s; testing 4.53 s (**0.0044 ms/flow**).

Validation and test results agree (76.0967% vs. 76.0385% F1), so the result
is stable for this split.

### Best configuration with FPR ≤ 3.1%

Under the paper's FPR target (< 3.1%), the best SVM result is:

| Scaler | ν | q | lr | Accuracy | Recall | FPR | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| StandardScaler | 0.5 | 0.99 | 0.1 | 69.3486% | 41.7112% | 3.0139% | 93.2612% | 57.6419% |

Meeting the FPR target means losing more than half the recall (leaving 41.71%).
There is no operating point with both high recall and low FPR.

## Comparison with SAD, LODA, and UNSW

All CIC values use the same shuffled file (seed 42) and the same splitting scheme.

> **Note (2026-11-10).** The SAD and LODA values in this table use the previous
> protocol. The SAD results are considered invalid, and their artifacts were
> removed. LODA was reevaluated with the online protocol and `Normalizer`,
> `n_bins=5`, and `n_random_cuts=100`: F1 90.64 ± 3.24%, FPR 11.19 ± 9.54%
> (`resultados_loda_cic_ids2018.md`). Interpret the comparison with One-Class
> SVM in light of these differences.

| Dataset | Model | Accuracy | Recall | FPR | Precision | F1 |
|---|---|---:|---:|---:|---:|---:|
| NF-CSE-CIC-IDS2018 | **SAD** (MaxAbs, 100 cuts) | 91.1695% | 89.1384% | 6.7994% | 92.9127% | **90.9864%** |
| NF-CSE-CIC-IDS2018 | LODA (Standard, 100 cuts) | 81.9831% | 94.1362% | 30.1701% | 75.7292% | 83.9354% |
| NF-CSE-CIC-IDS2018 | **One-Class SVM** (Standard, ν=0.5, q=0.9, lr=0.3) | 78.0588% | 69.6272% | 13.5096% | 83.7502% | **76.0385%** |
| NF-UNSW-NB15 | One-Class SVM | 97.7703% | 99.5007% | 3.9601% | 96.1724% | 97.8081% |
| NF-UNSW-NB15-v2 | One-Class SVM | 99.7514% | 99.5210% | 0.0182% | 99.9817% | 99.7491% |

The SAD and LODA values come from `resultados_sad_cic_ids2018.md` and
`resultados_loda_cic_ids2018.md`; the UNSW values come from
`resultados_split_entrenamiento_validacion_test.md` (means across 12 runs).
The comparison is approximate: UNSW uses the pipeline's positional split,
while the CIC file is shuffled.

## Observations

1. **One-Class SVM is the worst of the three models on CIC.** The best
   configuration in the grid achieves 76.04% F1, compared with 83.94% for LODA
   and 90.99% for SAD. Its good performance on UNSW does not carry over to CIC.
2. **The paper's hyperparameters do not transfer.** The UNSW v1 baseline
   (MaxAbs, ν=0.05, q=0.99, lr=0.1) achieves 3.74% F1 on CIC. The comparison
   is misleading unless hyperparameters are retuned for each dataset.
3. **`MaxAbsScaler` is unsuitable for CIC.** Even its best configuration has a
   99.15% FPR. Because feature scales differ (IP addresses on the order of
   10⁹ versus typical byte counts on the order of 10²), dividing each column
   by its maximum leaves IP addresses dominating the hyperplane and reduces
   the influence of the traffic features. The same scaler works well on UNSW,
   so the problem is the interaction between scaling and the heterogeneity of
   benign CIC traffic.
4. **River's model is linear.** `OneClassSVM` does not use a kernel, so it can
   draw only one hyperplane. Benign CIC traffic is much more heterogeneous
   (different services, days, and captures), and one hyperplane cannot
   separate it. SAD adapts better by evaluating each feature separately.
5. **No operating point performs well on both metrics.** The configuration
   that maximizes F1 has a 13.51% FPR. Meeting the FPR target of < 3.1% means
   accepting 41.71% recall (57.64% F1).
6. **Selecting by F1 on a balanced 50/50 set favors high-FPR configurations.**
   At low q, the model flags almost everything, artificially inflating F1.
   The operating point with the FPR constraint should also be reported.
7. **One run.** No mean ± standard deviation is reported. The order within each
   set was not fixed (`.sample(frac=1)` without a seed), as in
   `resultados_split_entrenamiento_validacion_test.md`, so the values may vary
   slightly between runs.
8. **The validation and test sets are balanced 50/50.** FPR and recall should
   be interpreted in that context. Precision would be lower in real, much more
   imbalanced traffic.

## Reproducibility

Create the shuffled file:

```python
import random
from pathlib import Path

src = Path('../NF-CSE-CIC-IDS2018.csv')
dst = Path('/tmp/opencode/NF-CSE-CIC-IDS2018-shuffled.csv')

with src.open('r', newline='') as f:
    header = f.readline()
    rows = f.readlines()

random.seed(42)
random.shuffle(rows)

with dst.open('w', newline='') as f:
    f.write(header)
    f.writelines(rows)
```

Baseline configuration:

```yaml
FILENAME: '/tmp/opencode/NF-CSE-CIC-IDS2018-shuffled.csv'
scaling_type: ['MaxAbsScaler']
nu_value: [0.05]
q_value: [0.99]
learning_rate: [0.1]
FLOWS_TRAIN_SCALER: 1000
FLOWS_TRAIN_OML: 100000
VALIDATION_RATIO: 0.5
SELECTION_METRIC: 'f1'
```

Grid:

```yaml
scaling_type: ['MaxAbsScaler', 'StandardScaler']
nu_value: [0.05, 0.2, 0.5]
q_value: [0.5, 0.7, 0.9, 0.99]
learning_rate: [0.1, 0.3]
```

Run from a directory containing `config.yaml` (the module reads it from the
working directory):

```bash
cd /tmp/opencode/run_cic_ocsvm
MPLBACKEND=Agg PYTHONPATH="/home/alberto/Online machine learning/codigo-paper-oml-computer-security" \
  "/home/alberto/Online machine learning/codigo-paper-oml-computer-security/.venv/bin/python" \
  -u -c "import hyperparameter_optimization as hp; hp.main()"
```

To make the run fully deterministic, add `import numpy as np; np.random.seed(42)`
before `hp.main()`. The rest of the split is fixed by the shuffled CSV.

Run artifacts: `/tmp/opencode/run_cic_ocsvm/run.log` (baseline configuration),
`/tmp/opencode/run_cic_ocsvm/grid.log` (grid search), and plots generated in
the same directory.

## Multi-seed runs on CIC

This document reports a single run. The evaluation with 12 seeds uses the
same shuffled CSV (a fixed split with only the order within sets changing)
and the fixed configuration `StandardScaler`, ν = 0.5, q = 0.9, lr = 0.3.
It is documented in `resultados_multisemilla_cic_ids2018.md`. Test summary
(mean ± standard deviation, n = 12):

| Dataset | Accuracy | Recall | FPR | F1 |
|---|---:|---:|---:|---:|
| NF-CSE-CIC-IDS2018 | 78.0002 ± 0.0524% | 69.7872 ± 0.1731% | 13.7869 ± 0.1735% | 76.0316 ± 0.0714% |

The standard deviation is very small: the single run (76.04% F1) is
representative of the mean performance with this configuration.
