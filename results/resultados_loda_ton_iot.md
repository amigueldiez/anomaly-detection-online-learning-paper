# LODA on NF-ToN-IoT (direct training on benign flows)

Test of `river.anomaly.LODA` on NF-ToN-IoT using the same protocol as
NF-UNSW-NB15: direct training on 100,000 benign flows, threshold calibration
using quantiles of the training scores, and evaluation with the detector frozen.

ToN-IoT is highly imbalanced (270,279 benign flows versus 1,108,995 anomalies),
so the pipeline cannot use all the anomalies when constructing balanced sets.
The **balanced subset** uses all benign flows and the 169,279 anomalies needed
for balanced validation and test sets after reserving 1,000 benign flows for the
scaler and 100,000 for training.

## Metadata

| Field | Value |
|---|---|
| Run date | 2026-10-28 |
| Branch | `feature/more-models` |
| Commit | `7d7e8a3` + local changes (`loda_detector.py`, results reports) |
| Script | `loda_detector.py` |
| Runs | 3: Standard 100 cuts, Standard 200 cuts and MaxAbs 100 cuts |
| Seed | `42` (subset, splitting, and LODA) |
| Python | 3.12.3 |
| river | 0.26.1 |
| pandas | 3.1.0 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| PyYAML | 6.0.3 |

## Dataset and subset

| Dataset | Total flows | Benign flows | Anomalies | Size |
|---|---:|---:|---:|---:|
| NF-ToN-IoT | 1,379,274 | 270,279 | 1,108,995 | 94 MB |

Attack distribution in the original file:

| Attack | Flows |
|---|---:|
| injection | 468,539 |
| ddos | 326,345 |
| password | 156,299 |
| xss | 99,944 |
| scanning | 21,467 |
| dos | 17,717 |
| backdoor | 17,247 |
| mitm | 1,295 |
| ransomware | 142 |
| **Benign** | **270,279** |

Subset used:

| Set | Flows |
|---|---:|
| Benign flows | 270,279 (all) |
| Anomalies | 169,279 (random sample, `random_state=42`) |
| **Total** | **439,558** |

Resulting splits:

| Set | Flows |
|---|---:|
| Scaler | 1,000 benign flows |
| Training | 100,000 benign flows |
| Validation | 84,640 benign flows + 84,640 anomalies |
| Test | 84,639 benign flows + 84,639 anomalies |

Features (`FEATURES` in `config.yaml`):

```text
IPV4_SRC_ADDR, IPV4_DST_ADDR, L4_DST_PORT, L4_SRC_PORT, PROTOCOL,
IN_BYTES, OUT_BYTES, FLOW_DURATION_MILLISECONDS, Label
```

## Configuration

| Parameter | Value |
|---|---|
| `FILENAME` | `/tmp/opencode/NF-ToN-IoT-balanced-shuffled.csv` |
| `TYPE_IP` | `IPv4` |
| `SIGNIFICANT_PORT` | `False` |
| `BENIGN_FLOWS_ADDITIONAL` | `0` |
| `VALIDATION_RATIO` | `0.5` |
| `FLOWS_TRAIN_SCALER` | `1000` |
| `FLOWS_TRAIN_OML` | `100000` |
| `scaling_type` | `StandardScaler` (and `MaxAbsScaler` in one variant) |
| `n_bins` | `10` |
| `n_random_cuts` | `100` (and `200` in one variant) |
| `seed` | `42` |
| `SELECTION_METRIC` | `f1` |
| Quantile grid | `0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99` |
| Threshold | quantile `q` of the training scores |
| Evaluation | frozen detector; test set evaluated once |

## Results

### StandardScaler, 100 cuts

Quantile selected on the validation set: **q = 0.60** (threshold `1.225915`).

| Set | Accuracy | Recall | FPR | Precision | F1 | TP / TN / FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 79.1753% | 100.0000% | 41.6493% | 70.5969% | 82.7646% | 84,640 / 49,388 / 35,252 / 0 |
| **Test (held-out)** | **79.3015%** | **99.9988%** | **41.3958%** | **70.7232%** | **82.8509%** | 84,638 / 49,602 / 35,037 / 1 |

Top 5 quantiles on the validation set:

| q | Threshold | Accuracy | Recall | FPR | Precision | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| **0.60** | **1.225915** | **79.1753%** | **100.0000%** | **41.6493%** | **70.5969%** | **82.7646%** |
| 0.50 | 1.109117 | 74.8068% | 100.0000% | 50.3863% | 66.4954% | 79.8766% |
| 0.70 | 1.471662 | 69.9604% | 70.6486% | 30.7278% | 69.6894% | 70.1657% |
| 0.95 | 1.924041 | 51.7539% | 8.6685% | 5.1607% | 62.6826% | 15.2307% |
| 0.80 | 1.656044 | 45.0337% | 9.8169% | 19.7495% | 33.2028% | 15.1534% |

Timings: training 6.04 s; validation scoring 12.31 s; threshold search 0.07 s;
test scoring 12.23 s; **0.07 ms/flow**.

### Variants

| Configuration | q | Threshold | Accuracy | Recall | FPR | Precision | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard, 100 cuts | 0.60 | 1.225915 | 79.3015% | 99.9988% | 41.3958% | 70.7232% | 82.8509% |
| Standard, 200 cuts | 0.60 | 1.285045 | 79.0776% | 99.9988% | 41.8436% | 70.4999% | 82.6975% |
| **MaxAbs, 100 cuts** | **0.60** | **−1.236051** | **81.2191%** | **99.9988%** | **37.5607%** | **72.6949%** | **84.1884%** |

`MaxAbsScaler` is the best configuration on ToN-IoT: it improves F1 by about
1.34 percentage points and reduces FPR by about 3.84 points compared with
`StandardScaler`. The FPR remains very high.

Timings for the variants:

| Configuration | Training | Test scoring | Per-flow cost |
|---|---:|---:|---:|
| Standard, 100 cuts | 6.04 s | 12.23 s | 0.07 ms |
| Standard, 200 cuts | 12.00 s | 23.68 s | 0.14 ms |
| MaxAbs, 100 cuts | 6.10 s | 11.99 s | 0.07 ms |

## Comparison with other datasets

| Dataset | Model / split | Accuracy | Recall | FPR | Precision | F1 |
|---|---|---:|---:|---:|---:|---:|
| NF-ToN-IoT | LODA, MaxAbs, 100 cuts | 81.2191% | 99.9988% | 37.5607% | 72.6949% | 84.1884% |
| NF-CSE-CIC-IDS2018 | LODA, randomized split | 81.9831% | 94.1362% | 30.1701% | 75.7292% | 83.9354% |
| NF-UQ-NIDS | LODA, randomized split | 65.8883% | 81.9697% | 50.1930% | 62.0218% | 70.6140% |
| NF-UNSW-NB15 | LODA, 100 cuts | 94.9175% | 100.0000% | 10.1649% | 90.7730% | 95.1634% |
| NF-UNSW-NB15-v2 | LODA, 100 cuts | 98.6829% | 100.0000% | 2.6343% | 97.4333% | 98.7000% |

The CIC, UQ, and UNSW values come from `resultados_loda_cic_ids2018.md`,
`resultados_loda_uq_nids.md`, `resultados_loda_unsw.md`, and
`resultados_loda_unsw_v2.md`. These runs differ in dataset, split, and number
of repetitions.

## Observations

1. **ToN-IoT is also difficult for LODA.** The best result is about 81.22%
   accuracy, 84.19% F1, and 37.56% FPR, with recall near 100%. This falls short
   of the paper's targets (accuracy > 98%, FPR < 3.1%, recall 100%).
2. **The class imbalance makes the subset necessary.** With 270,279 benign
   flows, it is impossible to construct balanced validation and test sets using
   all 1,108,995 anomalies. The evaluation uses all benign flows and 169,279
   anomalies. Its 50/50 balance does not reflect the actual ToN-IoT prevalence
   (about 80% anomalies).
3. **MaxAbsScaler helps on ToN-IoT.** Unlike on UNSW v1 and CIC,
   `MaxAbsScaler` outperforms `StandardScaler` here (84.19% vs. 82.85% F1),
   although FPR remains around 37.6%.
4. **The optimal quantile is 0.60 for every variant.** At q = 0.50, recall
   stays at 100% but FPR rises to about 45.6% with MaxAbs. At q = 0.70, recall
   falls to about 57.9% with MaxAbs. No threshold achieves high recall and low FPR.
5. **More cuts do not help.** Increasing the number of cuts from 100 to 200
   slightly reduces F1 (82.85% → 82.70%) and doubles the cost.
6. **One run per configuration.** The results are from a fixed subset (seed 42);
   no mean ± standard deviation is reported.
7. **Precision and FPR depend on the 50/50 balance.** Precision would be lower
   in real traffic with fewer anomalies.

## Reproducibility

Create the balanced, shuffled subset:

```python
import pandas as pd

df = pd.read_csv('../NF-ToN-IoT.csv')
benign = df[df['Label'] == 0]
anomalous = df[df['Label'] == 1]

# 1,000 benign flows for the scaler + 100,000 for training.
n_anomalies = len(benign) - 1_000 - 100_000  # 169.279
subset = pd.concat([
    benign,
    anomalous.sample(n=n_anomalies, random_state=42),
])
subset = subset.sample(frac=1, random_state=42)
subset.to_csv('/tmp/opencode/NF-ToN-IoT-balanced-shuffled.csv', index=False)
```

Run:

```bash
cd "/home/alberto/Online machine learning/codigo-paper-oml-computer-security"
.venv/bin/python loda_detector.py \
  --filename /tmp/opencode/NF-ToN-IoT-balanced-shuffled.csv

.venv/bin/python loda_detector.py \
  --filename /tmp/opencode/NF-ToN-IoT-balanced-shuffled.csv \
  --n-random-cuts 200

.venv/bin/python loda_detector.py \
  --filename /tmp/opencode/NF-ToN-IoT-balanced-shuffled.csv \
  --scaling-type MaxAbsScaler
```

Dependencies: `river`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, and
`pyyaml`. The last three are needed because `loda_detector.py` reuses
`hyperparameter_optimization.py`, which imports them at module level.

The script sets `np.random.seed(42)` before creating the splits and uses
`seed=42` for LODA. It does not write a metrics file by default. Use
`--output-json` to save a JSON copy.
