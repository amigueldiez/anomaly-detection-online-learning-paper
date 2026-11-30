# LODA on NF-UQ-NIDS (direct training on benign flows)

Test of `river.anomaly.LODA` on NF-UQ-NIDS using the usual protocol: direct
training on 100,000 benign flows, threshold calibration using quantiles of
the training scores, and evaluation with the detector frozen.

UQ-NIDS combines four datasets (CIC-IDS2018, UNSW-NB15, ToN-IoT, and BoT-IoT)
and is ordered by source dataset. For that reason, **a sequential split is
avoided**. The file is reduced to the nine columns the model uses, one row with
an invalid IP address is dropped, and the file is shuffled with
`random.seed(42)` before splitting.

This is the worst result among the datasets tested: LODA flags half the benign
flows as anomalous.

## Metadata

| Field | Value |
|---|---|
| Run date | 2026-10-28 |
| Branch | `feature/more-models` |
| Commit | `7d7e8a3` + local changes (`loda_detector.py`, results reports) |
| Script | `loda_detector.py` |
| Runs | 1 (StandardScaler, 100 cuts, randomized split) |
| Seed | `42` (shuffling, splitting, and LODA) |
| Python | 3.12.3 |
| river | 0.26.1 |
| pandas | 3.1.0 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| PyYAML | 6.0.3 |

## Dataset and composition

| Dataset | Total flows | Benign flows | Anomalies | Size |
|---|---:|---:|---:|---:|
| NF-UQ-NIDS | 11,994,892 | 9,208,047 | 2,786,845 | 1.0 GB |

Composition by `Dataset` column:

| Source dataset | Flows |
|---|---:|
| NF-CSE-CIC-IDS2018 | 8,392,400 |
| NF-UNSW-NB15 | 1,623,118 |
| NF-ToN-IoT | 1,379,274 |
| NF-BoT-IoT | 600,100 |
| **Total** | **11,994,892** |

The reduced file contains one benign row with an invalid destination IP address
(`172.31.69.25,0,188.,0,0,0,0,0,0`). Removing it leaves 11,994,891 valid flows.

Resulting splits:

| Set | Flows |
|---|---:|
| Scaler | 1,000 benign flows |
| Training | 100,000 benign flows |
| Validation | 1,393,422 benign flows + 1,393,422 anomalies |
| Test | 1,393,423 benign flows + 1,393,423 anomalies |

Features (`FEATURES` in `config.yaml`):

```text
IPV4_SRC_ADDR, IPV4_DST_ADDR, L4_DST_PORT, L4_SRC_PORT, PROTOCOL,
IN_BYTES, OUT_BYTES, FLOW_DURATION_MILLISECONDS, Label
```

## Preprocessing

To reduce memory usage, keep only the nine columns the model uses:

```bash
cut -d, -f1,2,3,4,5,7,8,12,13 "../NF-UQ-NIDS.csv" \
  > /tmp/opencode/NF-UQ-NIDS-reduced.csv
```

Next, validate the two IP address columns, discard the invalid row, and
shuffle the file:

```python
import ipaddress
import random
from pathlib import Path

src = Path('/tmp/opencode/NF-UQ-NIDS-reduced.csv')
dst = Path('/tmp/opencode/NF-UQ-NIDS-reduced-clean-shuffled.csv')

with src.open('r', newline='') as f:
    header = f.readline()
    rows = f.readlines()

valid = []
invalid = 0
for line in rows:
    fields = line.rstrip('\n').split(',')
    if len(fields) < 3:
        invalid += 1
        continue
    try:
        ipaddress.ip_address(fields[0])
        ipaddress.ip_address(fields[2])
    except ValueError:
        invalid += 1
        continue
    valid.append(line)

random.seed(42)
random.shuffle(valid)

with dst.open('w', newline='') as f:
    f.write(header)
    f.writelines(valid)

print('valid', len(valid), 'invalid', invalid)
```

Result: `valid 11994891 invalid 1`.

## Configuration

| Parameter | Value |
|---|---|
| `FILENAME` | `/tmp/opencode/NF-UQ-NIDS-reduced-clean-shuffled.csv` |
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

## Results

Quantile selected on the validation set: **q = 0.50** (threshold `1.128266`).

| Set | Accuracy | Recall | FPR | Precision | F1 | TP / TN / FP / FN |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 65.8618% | 81.9293% | 50.2057% | 62.0042% | 70.5876% | 1,141,621 / 693,845 / 699,577 / 251,801 |
| **Test (held-out)** | **65.8883%** | **81.9697%** | **50.1930%** | **62.0218%** | **70.6140%** | 1,142,184 / 694,022 / 699,401 / 251,239 |

Top 5 quantiles on the validation set:

| q | Threshold | Accuracy | Recall | FPR | Precision | F1 |
|---:|---:|---:|---:|---:|---:|---:|
| **0.50** | **1.128266** | **65.8618%** | **81.9293%** | **50.2057%** | **62.0042%** | **70.5876%** |
| 0.60 | 1.187044 | 64.2116% | 68.5370% | 40.1138% | 63.0801% | 65.6954% |
| 0.70 | 1.311899 | 48.1474% | 26.7227% | 30.4280% | 46.7583% | 34.0090% |
| 0.80 | 1.461433 | 42.6436% | 5.5162% | 20.2290% | 21.4261% | 8.7736% |
| 0.85 | 1.518534 | 44.6014% | 4.2310% | 15.0282% | 21.9688% | 7.0955% |

Timings: training 6.17 s; validation scoring 212.41 s; threshold search 1.07 s;
test scoring 211.73 s; **0.08 ms/flow**.

Validation and test results agree (70.59% vs. 70.61% F1), so the result is
stable for this split. The issue is the model's ability to separate the classes
in UQ-NIDS.

## Comparison with other datasets

| Dataset | Split | Accuracy | Recall | FPR | Precision | F1 |
|---|---|---:|---:|---:|---:|---:|
| NF-UQ-NIDS | Randomized | 65.8883% | 81.9697% | 50.1930% | 62.0218% | 70.6140% |
| NF-ToN-IoT | Randomized (subset) | 81.2191% | 99.9988% | 37.5607% | 72.6949% | 84.1884% |
| NF-CSE-CIC-IDS2018 | Randomized | 81.9831% | 94.1362% | 30.1701% | 75.7292% | 83.9354% |
| NF-UNSW-NB15 | Sequential | 94.9175% | 100.0000% | 10.1649% | 90.7730% | 95.1634% |
| NF-UNSW-NB15-v2 | Sequential | 98.6829% | 100.0000% | 2.6343% | 97.4333% | 98.7000% |

The ToN, CIC, and UNSW values come from `resultados_loda_ton_iot.md`,
`resultados_loda_cic_ids2018.md`, `resultados_loda_unsw.md`, and
`resultados_loda_unsw_v2.md`. These runs differ in dataset, split, and number
of repetitions.

## Observations

1. **UQ-NIDS is the worst dataset for LODA.** The randomized split yields
   about 65.89% accuracy, 70.61% F1, 50.19% FPR, and 81.97% recall. The model
   flags half the benign flows as anomalous and misses about 18% of anomalies.
2. **The split is not the issue.** The file was shuffled before splitting, and
   validation and test results agree. The model performs poorly on this mixture
   of distributions.
3. **UQ-NIDS combines different distributions.** 70% of the flows come from
   CIC-IDS2018, which was already difficult for LODA (about 83.94% F1 with a
   randomized split). Adding UNSW, ToN-IoT, and BoT-IoT does not improve separation.
4. **The selected threshold is the lowest in the grid (q = 0.50).** Lowering
   the threshold further would recover more anomalies, but FPR is already
   at 50%. No operating point offers both high recall and low FPR.
5. **Cost limited UQ-NIDS to one configuration.** Scoring alone takes about
   seven minutes per run. Neither 200 cuts nor `MaxAbsScaler` resolved the
   issue on CIC or ToN, so they are unlikely to change the conclusion here.
6. **One run.** The results are from a fixed split (seed 42); no mean ± standard
   deviation is reported.
7. **The validation and test sets are balanced 50/50.** FPR and recall should
   be interpreted in that context. Precision would be lower in real, much more
   imbalanced traffic.

## Reproducibility

```bash
cd "/home/alberto/Online machine learning/codigo-paper-oml-computer-security"

# 1. Reduce the number of columns
cut -d, -f1,2,3,4,5,7,8,12,13 "../NF-UQ-NIDS.csv" \
  > /tmp/opencode/NF-UQ-NIDS-reduced.csv

# 2. Remove invalid IP addresses and shuffle (see the Python script above)

# 3. Run LODA
.venv/bin/python loda_detector.py \
  --filename /tmp/opencode/NF-UQ-NIDS-reduced-clean-shuffled.csv
```

Dependencies: `river`, `pandas`, `numpy`, `scikit-learn`, `matplotlib`, and
`pyyaml`. The last three are needed because `loda_detector.py` reuses
`hyperparameter_optimization.py`, which imports them at module level.

The script sets `np.random.seed(42)` before creating the splits and uses
`seed=42` for LODA. It does not write a metrics file by default. Use
`--output-json` to save a JSON copy.
