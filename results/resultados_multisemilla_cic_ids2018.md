# Repeated runs of SAD, LODA, and One-Class SVM on NF-CSE-CIC-IDS2018 with multiple seeds

> **Notice (2026-11-10).** This document describes the previous protocol.
> The **SAD** results are considered invalid, and their artifacts were removed.
> The **LODA** results have been superseded by the online protocol with
> `Normalizer`, `n_bins=5`, and `n_random_cuts=100`; see
> `resultados/resultados_loda_cic_ids2018.md`. The **One-Class SVM** results
> still stand.

Evaluation of `river.anomaly.StandardAbsoluteDeviation` (SAD),
`river.anomaly.LODA`, and the One-Class SVM pipeline from
`hyperparameter_optimization.py`, with **12 runs per model** on
NF-CSE-CIC-IDS2018 v1.

The CSV was shuffled once with `random.seed(42)`, so each flow stays in its
assigned scaler, training, validation, or test set. Each seed changes only the
order within those sets and, for LODA, the model's random projections. The
standard deviation therefore measures sensitivity to the online learning order,
**not** variability of the split. Measuring split variability would require
shuffling the CSV with a different seed for each run.

## Metadata

| Field | Value |
|---|---|
| Run date | 2026-11-06 |
| Branch | `feature/more-models` |
| Commit | `b4dc5ec` + local changes (`multiexecution_cic.py`, `ocsvm_cic.py`, `merge_cic_summaries.py` and this document) |
| Scripts | `multiexecution_cic.py`, `ocsvm_cic.py`, `merge_cic_summaries.py` |
| Runs | 36 (12 seeds × 3 models) |
| Seeds | `0`–`11` |
| Total duration | 2,532.5 s (42 min 12 s); SAD 2,466.7 s, LODA 2,532.5 s, OCSVM 737.1 s |
| Python | 3.12.3 |
| river | 0.26.1 |
| pandas | 3.1.0 |
| numpy | 2.5.4 |
| scikit-learn | 1.9.1 |
| matplotlib | 3.11.2 |
| PyYAML | 6.0.3 |

## Protocol

Each run is a separate process that calls the model script with `--seed <s>`
and `--output-json`. The protocol is the same as in the single-run tests:

- **SAD**: one detector per feature, `max` aggregation, and `MaxAbsScaler`.
  The threshold is selected on the validation set from a grid of `0.0–10.0σ`
  in steps of `0.5` (24 candidates). The model is reevaluated online, and the
  test set is evaluated once.
- **LODA**: direct training on the 100,000 benign flows, with
  `StandardScaler`, `n_bins=10`, and `n_random_cuts=100`. The threshold is
  selected as a quantile of the training scores from the grid
  `0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99`. The detector is frozen during
  validation and testing.
- **One-Class SVM**: `StandardScaler`, ν = 0.5, q = 0.9, learning rate = 0.3
  (the best of the 48 configurations in `resultados_ocsvm_cic_ids2018.md`),
  with `QuantileFilter`. Training is online, and the model is updated during
  evaluation, as in the main pipeline.

Common parameters:

| Parameter | Value |
|---|---|
| `FILENAME` | `/tmp/opencode/NF-CSE-CIC-IDS2018-shuffled.csv` |
| CSV shuffling | `random.seed(42)` |
| `FLOWS_TRAIN_SCALER` | 1,000 |
| `FLOWS_TRAIN_OML` | 100,000 |
| `VALIDATION_RATIO` | 0.5 |
| `SELECTION_METRIC` | `f1` |

Splits (identical to the single-run tests):

| Dataset | Total flows | Benign flows | Anomalies | Scaler | Training | Validation (benign/anomalous) | Test (benign/anomalous) |
|---|---:|---:|---:|---:|---:|---:|---:|
| NF-CSE-CIC-IDS2018 (v1) | 8,392,399 | 7,373,196 | 1,019,203 | 1,000 | 100,000 | 509,602 / 509,602 | 509,601 / 509,601 |

> **What the standard deviation measures.** The split is fixed across seeds:
> each flow stays in the same set. The standard deviation measures the effect
> of the online learning order and, for LODA, the random projections. It does
> not provide error bars for the split.

## Aggregate results (mean ± standard deviation, n = 12)

### SAD

| Parameter | Set | Accuracy | Recall | FPR | Precision | F1 |
|---|---|---:|---:|---:|---:|---:|
| threshold 3.0000σ ± 0.0000σ | Validation | 91.1127 ± 0.0181% | 89.0684 ± 0.0545% | 6.8431 ± 0.0335% | 92.8652 ± 0.0294% | 90.9272 ± 0.0211% |
| | **Test** | **91.1956 ± 0.0258%** | **89.1866 ± 0.0470%** | **6.7954 ± 0.0427%** | **92.9201 ± 0.0403%** | **91.0151 ± 0.0269%** |

### LODA

| Parameter | Set | Accuracy | Recall | FPR | Precision | F1 |
|---|---|---:|---:|---:|---:|---:|
| q 0.8500 ± 0.0953 | Validation | 88.3107 ± 4.4301% | 91.4095 ± 2.1267% | 14.7881 ± 9.6279% | 86.7253 ± 7.2021% | 88.8173 ± 3.6515% |
| | **Test** | **88.2820 ± 4.4433%** | **91.3883 ± 2.1025%** | **14.8243 ± 9.6527%** | **86.6958 ± 7.2180%** | **88.7913 ± 3.6597%** |

### One-Class SVM

| Parameter | Set | Accuracy | Recall | FPR | Precision | F1 |
|---|---|---:|---:|---:|---:|---:|
| q 0.9000 ± 0.0000 (fixed) | Validation | 78.0974 ± 0.0591% | 69.5716 ± 0.2390% | 13.3767 ± 0.1984% | 83.8741 ± 0.1621% | 76.0558 ± 0.0989% |
| | **Test** | **78.0002 ± 0.0524%** | **69.7872 ± 0.1731%** | **13.7869 ± 0.1735%** | **83.5038 ± 0.1468%** | **76.0316 ± 0.0714%** |

## Per-run results (test)

### SAD — NF-CSE-CIC-IDS2018

| Seed | Threshold | Validation F1 | Validation FPR | Test accuracy | Test recall | Test FPR | Test precision | Test F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.0σ | 90.9069% | 6.8037% | 91.2154% | 89.1806% | 6.7498% | 92.9639% | 91.0329% |
| 1 | 3.0σ | 90.9548% | 6.8944% | 91.1893% | 89.1753% | 6.7967% | 92.9180% | 91.0082% |
| 2 | 3.0σ | 90.9282% | 6.7981% | 91.1432% | 89.1421% | 6.8558% | 92.8584% | 90.9623% |
| 3 | 3.0σ | 90.9589% | 6.8736% | 91.1784% | 89.2047% | 6.8479% | 92.8707% | 91.0008% |
| 4 | 3.0σ | 90.9007% | 6.8661% | 91.1574% | 89.1262% | 6.8114% | 92.9002% | 90.9741% |
| 5 | 3.0σ | 90.9254% | 6.8238% | 91.1846% | 89.1419% | 6.7727% | 92.9388% | 91.0007% |
| 6 | 3.0σ | 90.9319% | 6.8593% | 91.2192% | 89.2112% | 6.7727% | 92.9439% | 91.0393% |
| 7 | 3.0σ | 90.9014% | 6.8357% | 91.2176% | 89.1492% | 6.7139% | 92.9964% | 91.0321% |
| 8 | 3.0σ | 90.9479% | 6.8126% | 91.1954% | 89.1529% | 6.7622% | 92.9499% | 91.0118% |
| 9 | 3.0σ | 90.9148% | 6.8063% | 91.2132% | 89.2404% | 6.8140% | 92.9061% | 91.0364% |
| 10 | 3.0σ | 90.9468% | 6.8754% | 91.2206% | 89.2485% | 6.8073% | 92.9132% | 91.0440% |
| 11 | 3.0σ | 90.9085% | 6.8681% | 91.2127% | 89.2663% | 6.8408% | 92.8821% | 91.0383% |

### LODA — NF-CSE-CIC-IDS2018

| Seed | q | Validation F1 | Validation FPR | Test accuracy | Test recall | Test FPR | Test precision | Test F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.95 | 93.6626% | 4.8975% | 93.7345% | 92.3548% | 4.8858% | 94.9756% | 93.6469% |
| 1 | 0.85 | 87.0822% | 14.9470% | 86.8589% | 88.6554% | 14.9376% | 85.5805% | 87.0908% |
| 2 | 0.90 | 88.9698% | 10.5174% | 89.0204% | 88.5638% | 10.5229% | 89.3801% | 88.9701% |
| 3 | 0.95 | 91.5429% | 4.8958% | 91.8207% | 88.5558% | 4.9144% | 94.7422% | 91.5446% |
| 4 | 0.70 | 83.3763% | 30.0362% | 81.3952% | 92.9333% | 30.1430% | 75.5087% | 83.3197% |
| 5 | 0.90 | 92.5192% | 7.3740% | 92.5245% | 92.3990% | 7.3499% | 92.6316% | 92.5151% |
| 6 | 0.70 | 83.7858% | 29.7199% | 81.8350% | 93.4710% | 29.8010% | 75.8250% | 83.7284% |
| 7 | 0.90 | 91.4717% | 9.6516% | 91.3486% | 92.3846% | 9.6874% | 90.5093% | 91.4373% |
| 8 | 0.70 | 83.8035% | 30.0856% | 81.8292% | 93.7816% | 30.1232% | 75.6884% | 83.7692% |
| 9 | 0.90 | 91.0637% | 10.6263% | 90.8914% | 92.4372% | 10.6544% | 89.6651% | 91.0301% |
| 10 | 0.90 | 91.0639% | 10.6626% | 90.8357% | 92.4702% | 10.7988% | 89.5430% | 90.9831% |
| 11 | 0.85 | 87.4659% | 14.0437% | 87.2897% | 88.6527% | 14.0734% | 86.3001% | 87.4606% |

### One-Class SVM — NF-CSE-CIC-IDS2018

| Seed | q | Validation F1 | Validation FPR | Test accuracy | Test recall | Test FPR | Test precision | Test F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.90 | 76.1653% | 13.6430% | 78.0650% | 70.0140% | 13.8840% | 83.4513% | 76.1444% |
| 1 | 0.90 | 76.0376% | 13.4715% | 77.9832% | 69.6843% | 13.7180% | 83.5520% | 75.9907% |
| 2 | 0.90 | 76.0855% | 13.4719% | 78.0242% | 69.9920% | 13.9437% | 83.3877% | 76.1049% |
| 3 | 0.90 | 76.0465% | 13.2523% | 78.0088% | 69.6500% | 13.6324% | 83.6311% | 76.0029% |
| 4 | 0.90 | 76.1737% | 13.3655% | 77.9665% | 69.7620% | 13.8291% | 83.4563% | 75.9972% |
| 5 | 0.90 | 75.8912% | 13.2303% | 77.9590% | 69.5379% | 13.6199% | 83.6217% | 75.9323% |
| 6 | 0.90 | 76.0325% | 13.5068% | 77.9921% | 69.9067% | 13.9225% | 83.3919% | 76.0561% |
| 7 | 0.90 | 76.0430% | 13.0315% | 78.0814% | 69.8568% | 13.6940% | 83.6099% | 76.1171% |
| 8 | 0.90 | 76.1036% | 13.6428% | 77.9948% | 70.0368% | 14.0471% | 83.2940% | 76.0922% |
| 9 | 0.90 | 75.9216% | 13.0806% | 78.0624% | 69.6133% | 13.4884% | 83.7688% | 76.0378% |
| 10 | 0.90 | 76.2085% | 13.4829% | 77.8972% | 69.7864% | 13.9919% | 83.2989% | 75.9463% |
| 11 | 0.90 | 75.9609% | 13.3414% | 77.9673% | 69.6068% | 13.6723% | 83.5826% | 75.9572% |

## Timings (mean ± standard deviation, n = 12)

### SAD

| Phase | Time |
|---|---:|
| Threshold search (24 candidates) | 149.7410 ± 4.0684 s |
| Final training (100,000 flows) | 0.1961 ± 0.0030 s |
| Test evaluation | 5.5309 ± 0.3748 s |
| Per-flow test cost | 0.0054 ± 0.0004 ms |
| Full run | 205.56 ± 4.75 s |

### LODA

| Phase | Time |
|---|---:|
| Training (100,000 flows) | 6.1062 ± 0.0766 s |
| Training scoring | 7.2321 ± 0.1089 s |
| Validation scoring | 73.1631 ± 1.0776 s |
| Threshold selection (8 quantiles) | 0.3672 ± 0.0079 s |
| Test scoring | 73.1895 ± 1.8231 s |
| Per-flow test cost | 0.0718 ± 0.0018 ms |
| Full run | 211.04 ± 2.40 s |

### One-Class SVM

| Phase | Time |
|---|---:|
| Training (100,000 flows) | 0.5337 ± 0.0086 s |
| Validation evaluation | 4.7882 ± 0.0558 s |
| Test evaluation | 4.8836 ± 0.0535 s |
| Per-flow test cost | 0.0048 ± 0.0001 ms |
| Full run | 61.42 ± 0.58 s |

## Comparison with the previous single runs

| Model | Single run | Multi-seed mean (n = 12) | F1 difference |
|---|---|---|---:|
| SAD | F1 90.9864%, FPR 6.7994% (threshold 3.0σ) | F1 91.0151 ± 0.0269%, FPR 6.7954 ± 0.0427% | +0.0287 |
| LODA | F1 83.9354%, FPR 30.1701% (q = 0.85) | F1 88.7913 ± 3.6597%, FPR 14.8243 ± 9.6527% | +4.8559 |
| One-Class SVM | F1 76.0385%, FPR 13.5096% (Standard, ν=0.5, q=0.9, lr=0.3) | F1 76.0316 ± 0.0714%, FPR 13.7869 ± 0.1735% | −0.0069 |

SAD and One-Class SVM are reproducible: each single-run result lies within
the spread of the 12 repeated runs. For LODA, the published single-run result
(83.94% F1) is at the lower end of the observed range (83.32%–93.65% F1)
and underestimated the mean performance of this protocol.

## Comparison with UNSW

| Dataset | Model | Accuracy | Recall | FPR | F1 |
|---|---|---:|---:|---:|---:|
| NF-UNSW-NB15 | SAD | 97.6051 ± 0.3651% | 100.0000% | 4.7899 ± 0.7302% | 97.6622 ± 0.3475% |
| NF-UNSW-NB15 | LODA | 95.0337 ± 0.4223% | 99.6962 ± 1.0525% | 9.6288 ± 1.3981% | 95.2561 ± 0.3819% |
| NF-UNSW-NB15 | One-Class SVM | 97.7703 ± 0.1057% | 99.5007 ± 0.2249% | 3.9601 ± 0.0140% | 97.8081 ± 0.1064% |
| NF-UNSW-NB15-v2 | SAD | 99.8894 ± 0.0047% | 100.0000% | 0.2213 ± 0.0094% | 99.8895 ± 0.0047% |
| NF-UNSW-NB15-v2 | LODA | 98.8770 ± 0.3137% | 99.9998 ± 0.0006% | 2.2459 ± 0.6279% | 98.8903 ± 0.3091% |
| NF-UNSW-NB15-v2 | One-Class SVM | 99.7514 ± 0.4200% | 99.5210 ± 0.8463% | 0.0182 ± 0.0082% | 99.7491 ± 0.4254% |
| **NF-CSE-CIC-IDS2018** | **SAD** | **91.1956 ± 0.0258%** | **89.1866 ± 0.0470%** | **6.7954 ± 0.0427%** | **91.0151 ± 0.0269%** |
| NF-CSE-CIC-IDS2018 | LODA | 88.2820 ± 4.4433% | 91.3883 ± 2.1025% | 14.8243 ± 9.6527% | 88.7913 ± 3.6597% |
| NF-CSE-CIC-IDS2018 | One-Class SVM | 78.0002 ± 0.0524% | 69.7872 ± 0.1731% | 13.7869 ± 0.1735% | 76.0316 ± 0.0714% |

The UNSW values come from `resultados_multisemilla_sad_loda_unsw.md` and
`resultados_split_entrenamiento_validacion_test.md`.

## Observations

1. **SAD is the best and most stable model on CIC.** F1 is 91.0151% ± 0.0269%,
   FPR is 6.7954% ± 0.0427%, and recall is 89.1866% ± 0.0470%. All 12 runs
   select a threshold of 3.0σ. SAD comes closest to the paper's targets
   (accuracy > 98%, FPR < 3.1%, recall 100%) but does not meet them.

2. **LODA varies widely on CIC.** F1 is 88.7913% ± 3.6597%, FPR is
   14.8243% ± 9.6527%, and q is 0.8500 ± 0.0953. F1 ranges from 83.32% to
   93.65% and FPR from 4.89% to 30.14%. The main cause is quantile selection:
   depending on the order within the validation set, the best q ranges from
   0.70 to 0.95, dramatically shifting the operating point.

3. **The single LODA run underestimated performance.** The published result
   (83.94% F1, 30.17% FPR) used q = 0.85 with one particular ordering. Across
   12 seeds, mean F1 rises to 88.79% and mean FPR falls to 14.82%, with a wide
   spread. A single run is not representative of LODA on CIC.

4. **One-Class SVM is the worst model on CIC.** F1 is 76.0316% ± 0.0714% and
   recall is 69.7872% ± 0.1731%. It is very stable but misses about 30% of
   anomalies and flags 13.79% of benign flows. The paper's UNSW hyperparameters
   do not transfer to CIC.

5. **No model meets the paper's targets on CIC.** The best F1 is 91.02% (SAD),
   far from the required accuracy > 98% and FPR < 3.1%.

6. **Learning order matters much more for LODA than for SAD or SVM.** The
   standard deviation of F1 is 0.0269 percentage points for SAD and 0.0714 for
   SVM, compared with 3.6597 for LODA. This reinforces the need to report mean ±
   standard deviation for CIC rather than relying on a single run.

7. **The standard deviation does not measure split variability.** The 12 runs
   keep the same split (CSV shuffled with seed 42) and change only the order
   within each set. Since CIC is highly sensitive to the split, this is the
   experiment's main limitation. To obtain error bars that reflect split
   variability, shuffle the CSV with a different seed for each run and repeat
   all 36 runs.

8. **Validation and test results agree.** Validation and test metrics are
   nearly identical for SAD and SVM, confirming that the randomized split is
   stable. LODA's means also agree, but the spread is wide in both sets.

9. **The validation and test sets are balanced 50/50.** FPR and recall should
   be interpreted in that context. Precision would be lower in real, much more
   imbalanced traffic.

## Reproducibility

Create the shuffled CSV (if it does not exist):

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

Run each model with all 12 seeds (the models can be run in parallel):

```bash
cd "/home/alberto/Online machine learning/codigo-paper-oml-computer-security"

.venv/bin/python multiexecution_cic.py --models SAD --num-executions 12 --seed-start 0
.venv/bin/python multiexecution_cic.py --models LODA --num-executions 12 --seed-start 0
.venv/bin/python multiexecution_cic.py --models OCSVM --num-executions 12 --seed-start 0

.venv/bin/python merge_cic_summaries.py
```

Available options in `multiexecution_cic.py`:

| Option | Default | Description |
|---|---|---|
| `--num-executions` | `12` | Number of seeds per model |
| `--seed-start` | `0` | Starting seed; subsequent seeds are consecutive integers |
| `--models` | `SAD LODA OCSVM` | Models to run |
| `--datasets` | `NF-CSE-CIC-IDS2018` | Dataset to run |
| `--output-dir` | `resultados` | Output directory |
| `--summary-name` | derived from the models | Aggregate JSON filename |
| `--skip-existing` | disabled | Reuse existing per-run JSON files |

Outputs:

- `resultados/multisemilla_cic_ids2018.json`: aggregate summary with means,
  standard deviations, timings, and per-run results.
- `resultados/multisemilla_cic_ids2018_SAD.json`,
  `resultados/multisemilla_cic_ids2018_LODA.json`, and
  `resultados/multisemilla_cic_ids2018_OCSVM.json`: summaries by model.
- `resultados/multisemilla_cic_ids2018/raw/`: one JSON file per model and seed
  (36 files), with validation and test metrics and timings.

Each run starts as a separate process and sets its seed explicitly, so the
tables can be reproduced with the same library versions.

## References

- Single-run SAD results on CIC: `resultados_sad_cic_ids2018.md`.
- Single-run LODA results on CIC: `resultados_loda_cic_ids2018.md`.
- Single-run One-Class SVM results on CIC:
  `resultados_ocsvm_cic_ids2018.md`.
- Multi-seed results on UNSW:
  `resultados_multisemilla_sad_loda_unsw.md`.
- One-Class SVM pipeline on UNSW:
  `resultados_split_entrenamiento_validacion_test.md`.
