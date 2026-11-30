# Training and evaluation times and per-flow latency

Values are calculated over **12 runs** per model–dataset pair. The split is
fixed. Each seed changes only the order within each set and LODA's random
projections.

## 1. Offline phases and evaluation

| Dataset | Model | Selection / validation (s) | Final training (s) | Test evaluation (s) | Flows/s (1/mean) |
|---|---|---:|---:|---:|---:|
| NF-UNSW-NB15 | SAD | 60.89 ± 0.51 | 0.19 ± 0.00 | 0.38 ± 0.00 | 195,776 |
| NF-UNSW-NB15 | LODA | 98.56 ± 1.30 | 5.73 ± 0.07 | 6.79 ± 0.07 | 10,685 |
| NF-UNSW-NB15 | OCSVM | 0.31 ± 0.00 | 0.53 ± 0.01 | 0.32 ± 0.00 | 483,454 |
| NF-UNSW-NB15-v2 | SAD | 72.64 ± 1.16 | 0.19 ± 0.01 | 0.50 ± 0.02 | 193,374 |
| NF-UNSW-NB15-v2 | LODA | 67.38 ± 0.93 | 3.21 ± 0.06 | 5.30 ± 0.07 | 17,990 |
| NF-UNSW-NB15-v2 | OCSVM | 0.41 ± 0.00 | 0.54 ± 0.01 | 0.43 ± 0.01 | 470,943 |
| NF-CSE-CIC-IDS2018 | SAD | 144.86 ± 2.25 | 0.19 ± 0.00 | 5.40 ± 0.08 | 193,381 |
| NF-CSE-CIC-IDS2018 | LODA | 812.12 ± 29.87 | 5.71 ± 0.17 | 97.03 ± 3.76 | 10,519 |
| NF-CSE-CIC-IDS2018 | OCSVM | 4.59 ± 0.07 | 0.51 ± 0.01 | 4.75 ± 0.05 | 422,415 |

For SAD and LODA, the selection column measures the threshold search, which
retrains the model and evaluates each candidate on the validation set. For
One-Class SVM, it measures validation with the fixed quantile.

## 2. Evaluation latency distribution (ms)

| Dataset | Model | Mean | Between-run SD | Per-flow SD | Median | p95 | p99 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| NF-UNSW-NB15 | SAD | 0.0051 | 0.0000 | 0.0011 | 0.0044 | 0.0063 | 0.0068 | 0.0745 |
| NF-UNSW-NB15 | LODA | 0.0936 | 0.0010 | 0.0288 | 0.0698 | 0.1270 | 0.1285 | 0.2794 |
| NF-UNSW-NB15 | OCSVM | 0.0021 | 0.0000 | 0.0017 | 0.0005 | 0.0039 | 0.0043 | 0.0320 |
| NF-UNSW-NB15-v2 | SAD | 0.0052 | 0.0002 | 0.0011 | 0.0059 | 0.0063 | 0.0068 | 0.0577 |
| NF-UNSW-NB15-v2 | LODA | 0.0556 | 0.0008 | 0.0160 | 0.0427 | 0.0734 | 0.0762 | 0.2957 |
| NF-UNSW-NB15-v2 | OCSVM | 0.0021 | 0.0000 | 0.0017 | 0.0026 | 0.0039 | 0.0041 | 0.0243 |
| NF-CSE-CIC-IDS2018 | SAD | 0.0052 | 0.0001 | 0.0023 | 0.0059 | 0.0063 | 0.0067 | 1.4575 |
| NF-CSE-CIC-IDS2018 | LODA | 0.0951 | 0.0037 | 0.0289 | 0.0921 | 0.1277 | 0.1293 | 1.5225 |
| NF-CSE-CIC-IDS2018 | OCSVM | 0.0024 | 0.0000 | 0.0016 | 0.0036 | 0.0038 | 0.0041 | 0.0619 |

## 3. What the measurement covers

Per-flow evaluation latency includes record construction, `score_one`,
threshold comparison (or `classify`), and the online model update when the
flow is not flagged as anomalous. In One-Class SVM, that update includes
maintaining the `QuantileFilter` quantile.

The measurement excludes IP encoding and scaling (applied in a batch before
the loop, as in the evaluation protocol), CSV parsing, NetFlow export and
collection, and computation of metrics and curves.

`Between-run SD` is the standard deviation of the run means (n = 12).
`Per-flow SD` is the mean of the within-run standard deviations (jitter between
flows). When a high proportion of flows update the model, latency is bimodal:
flows flagged as anomalous skip the update and are processed much faster.

