# Anomaly detection in network flows using unsupervised online machine learning

> Alberto Miguel-Diez, Adrián Campazas-Vega, Ángel Manuel Guerrero-Higueras, Claudia Álvarez-Aparicio and Vicente Matellán-Olivera

## Abstract

Nowadays, the volume of network traffic continues to grow, along with the frequency and sophistication of attacks. This scenario highlights the need for solutions capable of continuously adapting, since network behavior is dynamic and changes over time. This work presents a comparative evaluation of three anomaly detection models for network flows using unsupervised machine learning with online learning capabilities. This approach allows the system to dynamically learn the normal behavior of the network and detect deviations without requiring labeled data, which is particularly useful in real-world environments where traffic is constantly changing and labeled data is scarce. The models were implemented using the River library, employing One-Class SVM (OCSVM), Lightweight On-line Detector of Anomalies (LODA), and Standard Absolute Deviation (SAD), and evaluated on three datasets: NF-UNSW-NB15, NF-UNSW-NB15-v2, and NF-CSE-CIC-IDS2018. The results show that OCSVM achieves the highest accuracy on both UNSW-based datasets, reaching 99.96% accuracy, 100% recall, and a false positive rate of 0.07% on NF-UNSW-NB15-v2. Conversely, SAD achieves the best performance on NF-CSE-CIC-IDS2018, with 91.20% accuracy and a false positive rate of 6.80%. In addition, the low mean processing time per flow (≤0.0024 ms for OCSVM and ≤0.0052 ms for SAD) supports the feasibility of these approaches for real-time applications.

## Repository structure

**Detector and hyperparameter scripts**

* [`hyperparameter_optimization.py`](hyperparameter_optimization.py): Searches One-Class SVM hyperparameters using a validation split and evaluates the selected configuration on the held-out test split.
* [`ocsvm_cic.py`](ocsvm_cic.py): Evaluates One-Class SVM with fixed hyperparameters on a labeled network-flow CSV.
* [`loda_detector.py`](loda_detector.py): Trains and evaluates the LODA detector.
* [`sad_detector.py`](sad_detector.py): Evaluates the SAD detector.

**Experiment runners and summaries**

* [`multiexecution.py`](multiexecution.py): Repeats the One-Class SVM hyperparameter optimization experiment.
* [`multiexecution_cic.py`](multiexecution_cic.py): Runs multi-seed evaluations on NF-CSE-CIC-IDS2018.
* [`multiexecution_sad_loda.py`](multiexecution_sad_loda.py): Runs multi-seed evaluations of SAD, LODA, and One-Class SVM on NF-UNSW-NB15 and NF-UNSW-NB15-v2.
* [`merge_cic_summaries.py`](merge_cic_summaries.py): Combines per-model CIC multi-seed summaries into one JSON file.
* [`results/`](results/): Experiment reports, aggregate summaries, and per-run JSON files. 

**Configuration, utilities, and documentation**

* [`config.yaml`](config.yaml): Dataset paths and experiment settings.
* [`parameters.py`](parameters.py): Defines the `Parameters` class for hyperparameter configurations.
* [`timing_utils.py`](timing_utils.py): Summarizes per-flow latency and aggregates timings across runs.
* [`tests/`](tests/): Unit and integration tests for the project scripts.

## Usage

### Set up the environment

Run these commands from the repository root. The experiments use Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install river numpy pandas scikit-learn matplotlib PyYAML Pillow
```

Download the labeled NetFlow CSVs separately. In [`config.yaml`](config.yaml),
set `FILENAME` to the CSV you want to use for the One-Class SVM grid search.
The CSV must contain the columns listed in `FEATURES`, including `Label`
(`0` for benign flows, `1` for anomalies).

### Run a single experiment

Search the One-Class SVM hyperparameter grid defined in `config.yaml`:

```bash
python hyperparameter_optimization.py
```

Run SAD or LODA with validation-based threshold selection, or evaluate
One-Class SVM with fixed hyperparameters. Use `--filename` to select the input
CSV and `--help` to see the options for each script.

```bash
python sad_detector.py --filename ../NF-UNSW-NB15.csv
python loda_detector.py --filename ../NF-UNSW-NB15.csv
python ocsvm_cic.py --filename /tmp/opencode/NF-CSE-CIC-IDS2018-shuffled.csv
```

For the CIC example, first create `/tmp/opencode` and prepare the shuffled CSV
using the [CIC reproducibility instructions](results/resultados_multisemilla_cic_ids2018.md#reproducibility).

### Run multiple seeds

For the UNSW runner, place `NF-UNSW-NB15.csv` and `NF-UNSW-NB15-v2.csv` one
directory above the repository. The CIC runner uses the shuffled CSV at the
path shown above. These runners read dataset paths from their `DATASETS`
mappings rather than `FILENAME` in `config.yaml`. Update the mappings if
your files are elsewhere.

```bash
python multiexecution_sad_loda.py --num-executions 12 --output-dir runs/unsw
python multiexecution_cic.py --num-executions 12 --output-dir runs/cic
```

By default, both runners evaluate all three models with seeds `0` through `11`.
They write an aggregate JSON summary and per-run JSON files under the selected
output directory. Use `--models` or `--datasets` to limit the run, and
`--seed-start` to change the first seed.

To repeat the One-Class SVM grid search itself, run `python multiexecution.py`.
Its `NUM_EXECUTIONS` constant controls the number of runs.

### Plot cumulative test accuracy

Use the multi-seed runners to generate the figure for all three models and
datasets, with the same settings and seeds `0–11` as the paper. Prepare the
shuffled CIC CSV as described [above](#run-a-single-experiment).

```bash
python multiexecution_sad_loda.py --num-executions 12 --output-dir runs/accuracy/unsw --save-accuracy-curves --skip-existing
python multiexecution_cic.py --num-executions 12 --output-dir runs/accuracy/cic --save-accuracy-curves --skip-existing
python render_test_accuracy.py --unsw-dir runs/accuracy/unsw --cic-dir runs/accuracy/cic --output runs/accuracy/test_accuracy.pdf
```

The runners store one `.accuracy.npy` file next to each per-seed JSON.
Historical JSON files only contain final metrics, so rerun the model–dataset
pairs to record the curves. The runners use the existing paper configurations:
SAD and LODA select their thresholds on validation as before, and One-Class SVM
uses the fixed settings. `--skip-existing` reuses runs that already have a
curve, which lets you resume an interrupted batch.

At flow $n$, the curve is the fraction of correct predictions among the first
$n$ test flows. The plot aligns runs by flow index and shows their mean
and ±1 sample standard deviation. Change the output extension to `.png` for
a preview. By default, each panel zooms to the range after the first 1% of the
test stream; use `--full-y-axis` to see the initial fluctuations on a 0–100%
scale. The stored curves always include every flow from the first onward.

## Data split and hyperparameter selection

The pipeline splits the flows into four disjoint sets:

* **Scaler**: a small set of benign flows used to initialise the scaler.
* **Training**: benign flows used for the warm-up phase.
* **Validation**: a balanced set (the same number of benign and anomalous flows) used to select the hyperparameters.
* **Test**: a balanced set, disjoint from the validation set, used only for the final evaluation.

The hyperparameter grid is evaluated on the validation set and the best configuration is
selected using `SELECTION_METRIC`. The selected configuration is then retrained from
scratch and evaluated once on the held-out test set.

Two extra parameters control this behaviour in `config.yaml`:

* `VALIDATION_RATIO`: fraction of the anomalous flows assigned to the validation set (the rest go to the test set). Default `0.5`.
* `SELECTION_METRIC`: metric used to pick the best configuration (`accuracy`, `precision`, `recall`, `false_positive` or `f1`). Default `f1`.

## Tests

The unit and integration tests can be run with:

```bash
python3 -m unittest discover -s tests -v
```

## Acknowledgements

This research is a result of Grant Explicit PID2024-162298OB-I00 and Grant CENTAURO PLEC2023-010360 funded by MICIU/AEI/10.13039/501100011033 and, as appropriate, by "ERDF A way of making Europe", by "ERDF/EU", by the "European Union" or by the "European Union NextGenerationEU/PRTR".

![logo of EXPLICIT](imgs/explicit-logo.jpg)

![logo of CENTAURO](imgs/centauro-logo.jpg)
