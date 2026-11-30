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

To run the hyperparameter optimization script, use the following command:

```bash
python3 hyperparameter_optimization.py
```

To run with multiple executions, use the following command (the attribute `NUM_EXECUTIONS` controls the number of runs):

```bash
python3 multiexecution.py
```

It's important to update the `config.yaml` file with the appropriate dataset paths and parameters before running the scripts.

## Data split and hyperparameter selection

The pipeline splits the flows into four disjoint sets:

* **Scaler**: a small set of benign flows used to initialise the scaler.
* **Training**: benign flows used for the warm-up phase.
* **Validation**: a balanced set (the same number of benign and anomalous flows) used to select the hyperparameters.
* **Test**: a balanced set, disjoint from the validation set, used only for the final evaluation.

The hyperparameter grid is evaluated on the validation set and the best configuration is
selected using `SELECTION_METRIC`. The selected configuration is then retrained from
scratch and evaluated once on the held-out test set. The scaler is fitted on the scaler
and training flows only, so the validation and test sets remain held out.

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
