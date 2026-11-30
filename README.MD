# Anomaly detection in network flows using unsupervised online machine learning

> Alberto Miguel-Diez, Adrián Campazas-Vega, Ángel Manuel Guerrero-Higueras, Claudia Álvarez-Aparicio and Vicente Matellán-Olivera

## Abstract

Nowadays, the volume of network traffic continues to grow, along with the frequency and sophistication of attacks. This scenario highlights the need for solutions capable of continuously adapting, since network behavior is dynamic and changes over time. This work presents a comparative evaluation of three anomaly detection models for network flows using unsupervised machine learning with online learning capabilities. This approach allows the system to dynamically learn the normal behavior of the network and detect deviations without requiring labeled data, which is particularly useful in real-world environments where traffic is constantly changing and labeled data is scarce. The models were implemented using the River library, employing One-Class SVM (OCSVM), Lightweight On-line Detector of Anomalies (LODA), and Standard Absolute Deviation (SAD), and evaluated on three datasets: NF-UNSW-NB15, NF-UNSW-NB15-v2, and NF-CSE-CIC-IDS2018. The results show that OCSVM achieves the highest accuracy on both UNSW-based datasets, reaching 99.96% accuracy, 100% recall, and a false positive rate of 0.07% on NF-UNSW-NB15-v2. Conversely, SAD achieves the best performance on NF-CSE-CIC-IDS2018, with 91.20% accuracy and a false positive rate of 6.80%. In addition, the low mean processing time per flow (≤0.0024 ms for OCSVM and ≤0.0052 ms for SAD) supports the feasibility of these approaches for real-time applications.

## Files

This repository contains the following files and folders:

* **imgs/**: Directory containing images used in the project documentation (e.g., acknowledgements logos).

* **.gitignore**: Specifies files and directories that should be ignored by Git (e.g., temporary files, virtual environments).

* **CITATION.cff**: Citation File Format metadata that allows others to cite this software correctly in academic works.

* **README.md**: Main documentation file providing an overview of the project.

* **config.yaml**: Configuration file containing the main parameters and dataset paths used by the scripts.

* **tests/**: Unit and integration tests for the project scripts.

* **hyperparameter\_optimization.py**: Script to optimize hyperparameters of the One-Class SVM model using different scalers and learning rate schedulers.

* **multiexecution.py**: Script to automate multiple runs of the hyperparameter optimization process.

* **parameters.py**: Class Parameter.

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
