# Multi-seed evaluation of the best LODA configurations

The configurations selected in the parameter sweep are evaluated with 12
seeds. The online protocol fixes the threshold on the validation set and
evaluates the test set once.

- Seeds: 0-11
- Warm-up flows: 100000

## NF-UNSW-NB15-v2

Configuration: `StandardScaler`, `n_bins=20`, `n_random_cuts=50`.

| Split | Accuracy | Recall | FPR | Precision | F1 |
|---|---:|---:|---:|---:|---:|
| Validation | 97.1398 ± 1.3742% | 99.9528 ± 0.1634% | 5.6732 ± 2.6870% | 94.6839 ± 2.4090% | 97.2332 ± 1.3005% |
| Test | 97.6758 ± 1.1332% | 99.9485 ± 0.1786% | 4.5969 ± 2.2031% | 95.6409 ± 2.0149% | 97.7378 ± 1.0837% |

Threshold: q = 0.9250 ± 0.0261; value = 1.130311 ± 0.229951. Test time: 0.0572 ± 0.0011 ms/flow.

