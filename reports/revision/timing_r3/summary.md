# Timing session

Repeats ran at one speed: **True** (retraining, core: [434.37, 434.24, 434.39]).

| rule | rate | epochs | core s | whole s | retraining / core | retraining / whole | peak MB |
|---|---|---|---|---|---|---|---|
| increment | 0.005 | 3 | 134.5 ± 6.6 | 137.0 ± 7.2 | 3.23 | 3.18 | 629 |
| cumulative | 0.005 | 3 | 136.8 ± 0.1 | 159.2 ± 0.1 | 3.17 | 2.73 | 862 |
| cumulative | 0.005 | 5 | 222.4 ± 0.3 | 244.8 ± 0.3 | 1.95 | 1.78 | 860 |
| cumulative | 0.01 | 3 | 136.6 ± 0.3 | 159.1 ± 0.3 | 3.18 | 2.74 | 862 |
| cumulative | 0.01 | 5 | 222.0 ± 0.1 | 244.4 ± 0.1 | 1.96 | 1.78 | 861 |
| cumulative | 0.025 | 3 | 135.9 ± 0.2 | 158.2 ± 0.3 | 3.20 | 2.75 | 864 |
| cumulative | 0.025 | 5 | 220.5 ± 0.5 | 242.8 ± 0.4 | 1.97 | 1.79 | 861 |
| replay | 0.005 | 3 | 222.7 ± 3.6 | 245.0 ± 3.8 | 1.95 | 1.78 | 865 |
| retraining | | | 434.3 ± 0.1 | 435.3 ± 0.1 | | | |
