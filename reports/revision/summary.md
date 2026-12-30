# Revision runs: summary

Every number is an aggregate of the per-job reports in this folder; `summary.json` has the full detail.

## Pairing of the diacritization arms (R1.5)

| corpus | sentences | strictly paired | tokens bare / diacritized | diacritic-only tokens | filter would drop | duplicate only when bare | old diacritized arm: tokens shared |
|---|---|---|---|---|---|---|---|
| lexicon | 1,435,791 | True | 16,000,007 / 16,000,590 | 583 | 815 | 82780 | 0.9781 |
| mixed | 807,596 | True | 16,000,080 / 16,000,403 | 323 | 665 | 8204 | 0.9959 |
| news | 522,606 | True | 15,987,479 / 15,989,212 | 1733 | 7 | 503 | 0.9994 |

## What each rule admits (R1.4)

| order | update | increment rule | cumulative rule | of which only cumulative | increment rule catches up | gap |
|---|---|---|---|---|---|---|
| A (interleaved [1, 2, 3]) | 1 | 16,321 | 26,463 | 10,142 | 0 | 10,142 |
| A (interleaved [1, 2, 3]) | 2 | 2,766 | 17,372 | 15,618 | 1,012 | 24,748 |
| A (interleaved [1, 2, 3]) | 3 | 1,622 | 14,577 | 14,358 | 1,403 | 37,703 |
| B (interleaved [3, 1, 2]) | 1 | 15,468 | 25,656 | 10,188 | 0 | 10,188 |
| B (interleaved [3, 1, 2]) | 2 | 3,464 | 18,302 | 16,043 | 1,205 | 25,026 |
| B (interleaved [3, 1, 2]) | 3 | 1,777 | 14,454 | 14,198 | 1,521 | 37,703 |
| C (blocks [1, 2, 3]) | 1 | 12,133 | 21,139 | 9,006 | 0 | 9,006 |
| C (blocks [1, 2, 3]) | 2 | 9,118 | 21,453 | 14,270 | 1,935 | 21,341 |
| C (blocks [1, 2, 3]) | 3 | 7,629 | 15,820 | 10,436 | 2,245 | 29,532 |
| D (blocks [3, 2, 1]) | 1 | 17,774 | 25,646 | 7,872 | 0 | 7,872 |
| D (blocks [3, 2, 1]) | 2 | 7,758 | 20,166 | 14,075 | 1,667 | 20,280 |
| D (blocks [3, 2, 1]) | 3 | 3,348 | 12,600 | 10,550 | 1,298 | 29,532 |

## Timings on one machine (R1.1)

Replaced on 26 Dec 2026 by one session for every cost figure of the paper: `timing_r3/summary.md` and `summary.json` (written by `scripts/rev_timing_round3_collect.py`). Its table:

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

core = three updates: reading the count table, scanning the increment, updating the vocabulary, retrieving replayed text, training; retraining: vocabulary scan + training. whole = wall time of the three update calls plus the single count of the base corpus; retraining: wall time of the whole process. The retraining time includes five epoch checkpoint writes (about 0.6 s); the updates write none.

## Chains across seeds and stream orders (R2.2)

| model | order | rule | rate | epochs | seeds | stability, last update | vs base at end | recall | fidelity | kept | recovered | if untrained | macro-F1 | M token-epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cbow | A | cumulative | 0.005 | 3 | 5 | 0.882 ± 0.001 | 0.687 ± 0.001 | 1.000 ± 0.000 | 0.419 ± 0.001 | 0.101 ± 0.001 | 0.017 ± 0.000 | 0.0000 ± 0.0000 | 0.683 ± 0.003 | 48.0 ± 0.0 |
| cbow | A | increment | 0.005 | 3 | 5 | 0.886 ± 0.002 | 0.700 ± 0.001 | 0.782 ± 0.000 | 0.426 ± 0.001 | 0.102 ± 0.001 | - | - | 0.682 ± 0.003 | 48.0 ± 0.0 |
| cbow | A | replay | 0.005 | 3 | 5 | 0.848 ± 0.002 | 0.637 ± 0.001 | 1.000 ± 0.000 | 0.460 ± 0.001 | 0.116 ± 0.001 | 0.035 ± 0.002 | 0.0000 ± 0.0000 | 0.689 ± 0.002 | 76.8 ± 0.0 |
| cbow | A | replay_random | 0.005 | 3 | 5 | 0.870 ± 0.002 | 0.681 ± 0.001 | 1.000 ± 0.000 | 0.426 ± 0.001 | 0.105 ± 0.001 | 0.019 ± 0.000 | 0.0000 ± 0.0000 | 0.685 ± 0.002 | 76.6 ± 0.0 |
| cbow | B | cumulative | 0.005 | 3 | 5 | 0.881 ± 0.001 | 0.687 ± 0.001 | 1.000 ± 0.000 | 0.419 ± 0.001 | 0.101 ± 0.000 | 0.016 ± 0.000 | 0.0000 ± 0.0000 | 0.685 ± 0.002 | 48.0 ± 0.0 |
| cbow | B | increment | 0.005 | 3 | 5 | 0.885 ± 0.002 | 0.700 ± 0.001 | 0.782 ± 0.000 | 0.425 ± 0.001 | 0.101 ± 0.001 | - | - | 0.684 ± 0.003 | 48.0 ± 0.0 |
| cbow | B | replay | 0.005 | 3 | 5 | 0.848 ± 0.002 | 0.637 ± 0.001 | 1.000 ± 0.000 | 0.460 ± 0.001 | 0.116 ± 0.001 | 0.037 ± 0.001 | 0.0000 ± 0.0000 | 0.690 ± 0.003 | 76.5 ± 0.0 |
| cbow | C | cumulative | 0.005 | 3 | 5 | 0.849 ± 0.002 | 0.687 ± 0.001 | 1.000 ± 0.000 | 0.409 ± 0.001 | 0.092 ± 0.001 | 0.009 ± 0.000 | 0.0000 ± 0.0000 | 0.682 ± 0.002 | 48.0 ± 0.0 |
| cbow | C | increment | 0.005 | 3 | 5 | 0.854 ± 0.001 | 0.698 ± 0.001 | 0.829 ± 0.000 | 0.415 ± 0.001 | 0.093 ± 0.000 | - | - | 0.683 ± 0.002 | 48.0 ± 0.0 |
| cbow | C | replay | 0.005 | 3 | 5 | 0.832 ± 0.001 | 0.647 ± 0.001 | 1.000 ± 0.000 | 0.440 ± 0.000 | 0.104 ± 0.000 | 0.016 ± 0.001 | 0.0000 ± 0.0000 | 0.688 ± 0.002 | 73.5 ± 0.0 |
| cbow | D | cumulative | 0.005 | 3 | 5 | 0.886 ± 0.001 | 0.686 ± 0.001 | 1.000 ± 0.000 | 0.409 ± 0.001 | 0.093 ± 0.000 | 0.009 ± 0.000 | 0.0000 ± 0.0000 | 0.683 ± 0.002 | 48.0 ± 0.0 |
| cbow | D | increment | 0.005 | 3 | 5 | 0.889 ± 0.002 | 0.697 ± 0.002 | 0.829 ± 0.000 | 0.414 ± 0.001 | 0.093 ± 0.001 | - | - | 0.684 ± 0.002 | 48.0 ± 0.0 |
| cbow | D | replay | 0.005 | 3 | 5 | 0.859 ± 0.001 | 0.645 ± 0.001 | 1.000 ± 0.000 | 0.445 ± 0.001 | 0.105 ± 0.001 | 0.018 ± 0.001 | 0.0000 ± 0.0000 | 0.690 ± 0.004 | 72.9 ± 0.0 |
| sg | A | cumulative | 0.005 | 3 | 3 | 0.781 ± 0.001 | 0.482 ± 0.001 | 1.000 ± 0.000 | 0.411 ± 0.002 | 0.141 ± 0.000 | 0.013 ± 0.001 | 0.0000 ± 0.0000 | 0.704 ± 0.002 | 48.0 ± 0.0 |
| sg | A | increment | 0.005 | 3 | 3 | 0.782 ± 0.001 | 0.491 ± 0.001 | 0.782 ± 0.000 | 0.418 ± 0.001 | 0.140 ± 0.000 | - | - | 0.702 ± 0.004 | 48.0 ± 0.0 |
| sg | A | replay | 0.005 | 3 | 3 | 0.760 ± 0.002 | 0.469 ± 0.000 | 1.000 ± 0.000 | 0.456 ± 0.000 | 0.171 ± 0.001 | 0.024 ± 0.001 | 0.0000 ± 0.0000 | 0.707 ± 0.001 | 76.8 ± 0.0 |

## Update schedule sweep (R2.2)

| model | order | rule | rate | epochs | seeds | stability, last update | vs base at end | recall | fidelity | kept | recovered | if untrained | macro-F1 | M token-epochs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cbow | A | cumulative | 0.005 | 5 | 2 | 0.856 ± 0.001 | 0.620 ± 0.001 | 1.000 ± 0.000 | 0.486 ± 0.001 | 0.126 ± 0.001 | 0.034 ± 0.002 | 0.0000 ± 0.0000 | 0.689 ± 0.000 | 79.9 ± 0.0 |
| cbow | A | cumulative | 0.01 | 3 | 2 | 0.845 ± 0.001 | 0.601 ± 0.002 | 1.000 ± 0.000 | 0.508 ± 0.001 | 0.134 ± 0.001 | 0.039 ± 0.000 | 0.0000 ± 0.0000 | 0.691 ± 0.004 | 48.0 ± 0.0 |
| cbow | A | cumulative | 0.01 | 5 | 2 | 0.817 ± 0.001 | 0.527 ± 0.001 | 1.000 ± 0.000 | 0.585 ± 0.002 | 0.186 ± 0.000 | 0.083 ± 0.001 | 0.0000 ± 0.0000 | 0.699 ± 0.002 | 79.9 ± 0.0 |
| cbow | A | cumulative | 0.025 | 3 | 2 | 0.773 ± 0.000 | 0.466 ± 0.001 | 1.000 ± 0.000 | 0.607 ± 0.002 | 0.230 ± 0.000 | 0.107 ± 0.005 | 0.0000 ± 0.0000 | 0.711 ± 0.001 | 48.0 ± 0.0 |
| cbow | A | cumulative | 0.025 | 5 | 2 | 0.741 ± 0.000 | 0.393 ± 0.002 | 1.000 ± 0.000 | 0.570 ± 0.002 | 0.251 ± 0.000 | 0.129 ± 0.004 | 0.0000 ± 0.0000 | 0.715 ± 0.001 | 79.9 ± 0.0 |
| cbow | A | increment | 0.005 | 5 | 2 | 0.858 ± 0.000 | 0.629 ± 0.001 | 0.782 ± 0.000 | 0.495 ± 0.000 | 0.127 ± 0.001 | - | - | 0.689 ± 0.000 | 79.9 ± 0.0 |
| cbow | A | increment | 0.01 | 3 | 2 | 0.848 ± 0.000 | 0.610 ± 0.001 | 0.782 ± 0.000 | 0.515 ± 0.000 | 0.136 ± 0.003 | - | - | 0.692 ± 0.001 | 48.0 ± 0.0 |
| cbow | A | increment | 0.01 | 5 | 2 | 0.816 ± 0.001 | 0.534 ± 0.000 | 0.782 ± 0.000 | 0.591 ± 0.001 | 0.194 ± 0.001 | - | - | 0.699 ± 0.001 | 79.9 ± 0.0 |
| cbow | A | increment | 0.025 | 3 | 2 | 0.775 ± 0.002 | 0.468 ± 0.001 | 0.782 ± 0.000 | 0.604 ± 0.000 | 0.240 ± 0.001 | - | - | 0.712 ± 0.000 | 48.0 ± 0.0 |
| cbow | A | increment | 0.025 | 5 | 2 | 0.742 ± 0.001 | 0.394 ± 0.001 | 0.782 ± 0.000 | 0.565 ± 0.000 | 0.251 ± 0.000 | - | - | 0.717 ± 0.003 | 79.9 ± 0.0 |
| cbow | A | replay | 0.005 | 5 | 2 | 0.823 ± 0.001 | 0.567 ± 0.003 | 1.000 ± 0.000 | 0.536 ± 0.000 | 0.153 ± 0.001 | 0.070 ± 0.001 | 0.0000 ± 0.0000 | 0.695 ± 0.003 | 128.0 ± 0.0 |
| cbow | A | replay | 0.01 | 3 | 2 | 0.808 ± 0.001 | 0.546 ± 0.001 | 1.000 ± 0.000 | 0.559 ± 0.003 | 0.165 ± 0.001 | 0.077 ± 0.001 | 0.0000 ± 0.0000 | 0.698 ± 0.003 | 76.8 ± 0.0 |
| cbow | A | replay | 0.01 | 5 | 2 | 0.786 ± 0.001 | 0.477 ± 0.001 | 1.000 ± 0.000 | 0.618 ± 0.002 | 0.231 ± 0.000 | 0.164 ± 0.004 | 0.0000 ± 0.0000 | 0.707 ± 0.001 | 128.0 ± 0.0 |
| cbow | A | replay | 0.025 | 3 | 2 | 0.743 ± 0.000 | 0.414 ± 0.002 | 1.000 ± 0.000 | 0.602 ± 0.001 | 0.233 ± 0.002 | 0.154 ± 0.000 | 0.0000 ± 0.0000 | 0.709 ± 0.003 | 76.8 ± 0.0 |
| cbow | A | replay | 0.025 | 5 | 2 | 0.721 ± 0.002 | 0.355 ± 0.001 | 1.000 ± 0.000 | 0.539 ± 0.001 | 0.205 ± 0.001 | 0.115 ± 0.010 | 0.0001 ± 0.0000 | 0.719 ± 0.002 | 128.0 ± 0.0 |

## Updates on old text only (R2.3)

- cbow: 15 runs, Jaccard 0.925 ± 0.001 (min 0.9233, max 0.928), cosine 0.9989 ± 0.0000
- sg: 3 runs, Jaccard 0.822 ± 0.001 (min 0.8209, max 0.8236), cosine 0.9935 ± 0.0000

## Sentiment task, paired over documents (R2.4)

| contrast | mean difference | seeds | interval above zero | below zero |
|---|---|---|---|---|
| cbow: increment minus no_update | +0.0059 | 5 | 2 | 0 |
| cbow: cumulative minus increment | +0.0010 | 5 | 0 | 0 |
| cbow: replay minus cumulative | +0.0057 | 5 | 3 | 0 |
| cbow: replay minus replay_random | +0.0038 | 5 | 1 | 0 |
| cbow: retrained minus increment | +0.0305 | 5 | 5 | 0 |
| cbow: retrained minus replay | +0.0238 | 5 | 5 | 0 |
| sg: increment minus no_update | +0.0046 | 3 | 0 | 0 |
| sg: cumulative minus increment | +0.0022 | 3 | 0 | 0 |
| sg: replay minus cumulative | +0.0031 | 3 | 1 | 0 |
| sg: retrained minus increment | +0.0155 | 3 | 3 | 0 |
| sg: retrained minus replay | +0.0101 | 3 | 3 | 0 |

## Clitic variants, band-weighted with intervals (R2.6)

Weights: {'high': 0.1, 'low': 0.6, 'mid': 0.3}; 299 of 300 probes scored in every model.

| quantity | weighted | 95% interval | unweighted |
|---|---|---|---|
| composition=balanced | +0.0469 | [0.0377, 0.0574] | +0.0624 |
| composition=lexicon | +0.0473 | [0.0411, 0.0542] | +0.0639 |
| composition=mixed | +0.0506 | [0.0424, 0.0595] | +0.0720 |
| composition=news | +0.0635 | [0.0528, 0.0767] | +0.0842 |
| arm=noshakl | +0.0630 | [0.0548, 0.0721] | +0.0848 |
| arm=shakl | +0.0412 | [0.0341, 0.0486] | +0.0565 |
| architecture=cbow | +0.0217 | [0.0173, 0.0267] | +0.0304 |
| architecture=fasttext_cbow | +0.0946 | [0.0786, 0.1125] | +0.1221 |
| architecture=sg | +0.0400 | [0.0345, 0.0463] | +0.0594 |
| composition: lexicon minus balanced | +0.0004 | [-0.0082, 0.0082] | +0.0015 |
| composition: mixed minus balanced | +0.0037 | [-0.0029, 0.0092] | +0.0096 |
| composition: news minus balanced | +0.0165 | [0.0105, 0.0231] | +0.0218 |
| composition: mixed minus lexicon | +0.0033 | [-0.0028, 0.0095] | +0.0081 |
| composition: news minus lexicon | +0.0161 | [0.0054, 0.0284] | +0.0203 |
| composition: news minus mixed | +0.0128 | [0.0028, 0.0239] | +0.0122 |
| arm: shakl minus noshakl | -0.0218 | [-0.0248, -0.019] | -0.0283 |
| architecture: fasttext_cbow minus cbow | +0.0729 | [0.0585, 0.0885] | +0.0916 |
| architecture: sg minus cbow | +0.0183 | [0.0141, 0.0224] | +0.0290 |
| architecture: sg minus fasttext_cbow | -0.0546 | [-0.0717, -0.04] | -0.0626 |
| interaction: arm effect in lexicon minus in balanced | -0.0290 | [-0.0364, -0.0217] | -0.0353 |
| interaction: arm effect in mixed minus in balanced | -0.0054 | [-0.0113, 0.0001] | -0.0085 |
| interaction: arm effect in news minus in balanced | +0.0140 | [0.01, 0.0182] | +0.0197 |
| interaction: arm effect in mixed minus in lexicon | +0.0236 | [0.0155, 0.0316] | +0.0269 |
| interaction: arm effect in news minus in lexicon | +0.0430 | [0.036, 0.0504] | +0.0551 |
| interaction: arm effect in news minus in mixed | +0.0194 | [0.0137, 0.0254] | +0.0282 |
| balanced: shakl minus noshakl | -0.0167 | [-0.0203, -0.0128] | -0.0223 |
| lexicon: shakl minus noshakl | -0.0457 | [-0.0529, -0.0392] | -0.0576 |
| mixed: shakl minus noshakl | -0.0221 | [-0.0276, -0.0168] | -0.0308 |
| news: shakl minus noshakl | -0.0027 | [-0.0052, -0.0004] | -0.0026 |
| cbow: shakl minus noshakl | -0.0108 | [-0.014, -0.008] | -0.0139 |
| fasttext_cbow: shakl minus noshakl | -0.0421 | [-0.0483, -0.0363] | -0.0532 |
| sg: shakl minus noshakl | -0.0125 | [-0.0167, -0.0086] | -0.0179 |

## Corpus draws, CBOW cells (R2.5)

| cell | draws | vocabulary | macro-F1 | synonym AUC | clitic rate |
|---|---|---|---|---|---|
| lexicon.noshakl.cbow | 3 | 115746 ± 1093 | 0.677 ± 0.002 | 0.859 ± 0.012 | 0.041 ± 0.001 |
| lexicon.shakl.cbow | 3 | 127288 ± 1030 | 0.663 ± 0.001 | 0.832 ± 0.024 | 0.011 ± 0.001 |
| mixed.noshakl.cbow | 3 | 91143 ± 4246 | 0.687 ± 0.004 | 0.881 ± 0.022 | 0.041 ± 0.002 |
| mixed.shakl.cbow | 3 | 113160 ± 4365 | 0.674 ± 0.001 | 0.857 ± 0.022 | 0.023 ± 0.001 |
| news.noshakl.cbow | 3 | 86451 ± 0 | 0.711 ± 0.003 | 0.978 ± 0.002 | 0.042 ± 0.002 |
| news.shakl.cbow | 3 | 88742 ± 0 | 0.709 ± 0.002 | 0.979 ± 0.001 | 0.041 ± 0.002 |

