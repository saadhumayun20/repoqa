# Exploratory results (commit 1064e8a-dirty, 40 questions)

Means with 95% bootstrap CIs (resampled within repo). Exploratory: no p-values.

## 1. Recall@4k by subgroup

| subgroup | n | `window+hybrid` | `ast+hybrid` | `ast+hybrid+graph` | `ast+hybrid+rr` | `ast+dense` | `ast+dense+graph` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | 40 | 0.756 [0.65, 0.85] | 0.810 [0.71, 0.90] | 0.823 [0.74, 0.90] | 0.781 [0.68, 0.88] | 0.852 [0.78, 0.92] | 0.871 [0.80, 0.93] |
| type = locate | 12 | 0.833 [0.58, 1.00] | 0.917 [0.75, 1.00] | 0.917 [0.75, 1.00] | 0.833 [0.58, 1.00] | 1.000 [1.00, 1.00] | 1.000 [1.00, 1.00] |
| type = explain | 12 | 0.875 [0.71, 1.00] | 0.875 [0.71, 1.00] | 0.917 [0.83, 1.00] | 0.917 [0.83, 1.00] | 0.958 [0.88, 1.00] | 0.958 [0.88, 1.00] |
| type = cross_file | 16 | 0.609 [0.51, 0.72] | 0.682 [0.55, 0.81] | 0.682 [0.56, 0.80] | 0.641 [0.50, 0.78] | 0.661 [0.55, 0.78] | 0.708 [0.59, 0.82] |
| has identifier | 15 | 0.750 [0.59, 0.90] | 0.861 [0.73, 0.97] | 0.861 [0.73, 0.97] | 0.867 [0.72, 1.00] | 0.928 [0.81, 1.00] | 0.928 [0.81, 1.00] |
| no identifier | 25 | 0.760 [0.63, 0.88] | 0.780 [0.64, 0.90] | 0.800 [0.69, 0.90] | 0.730 [0.60, 0.85] | 0.807 [0.71, 0.90] | 0.837 [0.75, 0.92] |
| repo = flask | 20 | 0.783 [0.63, 0.91] | 0.796 [0.65, 0.92] | 0.808 [0.68, 0.93] | 0.800 [0.65, 0.93] | 0.879 [0.79, 0.96] | 0.904 [0.83, 0.97] |
| repo = django | 20 | 0.729 [0.58, 0.87] | 0.825 [0.69, 0.94] | 0.838 [0.72, 0.94] | 0.762 [0.62, 0.89] | 0.825 [0.70, 0.94] | 0.838 [0.72, 0.94] |

## 2. Recall at each token budget (mean over 40)

| config | 1k | 2k | 3k | 4k | 6k | 8k |
| --- | --- | --- | --- | --- | --- | --- |
| `window+hybrid` | 0.442 | 0.635 | 0.698 | 0.756 | 0.825 | 0.875 |
| `ast+hybrid` | 0.533 | 0.692 | 0.748 | 0.810 | 0.867 | 0.881 |
| `ast+hybrid+graph` | 0.533 | 0.704 | 0.760 | 0.823 | 0.867 | 0.900 |
| `ast+hybrid+rr` | 0.412 | 0.567 | 0.760 | 0.781 | 0.825 | 0.850 |
| `ast+dense` | 0.694 | 0.756 | 0.852 | 0.852 | 0.919 | 0.925 |
| `ast+dense+graph` | 0.694 | 0.787 | 0.852 | 0.871 | 0.906 | 0.919 |

## 3. Varying alpha (graph neighbour weight), Recall@4k

| config | α=0.25 | α=0.5 | α=0.75 | α=1.0 | no graph |
| --- | --- | --- | --- | --- | --- |
| `ast+hybrid+graph` | 0.823 (cf 0.682) | 0.823 (cf 0.682) | 0.817 (cf 0.667) | 0.808 (cf 0.646) | 0.810 (cf 0.682) |
| `ast+dense+graph` | 0.858 (cf 0.677) | 0.871 (cf 0.708) | 0.871 (cf 0.708) | 0.871 (cf 0.708) | 0.852 (cf 0.661) |
| `ast+bm25+graph` | 0.546 (cf 0.458) | 0.590 (cf 0.474) | 0.583 (cf 0.458) | 0.558 (cf 0.458) | 0.531 (cf 0.422) |

(cf = mean over the 16 cross_file questions; the pre-registered value is α = 0.5.)

## 4. Graph-added chunks in the packed 4k context

| config | questions with ≥1 graph chunk | graph chunks packed | overlap gold | gold spans hit only because of them |
| --- | --- | --- | --- | --- |
| `ast+hybrid+graph` | 14 / 40 | 43 | 2 (5%) | 1 |
| `ast+dense+graph` | 20 / 40 | 52 | 0 (0%) | 0 |
| `ast+bm25+graph` | 21 / 40 | 74 | 3 (4%) | 3 |
| `ast+hybrid+rr+graph` | 22 / 40 | 96 | 0 (0%) | 0 |
