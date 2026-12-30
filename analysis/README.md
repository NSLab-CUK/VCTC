# Table 10 and Supplementary Tables S26–S28

The folder `analysis/` in `VCTC-reproduction.zip` is self-contained. Extract it and run the commands below from the directory containing `analysis/`. The same paths work from the root of the VCTC project after merging the archive.

~~~bash
python -m pip install -r analysis/requirements.txt
python analysis/reproduce.py
~~~

The recorded environment is Python 3.12.14 and NumPy 2.5.4. No compiler, model checkpoint, vendor download or GPU is needed for these tables. The program checks all 21 inputs against `checksums.json`, rebuilds the results in `outputs/` and compares the five LaTeX fragments in `outputs/tex/` with the published-format copies in `reference/`. The reference files are read only after the calculations. To test in a fresh directory, copy this folder without `outputs/`. Run Python with its usual assertion checks enabled.

| Table | Inputs under `inputs/` | Results under `outputs/` | TeX under `outputs/tex/` |
|---|---|---|---|
| 10, upper | `counts_*.csv`, `support_*.npz` | `support.csv` | `table_10.tex` |
| 10, lower | `moments_*.npz` | `weighted_variance.csv` | `table_10_variance.tex` |
| S26 | `college_models.csv`, `validation_*.npz`, `college_test.csv` | `validation_scores.csv`, `validation_top_groups.csv`, `rankings.npz` | `table_s26.tex` |
| S27 | The same five draws, fitted settings and test AP records | `choices.csv`, `switches.csv`, `switch_counts.csv`, `validation_contrasts.csv` | `table_s27.tex` |
| S28 | `first_link_windows.csv` and four `metrics_*.csv` check tables | `metrics_by_seed.csv`, `metrics.csv` | `table_s28.tex` |

`reproduce.py` calculates support and window-level statistics. `statistics_vctc.py` computes the variance decomposition, weighted AP and selections. `tables.py` formats the numbers. The layout in `templates/table_10.tex` has a placeholder for all three data rows. The two Table 10 fragments belong together. To typeset the tables, copy all five regenerated files into `generated/` next to the article's `main.tex` and `supplement.tex`.

## Table 10

The files use seed 11, the 30-horizon forward kernel with decay scale one horizon, and both history states in training and validation. The suffixes `college`, `email` and `mathoverflow` identify the graphs. Each row of `counts_*` records a window and state, including the full candidate count `n` and the subset `supported` with positive structural support. For this subset, `support_*` stores the window, state (0 first, 1 repeat), support Q, conditional mean mu and variance V. The zero-variance percentage uses all supported rows as its denominator. Quantiles and tail rates use the positive-mean rows only, with equal weight per pair and cutoff.

The program checks the positive-mean rows in both sources in the same order. Their counts are 27,765, 752,547 and 21,385. In `moments_*`, B denotes the independent Poisson cell variance and I the sum of binary-cell variances. The numerator of the covariance term is V minus I. The five means are averages of individual ratios, and the median V/B is computed directly. The original single-precision mu and V and double-precision B and I are converted to double precision for aggregation.

## Validation rankings and selections

The five draws and five training seeds are 11, 22, 33, 44 and 55. The retained fits comprise the original pooled-AP winner for each seed in A1 and A4. The inputs hold their scores on each draw. Discarded grid fits cannot be reselected. Each `validation_D.npz` stores `y`, inverse inclusion `weight`, day index `idx` and ten fitted score vectors such as `A4_22`. Each draw contains 795 positives and 15,200 sampled negatives on 38 days. Row numbers are local to that draw.

`rankings.npz` contains 50 descending permutations of zero-based row numbers. A key such as `A4_22_draw_11` identifies family A4, fit seed 22 and validation draw 11. Within tied groups the file preserves the input order for indexing. AP groups all equal scores at a single threshold, with positive weights equal to one. Daily AP groups scores within each day before averaging. The script also verifies all ten original pooled scores within 1e-12. For example, the following reads one ranking and its scores.

~~~python
import numpy as np
with np.load("analysis/outputs/rankings.npz", allow_pickle=False) as order:
    indices = order["A4_22_draw_11"]
with np.load("analysis/inputs/validation_11.npz", allow_pickle=False) as draw:
    scores = draw["A4_22"][indices]
    days = draw["idx"][indices]
    assert np.all(scores[:-1] >= scores[1:])
~~~

For each of the ten unordered draw pairs, exclude both matching fit seeds. Choose separately among the remaining three fits in each family, breaking ties by smaller seed. Two draws and two objectives per pair give 40 rows in `choices.csv`. Each row records both selected seeds, their settings, criterion values and test AP. Test scores enter only after selection. The AP gap is A4 minus A1. `switches.csv` compares objectives at a fixed draw and draws at a fixed objective. The fits and days recur across comparisons.

## Additional first-link metrics

`first_link_windows.csv` retains 3,010 window records for A1 and A4 across five seeds and five panels. The synthetic closure and null processes each have 18 scheduled days per seed. CollegeMsg, email and MathOverflow have 38, 160 and 67 cutoffs. MathOverflow uses 100 negatives per source and state. For each metric, the script averages finite observations within each seed and then averages the five seeds equally. It checks each mean and sample standard deviation against the original summary files. Synthetic ECE was unrecorded and remains blank. Recall and NDCG are evaluated on the actual candidate lists. The inputs contain no executable serialized estimators or node identifiers.
