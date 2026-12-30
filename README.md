# Exact Conditional Moments of Two-Step Closure in Directed Temporal Graphs

Variance-Calibrated Temporal Closure (VCTC) measures directed two-step closure relative to a conditional reference that preserves mediator activity times and partner counts. The paper derives the conditional mean and variance and evaluates how centering, scaling and support shrinkage affect link rankings.

## Reproduce the article tables

The companion archive is available for download at [**VCTC-reproduction.zip**](https://github.com/NSLab-CUK/VCTC/releases/download/v1.0.0/VCTC-reproduction.zip). It uses the same paths as this repository. All commands below start in the project root or the extracted archive root. The scripts for the two replays work offline once NumPy is installed. Neither replay requires training.

| Material | Exact location |
|---|---|
| Table 10, both panels, and Tables S26–S28 | [Instructions](analysis/README.md) · [script](analysis/reproduce.py) · [inputs](analysis/inputs/) · [results](analysis/outputs/) · [LaTeX](analysis/outputs/tex/) |
| 50 rankings, 40 pairs of selected fits | [Rank permutations](analysis/outputs/rankings.npz) · [pooled and daily AP](analysis/outputs/validation_scores.csv) · [selections](analysis/outputs/choices.csv) |
| Four neural comparisons | [Protocol and commands](advanced_baselines/deep_baselines/README.md) · [adapters](advanced_baselines/deep_baselines/author_models.py) · [window records](advanced_baselines/deep_baselines/records/) |
| External code | [Version and SHA-256 manifest](reproduction/sources.json) · [setup script](reproduction/setup_baselines.py) |

Use Python 3.12 and the recorded NumPy version.

~~~bash
python -m pip install -r analysis/requirements.txt
python analysis/reproduce.py
python advanced_baselines/deep_baselines/compare.py
~~~

The first replay verifies 21 input files and checks all five table fragments against the manuscript. The second uses the original [comparison code](advanced_baselines/combined_comparisons.py) to recompute 69 summary rows and 54 paired AP contrasts for 18 complete comparisons. Its results appear in `advanced_baselines/deep_baselines/replayed/`. The archived results remain in `records/`.

## Install the baseline implementations

These steps require the full [VCTC project](https://github.com/NSLab-CUK/VCTC). If you received only the ZIP, extract its contents at the project root so that `analysis/` and `advanced_baselines/` sit beside `experiments/`. The replay commands above need no merge.

Create a fresh Python 3.12 environment. For the classical tests, run the following commands from the project root. The setup checks the three SNAP data files under `experiments/core/data/` and stages verified copies in `advanced_baselines/data/`. It downloads the two upstream files at the exact commits below, verifies SHA-256 digests and leaves an existing file untouched if its digest differs.

~~~bash
python -m pip install -r reproduction/requirements-core.txt
python reproduction/setup_baselines.py --classical-only
python reproduction/setup_baselines.py --classical-only --check
cd advanced_baselines
python -m unittest -v test_advanced_baselines test_topsequential
cd ..
~~~

| Source | Pinned Git revision | Installed path |
|---|---|---|
| [Base3](https://github.com/ekmpa/Base3/blob/f3b0d95efd844a4494c49893125f472633394598/Base3.py) | `f3b0d95efd844a4494c49893125f472633394598` | `advanced_baselines/external/Base3/Base3.py` |
| [Sequential Link Prediction](https://github.com/hexie1995/Sequential-Link-Prediction/blob/ef085886e247b001ec4a49ef0f3c829999dc3e0e/TOLP.py) | `ef085886e247b001ec4a49ef0f3c829999dc3e0e` | `advanced_baselines/external/Sequential-Link-Prediction/TOLP.py` |

The two files provide the original implementations for the component and feature checks. The [Base3 policy audit](advanced_baselines/base3_topk_audit.json) supplies the version-2 top-1,000 checks for all 265 test cutoffs used by the CPU evaluation. The study uses [Base3Frozen](https://github.com/NSLab-CUK/VCTC/blob/1efc36b9ad4aea64ebba831d76828d5d263eb678/advanced_baselines/advanced_baselines.py) and the [41-feature Top-Sequential adaptation](https://github.com/NSLab-CUK/VCTC/blob/1efc36b9ad4aea64ebba831d76828d5d263eb678/advanced_baselines/topsequential_adapter.py). For a full classical run, first prepare and evaluate the shared CPU panels, then evaluate Top-Sequential on the primary candidates.

~~~bash
python advanced_baselines/real_suite.py --dataset college --stage all
python advanced_baselines/real_suite.py --dataset email --stage all
python advanced_baselines/real_suite.py --dataset mathoverflow --stage all
python advanced_baselines/run_topsequential.py --datasets college email mathoverflow --math-negatives 100
~~~

## Run TGN, TempME, TPNet and DyGFormer

See the [neural protocol](advanced_baselines/deep_baselines/README.md) for the four source commits, original device settings, a two-environment CUDA option and individual commands. In a separate Python 3.12 environment the CPU setup is

~~~bash
python -m pip install -r reproduction/requirements-neural.txt
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python reproduction/setup_baselines.py
python reproduction/setup_baselines.py --check
python advanced_baselines/deep_baselines/check_models.py
python advanced_baselines/deep_baselines/reproduce_models.py
~~~

The last command prints the 18 jobs. The following commands train the primary models, evaluate the reported sensitivity settings from their selected checkpoints and compare the local results against the archived A4 records. These jobs can take substantial time and disk space.

~~~bash
python advanced_baselines/deep_baselines/reproduce_models.py --execute
python advanced_baselines/deep_baselines/compare.py --from-runs
~~~

For offline setup, download each exact URL in [sources.json](reproduction/sources.json) once and store it under its `cache` name. Supply `Base3.py`, `TOLP.py`, `TGN.zip`, `TempME.zip`, `TPNet.zip` and `DyGLib.zip` in a single folder. The following example assumes the folder is named `cache`.

~~~bash
python reproduction/setup_baselines.py --offline --cache cache
python reproduction/setup_baselines.py --check
~~~

## Data and other project files

The three event streams come from [SNAP](https://snap.stanford.edu/data/). The source files are `CollegeMsg.txt.gz`, `email-Eu-core-temporal.txt.gz` and `sx-mathoverflow-a2q.txt.gz`. The data and all upstream code remain subject to their original terms. The setup script records the required source locations in the manifest and downloads the selected implementations from their authors.

- `advanced_baselines/` contains the prediction methods, common calendar, candidate generation, evaluation and test modules.
- `experiments/core/` holds the core implementation and event files. `experiments/results/` contains the project’s earlier outputs.
- `analysis/` contains the input records, table generators, original reference fragments and regenerated results.
- `reproduction/` contains the pinned environments and installation utilities. The command for the full project test suite is `python -m unittest discover -s advanced_baselines -p "test_*.py" -v` after setup.

The manuscript title above identifies the work for citation. The authors and the laboratory will specify licensing terms for the original project code.
