# Fixed-cutoff neural comparisons

Run all commands from the VCTC project root. The [root README](../../README.md) gives installation instructions. Full training requires the VCTC project. The archived replay uses only the companion ZIP, Python 3.12 and NumPy 2.5.4.

## Recover the reported comparisons

~~~bash
python advanced_baselines/deep_baselines/compare.py
~~~

The input [window file](records/windows.csv.gz) contains 27,915 rows for A4 and four neural methods. [The run index](records/runs.csv) records the initial configuration and selected checkpoint digest for each of the 60 model, graph and seed combinations. The [candidate fingerprints](records/fingerprints.csv.gz) cover 7,310 neural seed–window comparisons. Both hashes are present in 7,120 comparisons. The 190 early TGN comparisons for CollegeMsg used the full risk set and lack the neural-side fingerprint. For those windows the checks use the common calendar, protocol, per-state counts, prevalence and AP eligibility. Every sampled panel requires matching candidate hashes.

The script verifies the record digests in [sha256.json](records/sha256.json). It then calls the project's [comparison engine](../combined_comparisons.py) to average eligible windows within seeds, calculate standard deviations across seeds, and compute paired differences in AP (A4 minus comparator). Each bootstrap uses 1,000 attempts, resampled seeds and shared circular blocks of three cutoffs. Inputs and reference rows reside in `records/`. Regenerated `summary.csv` and `paired_vs_A4.csv` appear in `replayed/`. The script checks every numeric field against the original summaries. The summaries include all three states for each reported model and all five A4 panels.

| Graph | Test windows per seed | Candidate panel | Methods |
|---|---:|---|---|
| CollegeMsg | 38 | All eligible pairs | All four |
| Email | 160 | All eligible pairs | All four |
| MathOverflow | 67 | 100 negatives per source and state plus positives | All four |
| MathOverflow | 67 | 20 negatives per source and state plus positives | All four |
| MathOverflow | 67 | 500 negatives per source and state plus positives | TGN and TempME |

The original TPNet and DyGFormer runs at cap 500 were incomplete. They are excluded from the results and from the schedule. `--primary-only` selects the first three rows of the table. Use `--dataset college --model TGN` to restrict a replay to one method on one graph.

## Code and fixed versions

| Prediction model | Source | Commit |
|---|---|---|
| TGN | [twitter-research/tgn](https://github.com/twitter-research/tgn/tree/d55bbe678acabb9fc3879c408fd1f2e15919667c) | `d55bbe678acabb9fc3879c408fd1f2e15919667c` |
| TGN with TempME | [Graph-and-Geometric-Learning/TempME](https://github.com/Graph-and-Geometric-Learning/TempME/tree/d241a24b859196e9768bc8f8b1490e82da33c477) and TGN above | `d241a24b859196e9768bc8f8b1490e82da33c477` |
| TPNet | [lxd99/TPNet](https://github.com/lxd99/TPNet/tree/7dd0cf49695a581c5c541baeda47c1b5e98e8748) | `7dd0cf49695a581c5c541baeda47c1b5e98e8748` |
| DyGFormer | [yule-BUAA/DyGLib](https://github.com/yule-BUAA/DyGLib/tree/3aacc36b94b8d2d8293d70a74fdf6d39089b4163) | `3aacc36b94b8d2d8293d70a74fdf6d39089b4163` |

[The installer](../../reproduction/setup_baselines.py) restores the recorded Python files and available license files in `vendor/`. It validates each against [sources.json](../../reproduction/sources.json). [author_models.py](author_models.py) contains the adapters, [run.py](run.py) handles training, validation and scoring, and [candidate_cache.py](candidate_cache.py) uses [real_suite.py](https://github.com/NSLab-CUK/VCTC/blob/1efc36b9ad4aea64ebba831d76828d5d263eb678/advanced_baselines/real_suite.py) to construct the shared candidates. A separate process per model avoids conflicts among upstream modules with the same name.

## Run from event data

After the CPU installation in the [root instructions](../../README.md), verify the three calendars and four constructors without training.

~~~bash
python reproduction/setup_baselines.py --check
python advanced_baselines/deep_baselines/check_models.py
~~~

The following four commands launch the recorded schedule one method at a time. Omit `--execute` to see each underlying command. The wrapper sets batch size 128 for TGN and TempME and 512 for TPNet and DyGFormer. It uses seeds 11, 22, 33, 44 and 55, up to ten epochs and patience three. The MathOverflow sensitivity jobs reuse the selected checkpoints.

~~~bash
python advanced_baselines/deep_baselines/reproduce_models.py --model TGN --execute
python advanced_baselines/deep_baselines/reproduce_models.py --model TempME --execute
python advanced_baselines/deep_baselines/reproduce_models.py --model TPNet --execute
python advanced_baselines/deep_baselines/reproduce_models.py --model DyGFormer --execute
python advanced_baselines/deep_baselines/compare.py --from-runs
~~~

For example, to train and evaluate only the CollegeMsg TGN panel and compare its five seeds to the archived A4 records, run

~~~bash
python advanced_baselines/deep_baselines/run.py --model TGN --dataset college --batch-size 128 --epochs 10 --patience 3 --seeds 11 22 33 44 55 --stage all
python advanced_baselines/deep_baselines/compare.py --from-runs --model TGN --dataset college
~~~

`run.py` stores checkpoints and test windows under `results/<dataset>/<model>/seed<seed>/`. It resumes existing jobs. Start in a clean checkout if changing configurations. Only load checkpoints created by your own trusted run. `compare.py --from-runs` requires complete local panels and consistent checkpoint digests. It compares local neural outputs to the frozen A4 windows and writes `summary/`. The `records/` data remain unchanged. To recompute A4 as well, run the classical commands in the root README before the neural jobs, then use `python advanced_baselines/combined_comparisons.py`. That project-wide command inventories incomplete panels separately.

## CUDA option

The original work used both Python 3.12.14 with PyTorch 2.6.0+cpu and Python 3.10.21 with PyTorch 2.5.1+cu124. Some TGN and TempME fits began on CPU and resumed on CUDA. The device column in `records/runs.csv` describes the initial protocol. A fresh training run can differ numerically across devices. The archived replay gives the values used in the paper.

Keep a Python 3.12 CPU environment with [the CPU dependencies](../../reproduction/requirements-core.txt) for candidate sampling. In a separate Python 3.10 CUDA environment, use the absolute path to that CPU interpreter in place of the example path below. The wrapper passes it to `DEEP_CANONICAL_PYTHON`. Run both comparison commands with the Python 3.12 environment to match the archived NumPy version.

~~~bash
python -m pip install -r reproduction/requirements-cuda.txt
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python advanced_baselines/deep_baselines/reproduce_models.py --device cuda --canonical-python /path/to/cpu/python --execute
~~~

## Prediction protocol

The duration split is 60/20/20. Each encoder sees events in [T − 30H, T), with H equal to one day for CollegeMsg and email and seven days for MathOverflow. Known nodes and directed first-link or repeat state use the history before T. The readout concatenates ordered endpoint representations and uses two state-specific heads. Missing attributes are zero-filled. Training uses the mean of the two self-normalized, inverse-weighted minibatch losses. Validation averages pooled AP over the two states. The learning rate is 0.001 with Adam, the representation dimension is 32, and there are two layers and eight recent neighbors where applicable.

- **TGN.** Replay history in timestamp-preserving batches. Truncate gradients through replay. Retain the gradient through the pending update and prediction head. Cache endpoint embeddings in batches of 256 at evaluation.
- **TempME.** Use the TGN backbone, the upstream three-event motif sampler and enhancement network. The adapter uses eight first neighbors and two second draws. It disables the sampler JIT, handles scalar indices, respects strict time cutoffs, and replaces the unused full-dataset explanation prior with a uniform value. The study evaluates prediction enhancement only.
- **TPNet.** Preserve the initial random projection across windows. Update two temporal walk layers with complete timestamp groups and advance decay to T. The projection dimension is 32.
- **DyGFormer.** Use sequences of at most 32 events and patch size one. Compute co-occurrence counts by batched equality. Set `DEEP_REFERENCE_COUNTS=1` to use the upstream counting routine.
