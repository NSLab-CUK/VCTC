# Exact Conditional Moments of Two-Step Closure in Directed Temporal Graphs

Official research repository for Variance-Calibrated Temporal Closure (VCTC).

## 1. Overview

This repository contains the research code, experimental datasets, evaluation scripts, and experimental results associated with Variance-Calibrated Temporal Closure (VCTC), a graph-based method for dynamic link prediction in directed temporal networks.

VCTC evaluates temporal closure evidence using a conditional random reference that controls for mediator activity and interaction frequencies. The framework aims to improve the reliability of future link prediction by distinguishing additional temporal closure evidence from activity-driven effects.

## 2. Methodology

The proposed VCTC framework consists of the following components:

- Directed temporal graph representation.
- Temporal two-hop path construction.
- Temporal closure evidence measurement.
- Conditional random reference modeling.
- Conditional expectation and variance estimation.
- Variance-calibrated temporal closure scoring.
- Dynamic link prediction and performance evaluation.

The framework preserves mediator activity times and partner interaction counts when constructing the conditional reference, enabling the evaluation of temporal closure evidence beyond marginal activity patterns.

## 3. Repository Structure

```text
VCTC/
├── advanced_baselines/
│   ├── vctc.py
│   ├── advanced_baselines.py
│   ├── binned_reference.py
│   ├── scalable_features.py
│   ├── mechanism_analysis.py
│   ├── mechanism_suite.py
│   ├── combined_comparisons.py
│   ├── real_suite.py
│   ├── real_case_studies.py
│   ├── run_experiments.py
│   ├── finalize_experiments.py
│   ├── external/
│   └── test_*.py
├── experiments/
│   ├── core/
│   │   ├── data/
│   │   ├── vctc.py
│   │   ├── binned_reference.py
│   │   ├── scalable_features.py
│   │   ├── real_suite.py
│   │   ├── run_experiments.py
│   │   └── requirements-lock.txt
│   ├── results/
│   ├── archive_bins.py
│   ├── diagnostics.py
│   ├── plot_results.py
│   ├── prefix_study.py
│   └── summarize.py
├── .gitignore
└── README.md
```

The directory tree presents the main components of the repository. Additional experimental, evaluation, auditing, and visualization scripts are included.

## 4. Datasets

The experiments use three real-world temporal network datasets:

| Dataset | Network Type | Source |
|---|---|---|
| CollegeMsg | Online communication network | SNAP |
| Email-Eu-core-temporal | Email communication network | SNAP |
| MathOverflow | Online question-and-answer interaction network | SNAP |

The dataset files are located in:

```text
experiments/core/data/
```

Dataset source:

https://snap.stanford.edu/data/

The datasets remain subject to their original usage and distribution conditions.

## 5. Experimental Environment

The code has been tested in the following local environment:

| Component | Version |
|---|---|
| Python | 3.11.18 |
| NumPy | 2.3.5 |
| Pandas | 3.1.1 |
| NetworkX | 3.6.1 |
| SciPy | 1.17.1 |
| Scikit-learn | 1.9.1 |
| Matplotlib | 3.11.2 |
| Joblib | 1.6.0 |

The repository also includes a dependency specification file:

```text
experiments/core/requirements-lock.txt
```

The tested local environment and the versions recorded in the dependency specification file may differ.

## 6. Installation

Clone the repository and enter the project directory.

Create a dedicated Python environment:

```bash
conda create -n vctc python=3.11
conda activate vctc
```

Install the main dependencies:

```bash
python -m pip install numpy pandas networkx scipy scikit-learn matplotlib joblib
```

For additional dependency information, refer to:

```text
experiments/core/requirements-lock.txt
```

## 7. Running Experiments

The main experiment entry points are located in:

```text
advanced_baselines/run_experiments.py
experiments/core/run_experiments.py
```

The repository includes scripts for:

- Dynamic link prediction.
- Baseline model comparisons.
- Combined model comparisons.
- Mechanism analysis.
- Real-world network evaluation.
- Computational efficiency analysis.
- Experimental diagnostics.
- Result aggregation and visualization.

Before executing an experiment, review the corresponding script for its configuration, dataset paths, parameters, and execution requirements.

Some baseline comparisons require external implementations provided by their original authors.

## 8. Unit Testing

The repository contains 12 unit test modules covering the core method, baseline implementations, experimental protocols, and supporting analytical functions.

| Test Module | Status |
|---|---|
| test_vctc.py | Passed |
| test_advanced_baselines.py | Passed |
| test_experiments.py | Passed |
| test_protocol.py | Passed |
| test_mechanism.py | Passed |
| test_real_suite.py | Passed |
| test_combined_comparisons.py | Passed |
| test_finalize_experiments.py | Passed |
| test_repair_base3.py | Passed |
| test_study_reporting.py | Passed |
| test_topsequential.py | Passed |
| test_triad_approximation.py | Passed |

All 12 unit test modules passed when executed individually in the local VCTC environment.

To execute the complete unit test suite, run:

```bash
cd advanced_baselines
python -m unittest discover -s . -p "test_*.py" -v
```

Successful unit testing verifies the tested software components and does not, by itself, constitute a complete reproduction of all reported experimental results.

## 9. Experimental Results

Experimental outputs are available in:

```text
experiments/results/
```

The repository contains experimental results and supporting scripts for:

- Link prediction performance evaluation.
- Baseline comparisons.
- Mechanism analysis.
- Real-world network analysis.
- Computational efficiency evaluation.
- Statistical analysis and visualization.

The accompanying manuscript and supplementary materials provide the detailed experimental settings, evaluation results, and interpretations.

## 10. Reproducibility

This repository is organized to support the reproducibility and verification of the research.

The provided materials include:

- Core VCTC implementation.
- Baseline model implementations.
- Experimental datasets and source information.
- Experimental evaluation scripts.
- Statistical analysis scripts.
- Visualization scripts.
- Dependency information.
- Unit tests.
- Experimental outputs.

For reproducibility, users should follow the experimental settings described in the manuscript and supplementary materials, including dataset preprocessing, temporal splitting, evaluation protocols, model parameters, and random seeds where applicable.

## 11. Citation

This repository accompanies the research manuscript introducing Variance-Calibrated Temporal Closure (VCTC) for dynamic link prediction.

The formal citation, publication information, and DOI will be added upon publication.

## 12. License and Acknowledgments

The licensing terms for the original research code will be specified by the authors and the research laboratory.

Third-party implementations and datasets remain subject to their respective licenses and usage conditions.

The authors acknowledge the original dataset providers and baseline model developers for making their research resources available.