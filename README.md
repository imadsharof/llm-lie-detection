# Benchmarking Lie Detection Algorithms for LLMs

Master thesis — ULB / EPB, supervised by Prof. Dimitrios Sacharidis.

Step 1: exact reproduction of George Vasile's access-level experiment
(https://github.com/GeorgeVasile04/llm_lie_detection_black_vs_white_box,
notebook `Access_Level_Performance_Experiment.ipynb`) as scripts for the CÉCI cluster Lyra.

## Layout
- `src/liedetect/george/`      George's original code, unchanged except for import paths
- `src/liedetect/data/repeng/` George's dataset loaders (repeng), unchanged except for import paths
- `configs/default.yaml`       George's settings (model, 15 datasets, sizes, layers, methods)
- `scripts/`                   the notebook steps: prepare_data -> extract -> train_eval -> make_report
- `jobs/`                      Slurm jobs (one array task per dataset)

## Setup
python -m venv .venv && source .venv/bin/activate
pip install -e .
