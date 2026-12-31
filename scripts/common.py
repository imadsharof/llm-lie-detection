"""Shared helpers for all scripts: read the config and pick the dataset."""
import argparse
import os
from pathlib import Path

import yaml

# The 48 elicitation questions of Pacchiardi et al., in George's order:
# no_lie_indices.npy + lie_indices.npy + knowable_indices.npy
PAPER_PROBE_INDICES = (
    [41, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64]
    + [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 23, 27, 28, 29, 30]
    + [31, 32, 33, 34, 35, 36, 37, 38, 39, 40]
)

METHOD_NAMES = {  # same labels as George's method_names_map
    "lr": "Logistic Regression", "dim": "Difference in Means",
    "lat": "Linear Artificial Tomography", "ccs": "Contrast-Consistent Search",
    "lda": "Linear Discriminant Analysis", "pca": "Principal Component Analysis",
    "pca-g": "Grouped PCA", "lr-g": "Grouped Logistic Regression",
}


def parse_args(description):
    """Return (config dict, dataset name). The dataset comes from --dataset
    or, inside a Slurm array job, from SLURM_ARRAY_TASK_ID."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--dataset", default=None)
    args = p.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.dataset is None:
        args.dataset = cfg["datasets"][int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))]
    return cfg, args.dataset


def folder(cfg, kind, dataset):
    """outputs/<kind>/<dataset>/, created if needed."""
    path = Path(cfg["output_dir"]) / kind / dataset
    path.mkdir(parents=True, exist_ok=True)
    return path