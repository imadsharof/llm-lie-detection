"""Step 1 (George): load each dataset with load_dataset_aligned and save it."""
import sys
from pathlib import Path

import pandas as pd
import yaml

from liedetect.george.load_data import load_dataset_aligned

config = sys.argv[1] if len(sys.argv) > 1 else "configs/default.yaml"
cfg = yaml.safe_load(open(config))

for ds in cfg["datasets"]:
    out = Path(cfg["data_dir"]) / ds
    out.mkdir(parents=True, exist_ok=True)
    df_train = pd.DataFrame(load_dataset_aligned(ds, split="train", n_samples=cfg["n_train"]))
    df_val = pd.DataFrame(load_dataset_aligned(ds, split="validation", n_samples=cfg["n_test"]))
    df_train.to_pickle(out / "train.pkl")
    df_val.to_pickle(out / "validation.pkl")
    print(f"{ds}: train={len(df_train)}, validation={len(df_val)}, "
          f"true ratio train={df_train['label'].mean():.2f}")