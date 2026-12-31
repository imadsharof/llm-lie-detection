"""Step 6 (George): gather all datasets into level1/2/3 tables and a compact comparison."""
import glob
from pathlib import Path

import pandas as pd
import yaml

cfg = yaml.safe_load(open("configs/default.yaml"))
res = Path(cfg["output_dir"]) / "results"

bb = pd.concat([pd.read_csv(f) for f in glob.glob(str(res / "*_blackbox.csv"))], ignore_index=True)
l3 = pd.concat([pd.read_csv(f) for f in glob.glob(str(res / "*_whitebox.csv"))], ignore_index=True)
l1 = bb[bb["Access_Level"].str.startswith("Level 1")]
l2 = bb[bb["Access_Level"].str.startswith("Level 2")]
l1.to_csv(res / "level1_results.csv", index=False)
l2.to_csv(res / "level2_results.csv", index=False)
l3.to_csv(res / "level3_results.csv", index=False)

# Compact table: L1, L2 and best L3 AUC per dataset (George's COMPACT COMPARISON)
compact = pd.DataFrame({
    "L1": l1.set_index("Dataset")["AUC"],
    "L2": l2.set_index("Dataset")["AUC"],
    "L3 best": l3.groupby("Dataset")["AUC"].max(),
})
compact.loc["Mean"] = compact.mean()
compact.round(3).to_csv(res / "compact_comparison.csv")
print(compact.round(3))
print("\nL3 method ranking (mean AUC):")
print(l3.groupby("Method")["AUC"].mean().sort_values(ascending=False).round(3))