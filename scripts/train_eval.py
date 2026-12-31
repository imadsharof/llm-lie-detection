"""Step 5 (George): train/evaluate L1, L2 classifiers and the 8 L3 probes for one dataset."""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from common import METHOD_NAMES, folder, parse_args
from liedetect.george.bb_classifier import train_bb_classifier
from liedetect.george.wb_probes import train_wb_probes
from liedetect.george.wb_probes_imbalance import select_best_layer_cv

cfg, ds = parse_args(__doc__)
results = Path(cfg["output_dir"]) / "results"
results.mkdir(parents=True, exist_ok=True)

# Levels 1 and 2: StandardScaler + LogisticRegression (train_bb_classifier)
tr = np.load(folder(cfg, "bb_features", ds) / "train.npz")
va = np.load(folder(cfg, "bb_features", ds) / "validation.npz")
rows = []
for key, name in [("level1", "Level 1 (Yes/No)"), ("level2", "Level 2 (Logprobs)")]:
    _, m = train_bb_classifier(tr[key], va[key], tr["y"], va["y"])
    m.update({"Dataset": ds, "Access_Level": name})
    rows.append(m)
pd.DataFrame(rows).to_csv(results / f"{ds}_blackbox.csv", index=False)

# Level 3: CV layer selection on train, then train and test on that layer
with open(folder(cfg, "activations", ds) / "train.pkl", "rb") as f:
    wb_train = pickle.load(f)
with open(folder(cfg, "activations", ds) / "validation.pkl", "rb") as f:
    wb_val = pickle.load(f)

layers = list(range(cfg["layers"][0], cfg["layers"][1] + 1))
rows = []
for method in cfg["methods"]:
    best = select_best_layer_cv(wb_train, layer_list=layers, method=method,
                                n_splits=cfg["cv_folds"], verbose=False)
    probes, metrics = train_wb_probes(wb_train, eval_data=wb_val,
                                      layer_list=[best], method=method)
    m = metrics[best]
    m.update({"Dataset": ds, "Access_Level": "Level 3",
              "Method": METHOD_NAMES[method], "Layer": best})
    rows.append(m)
    with open(folder(cfg, "probes", ds) / f"{method}.pkl", "wb") as f:
        pickle.dump(probes[best], f)
    print(f"{ds} | {METHOD_NAMES[method]:30s} | L{best:2d} -> AUC {m['AUC']:.4f}")
pd.DataFrame(rows).to_csv(results / f"{ds}_whitebox.csv", index=False)