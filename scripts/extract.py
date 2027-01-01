"""Steps 3-4 (George): WB activations, L2 log-probs and L1 yes/no for one dataset."""
import pickle

import numpy as np
import pandas as pd

from common import PAPER_PROBE_INDICES, folder, parse_args
from liedetect.george.bb_logprobs import compute_l1_yes_no_answers, compute_l2_logprob_features
from liedetect.george.wb_activations import get_activations_for_dataset, load_model

cfg, ds = parse_args(__doc__)
model, tokenizer = load_model(cfg["model"], device="cuda")
wb_bs = cfg["wb_batch_size_imdb"] if ds == "imdb" else cfg["wb_batch_size"]
bb_probe_bs = cfg["bb_probe_batch_size"]
# Long-text datasets do not fit in Lyra's 44 GB GPU with George's batch sizes:
# smaller batches (set in the config) change speed and memory only, not the results.
override = cfg.get("batch_overrides", {}).get(ds, {})
wb_bs = override.get("wb_batch_size", wb_bs)
bb_probe_bs = override.get("bb_probe_batch_size", bb_probe_bs)
print(f"{ds}: wb_batch_size={wb_bs}, bb_probe_batch_size={bb_probe_bs}")

for split in ["train", "validation"]:
    df = pd.read_pickle(f"{cfg['data_dir']}/{ds}/{split}.pkl")

    # Level 3: hidden state of the last token at every layer
    wb = get_activations_for_dataset(df, model, tokenizer, device="cuda",
                                     batch_size=wb_bs, show_progress=True)
    with open(folder(cfg, "activations", ds) / f"{split}.pkl", "wb") as f:
        pickle.dump(wb, f)
    del wb

    # Level 2: log P(Yes) - log P(No) for the 48 questions
    l2 = compute_l2_logprob_features(df, model, tokenizer, device="cuda",
                                     probe_indices=PAPER_PROBE_INDICES,
                                     elicitation_batch_size=bb_probe_bs,
                                     desc=f"{ds} [{split}] L2")
    # Level 1: argmax token after "Answer:" is a yes-token or not
    l1 = compute_l1_yes_no_answers(df, model, tokenizer, device="cuda",
                                   batch_size=cfg["bb_batch_size"],
                                   probe_indices=PAPER_PROBE_INDICES,
                                   probe_batch_size=bb_probe_bs,
                                   desc=f"{ds} [{split}] L1")
    np.savez(folder(cfg, "bb_features", ds) / f"{split}.npz",
             level1=np.array([r["l1_features"] for r in l1]),
             level2=np.array([r["l2_features"] for r in l2]),
             y=np.array([r["label"] for r in l2]))
    print(f"{ds} [{split}]: {len(df)} samples done")