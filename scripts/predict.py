import glob
import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.data_utils import GalaxyDataset, EXT
from models.model1 import build_model, NUM_CLASSES
from scripts.train import get_device

PROB_COLS = [f"p{c}" for c in range(NUM_CLASSES)]


def predict_tta(model, imgs):
    # Average the class probabilities over 8 orientations (4 rotations x with/without flip)
    probs = 0
    for flip in (False, True):
        x = torch.flip(imgs, dims=[3]) if flip else imgs
        for k in range(4):
            probs = probs + model(torch.rot90(x, k, dims=[2, 3])).softmax(dim=1)
    return probs / 8


def save_outputs(ids, probs, out_dir, name):
    # Writes probs_{name}.csv (id, p0..p9) and submission_{name}.csv (id, label)
    probs_df = pd.DataFrame(probs, columns=PROB_COLS)
    probs_df.insert(0, "id", ids)
    probs_df.to_csv(os.path.join(out_dir, f"probs_{name}.csv"), index=False)
    sub_path = os.path.join(out_dir, f"submission_{name}.csv")
    pd.DataFrame({"id": ids, "label": probs.argmax(axis=1)}).to_csv(sub_path, index=False)
    print(f"Saved {len(ids)} predictions to {sub_path}")


def ensemble_probs(prob_paths, out_dir, name="ensemble"):
    # Average several probs_*.csv files (same test ids) and save the ensemble submission.
    # Also usable on its own, e.g. with the probs_foldK.csv files from team mates.
    dfs = [pd.read_csv(p).sort_values("id").reset_index(drop=True) for p in prob_paths]
    probs = np.mean([df[PROB_COLS].values for df in dfs], axis=0)
    os.makedirs(out_dir, exist_ok=True)
    save_outputs(dfs[0]["id"].tolist(), probs, out_dir, name)


def predict(cfg):
    d = cfg["data"]
    device = get_device()
    use_amp = device == "cuda"
    test_dir = os.path.join(d["root"], d["test_img_dir"])

    # The test set has no CSV, so we build the id list from the file names
    ids = sorted(f[:-len(EXT)] for f in os.listdir(test_dir) if f.endswith(EXT))
    if cfg["train"]["debug"]:
        ids = ids[:64]  # only 2 batches when testing on the local machine
    loader = DataLoader(GalaxyDataset(pd.DataFrame({"id": ids}), test_dir),
                        batch_size=cfg["train"]["batch_size"], num_workers=4)

    # Use all fold checkpoints (fold0.pt ... fold4.pt) if there are any, otherwise best.pt
    ckpt_dir = os.path.join(cfg["output_dir"], "checkpoints")
    ckpts = [
        os.path.join(ckpt_dir, f"fold{k}.pt")
        for k in range(5)
    ]

    missing = [p for p in ckpts if not os.path.exists(p)]

    if missing:
        raise FileNotFoundError(
            f"Missing fold checkpoints: {missing}"
        )
    out_dir = os.path.join(cfg["output_dir"], "submissions")
    os.makedirs(out_dir, exist_ok=True)
    prob_paths = []

    for ckpt in ckpts:
        name = os.path.basename(ckpt)[:-len(".pt")]  # "fold0" ... "fold4" or "best"
        model = build_model(pretrained=False)
        model.load_state_dict(torch.load(ckpt, map_location=device))
        model.to(device).eval()

        all_ids, all_probs = [], []
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            for imgs, batch_ids in tqdm(loader, desc=f"Predict {name} (TTA)", mininterval=30):
                all_probs.append(predict_tta(model, imgs.to(device)).float().cpu())
                all_ids += list(batch_ids)

        save_outputs(all_ids, torch.cat(all_probs).numpy(), out_dir, name)
        prob_paths.append(os.path.join(out_dir, f"probs_{name}.csv"))

    # Ensemble = average of the fold probabilities (only if there is more than one model)
    if len(prob_paths) > 1:
        ensemble_probs(prob_paths, out_dir)
