
import os
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split, StratifiedKFold

N_FOLDS = 5


def load_clean_train(cfg):
    d = cfg["data"]

    df = pd.read_csv(os.path.join(d["root"], d["train_csv"]))

    # removed_ids.csv is stored in the repository's data/splits folder
    removed_path = os.path.join(d["splits_dir"], "removed_ids.csv")

    if os.path.exists(removed_path):
        removed = pd.read_csv(removed_path)["id"].astype(str).str.strip()
        df["id"] = df["id"].astype(str).str.strip()
        df = df[~df["id"].isin(removed)]

    print(f"Cleaned dataset: {len(df)} images")
    return df.reset_index(drop=True)


def make_split(cfg):
    d = cfg["data"]
    splits_dir = d["splits_dir"]

    df = load_clean_train(cfg)

    train_df, val_df = train_test_split(
        df,
        test_size=d["val_fraction"],
        stratify=df["label"],
        random_state=d["seed"],
    )

    os.makedirs(splits_dir, exist_ok=True)
    train_df.to_csv(os.path.join(splits_dir, "train_split.csv"), index=False)
    val_df.to_csv(os.path.join(splits_dir, "val_split.csv"), index=False)

    print(f"train: {len(train_df)}  val: {len(val_df)}")


def make_folds(cfg):
    d = cfg["data"]
    splits_dir = d["splits_dir"]

    df = load_clean_train(cfg)

    df["fold"] = -1

    skf = StratifiedKFold(
        n_splits=N_FOLDS,
        shuffle=True,
        random_state=d["seed"],
    )

    for k, (_, val_idx) in enumerate(skf.split(df, df["label"])):
        df.loc[val_idx, "fold"] = k

    os.makedirs(splits_dir, exist_ok=True)
    df.to_csv(os.path.join(splits_dir, "folds.csv"), index=False)

    print("images per fold:", df["fold"].value_counts().sort_index().tolist())


if __name__ == "__main__":
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)

    make_split(cfg)
    make_folds(cfg)
