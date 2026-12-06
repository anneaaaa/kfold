
import os
import gc
import pandas as pd
import torch
import torch.nn as nn

from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.data_utils import GalaxyDataset
from utils.metrics import macro_f1, weighted_f1, report
from scripts.eval import evaluate
from models.model1 import build_model, param_groups, NUM_CLASSES

N_FOLDS = 5
EMA_DECAY = 0.998


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_split(cfg, fold):
    # Load all five stratified folds
    d = cfg["data"]
    splits_dir = os.path.join(d["root"], d["splits_dir"])

    folds = pd.read_csv(os.path.join(splits_dir, "folds.csv"))

    # Four folds for training, one for validation
    train_df = folds[folds["fold"] != fold].copy()
    val_df = folds[folds["fold"] == fold].copy()

    # Remove the fold column: GalaxyDataset only needs id and label
    train_df = train_df.drop(columns=["fold"]).reset_index(drop=True)
    val_df = val_df.drop(columns=["fold"]).reset_index(drop=True)

    return train_df, val_df, f"fold{fold}.pt"


def train_fold(cfg, fold):
    d, t = cfg["data"], cfg["train"]

    device = get_device()
    use_amp = device == "cuda"

    img_dir = os.path.join(d["root"], d["train_img_dir"])

    train_df, val_df, ckpt_name = load_split(cfg, fold)

    print("\n" + "=" * 50)
    print(f"FOLD {fold + 1}/{N_FOLDS}")
    print(f"Training images: {len(train_df)}")
    print(f"Validation images: {len(val_df)}")
    print("=" * 50)

    # Class weights computed only from this fold's training data
    counts = torch.bincount(
        torch.tensor(train_df["label"].values),
        minlength=NUM_CLASSES
    ).clamp(min=1)

    class_weights = (
        len(train_df) / (NUM_CLASSES * counts)
    ).sqrt().float().to(device)

    epochs = t["epochs"]

    if t["debug"]:
        train_df = train_df.sample(
            min(64, len(train_df)), random_state=d["seed"]
        )
        val_df = val_df.sample(
            min(32, len(val_df)), random_state=d["seed"]
        )
        epochs = t["debug_epochs"]

    train_loader = DataLoader(
        GalaxyDataset(train_df, img_dir, train=True),
        batch_size=t["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=use_amp
    )

    val_loader = DataLoader(
        GalaxyDataset(val_df, img_dir, train=False),
        batch_size=t["batch_size"],
        shuffle=False,
        num_workers=4,
        pin_memory=use_amp
    )

    model = build_model().to(device)

    # Exponential Moving Average
    ema_decay = t.get("ema_decay", EMA_DECAY)
    ema = AveragedModel(
        model,
        multi_avg_fn=get_ema_multi_avg_fn(ema_decay),
        use_buffers=True
    )

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=t["label_smoothing"]
    )

    optimizer = torch.optim.AdamW(
        param_groups(
            model,
            t["head_lr"],
            t["backbone_lr"],
            t["layer_decay"],
            t["weight_decay"]
        )
    )

    # Warmup followed by cosine learning-rate decay
    warmup_epochs = min(
        t["warmup_epochs"],
        max(epochs - 1, 1)
    )

    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        total_iters=warmup_epochs
    )

    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(epochs - warmup_epochs, 1)
    )

    scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        [warmup, cosine],
        milestones=[warmup_epochs]
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=use_amp
    )

    ckpt_dir = os.path.join(cfg["output_dir"], "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    best_macro_f1 = -1.0
    best_weighted_f1 = 0.0
    best_true, best_pred = None, None

    for epoch in range(1, epochs + 1):

        # ---------------- TRAIN ----------------
        model.train()
        total_loss = 0.0

        for imgs, labels in tqdm(
            train_loader,
            desc=f"Fold {fold} | Epoch {epoch}/{epochs}",
            mininterval=30
        ):
            imgs = imgs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp
            ):
                loss = criterion(model(imgs), labels)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            scaler.step(optimizer)
            scaler.update()

            # Update EMA after every optimizer step
            ema.update_parameters(model)

            total_loss += loss.item()

        scheduler.step()

        # ---------------- VALIDATION ----------------
        y_true, raw_pred = evaluate(model, val_loader, device)
        _, ema_pred = evaluate(ema.module, val_loader, device)

        raw_macro = macro_f1(y_true, raw_pred)
        ema_macro = macro_f1(y_true, ema_pred)

        raw_weighted = weighted_f1(y_true, raw_pred)
        ema_weighted = weighted_f1(y_true, ema_pred)

        print(
            f"Epoch {epoch}/{epochs} | "
            f"Loss: {total_loss / len(train_loader):.4f} | "
            f"Raw Macro F1: {raw_macro:.4f} | "
            f"EMA Macro F1: {ema_macro:.4f} | "
            f"Raw Weighted F1: {raw_weighted:.4f} | "
            f"EMA Weighted F1: {ema_weighted:.4f}"
        )

        # Select raw or EMA using MACRO F1
        if raw_macro >= ema_macro:
            current_macro = raw_macro
            current_weighted = raw_weighted
            current_pred = raw_pred
            source = model
            source_name = "raw"
        else:
            current_macro = ema_macro
            current_weighted = ema_weighted
            current_pred = ema_pred
            source = ema.module
            source_name = "EMA"

        # Save the best checkpoint for this fold
        if current_macro > best_macro_f1:
            best_macro_f1 = current_macro
            best_weighted_f1 = current_weighted
            best_true = y_true
            best_pred = current_pred

            torch.save(
                source.state_dict(),
                os.path.join(ckpt_dir, ckpt_name)
            )

            print(
                f"  Saved {ckpt_name} ({source_name}) "
                f"| Macro F1: {best_macro_f1:.4f}"
            )

    print(f"\nFold {fold} finished.")
    print(f"Best Macro F1: {best_macro_f1:.4f}")
    print(f"Weighted F1 at best checkpoint: {best_weighted_f1:.4f}")
    report(best_true, best_pred)

    del model, ema, optimizer, train_loader, val_loader
    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return best_macro_f1


def train(cfg):
    fold_scores = []

    for fold in range(N_FOLDS):
        score = train_fold(cfg, fold)
        fold_scores.append(score)

    print("\n" + "=" * 50)
    print("CROSS-VALIDATION RESULTS")
    print("=" * 50)

    for fold, score in enumerate(fold_scores):
        print(f"Fold {fold}: Macro F1 = {score:.4f}")

    print(f"Mean Macro F1: {sum(fold_scores) / len(fold_scores):.4f}")
