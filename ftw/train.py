import os
import json
from copy import deepcopy

import torch
from torch.amp import autocast, GradScaler

from dataloader import get_dataloaders
from model import FTWSegmenter
from loss import FTWLoss
from eval import evaluate_ftw

from config import *

# =========================================================
# CHECKPOINT CONFIG
# =========================================================

RESUME_TRAINING = True

# =========================================================
# TRAINING IMPROVEMENTS
# =========================================================

GRAD_CLIP = 1.0
EMA_DECAY = 0.999

scaler = GradScaler("cuda")

# =========================================================
# EMA MODEL
# =========================================================

class EMA:

    def __init__(self, model, decay=0.999):
        self.shadow = deepcopy(model)
        self.shadow.eval()
        self.decay = decay

        for param in self.shadow.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def update(self, model):

        model_state = model.state_dict()
        shadow_state = self.shadow.state_dict()

        for key in shadow_state.keys():

            shadow_state[key].copy_(
                shadow_state[key] * self.decay +
                model_state[key] * (1.0 - self.decay)
            )

# =========================================================
# LOAD CHECKPOINT
# =========================================================

def load_checkpoint(model, optimizer, scheduler, ema):

    if not os.path.exists(CHECKPOINT_PATH):

        print("\nNo checkpoint found. Starting fresh training.\n")

        history = {
            "train_loss": [],
            "val_loss": [],
            "val_mean_iou": [],
            "learning_rate": [],
            "val_per_country": []
        }

        return (
            model,
            optimizer,
            scheduler,
            ema,
            0,
            0,
            history
        )

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    scheduler.load_state_dict(
        checkpoint["scheduler_state_dict"]
    )

    ema.shadow.load_state_dict(
        checkpoint["ema_state_dict"]
    )

    start_epoch = checkpoint["epoch"] + 1

    best_iou = checkpoint["best_iou"]

    history = checkpoint["history"]

    print(
        f"\nResuming training from epoch "
        f"{start_epoch}\n"
    )

    return (
        model,
        optimizer,
        scheduler,
        ema,
        start_epoch,
        best_iou,
        history
    )

# =========================================================
# SAVE CHECKPOINT
# =========================================================

def save_checkpoint(
    model,
    optimizer,
    scheduler,
    ema,
    epoch,
    best_iou,
    history
):

    checkpoint = {

        "epoch": epoch,

        "model_state_dict":
            model.state_dict(),

        "optimizer_state_dict":
            optimizer.state_dict(),

        "scheduler_state_dict":
            scheduler.state_dict(),

        "ema_state_dict":
            ema.shadow.state_dict(),

        "best_iou":
            best_iou,

        "history":
            history
    }

    torch.save(
        checkpoint,
        CHECKPOINT_PATH
    )

# =========================================================
# TRAIN
# =========================================================

def train():

    device = torch.device(DEVICE)

    print(f"\nUsing device: {device}\n")

    # =====================================================
    # DATALOADERS
    # =====================================================

    train_loader, val_loader, test_loader = (
        get_dataloaders()
    )

    # =====================================================
    # MODEL
    # =====================================================

    model = FTWSegmenter(
        architecture=ARCHITECTURE,
        encoder_name=ENCODER_NAME,
        encoder_weights=ENCODER_WEIGHTS,
        in_channels=IN_CHANNELS,
        num_classes=NUM_CLASSES,
        deep_supervision=DEEP_SUPERVISION
    ).to(device)

    # =====================================================
    # LOSS
    # =====================================================

    criterion = FTWLoss()

    # =====================================================
    # OPTIMIZER
    # =====================================================

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    # =====================================================
    # SCHEDULER
    # =====================================================

    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer,
        T_0=5,
        T_mult=2,
        eta_min=1e-6
    )

    # =====================================================
    # EMA
    # =====================================================

    ema = EMA(
        model,
        decay=EMA_DECAY
    )

    # =====================================================
    # RESUME LOGIC
    # =====================================================

    if RESUME_TRAINING:

        (
            model,
            optimizer,
            scheduler,
            ema,
            start_epoch,
            best_iou,
            history

        ) = load_checkpoint(
            model,
            optimizer,
            scheduler,
            ema
        )

    else:

        start_epoch = 0
        best_iou = 0

        history = {
            "train_loss": [],
            "val_loss": [],
            "val_mean_iou": [],
            "learning_rate": [],
            "val_per_country": []
        }

    patience_counter = 0

    # =====================================================
    # TRAIN LOOP
    # =====================================================

    for epoch in range(start_epoch, EPOCHS):

        print(
            f"\n========== "
            f"Epoch {epoch+1}/{EPOCHS} "
            f"=========="
        )

        model.train()

        running_loss = 0

        for step, (images, masks, _) in enumerate(train_loader):

            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()

            # =================================================
            # MIXED PRECISION
            # =================================================

            with autocast(device_type="cuda"):
#                 print("INPUT:", images.shape)
                outputs = model(images)
                loss = criterion(
                    outputs,
                    masks
                )

            # =================================================
            # BACKPROP
            # =================================================

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                GRAD_CLIP
            )

            scaler.step(optimizer)

            scaler.update()

            ema.update(model)

            running_loss += loss.item()

            if step % 50 == 0:

                print(
                    f"Step {step}/{len(train_loader)} "
                    f"| Loss {loss.item():.4f}"
                )

        train_loss = (
            running_loss / len(train_loader)
        )

        print(
            f"\nTrain Loss: "
            f"{train_loss:.4f}"
        )

        # =====================================================
        # VALIDATION
        # =====================================================

        ema.shadow.eval()

        val_running_loss = 0

        with torch.no_grad():

            for images, masks, _ in val_loader:

                images = images.to(device)
                masks = masks.to(device)

                with autocast(device_type="cuda"):

                    outputs = ema.shadow(images)

                    loss = criterion(
                        outputs,
                        masks
                    )

                val_running_loss += loss.item()

        val_loss = (
            val_running_loss / len(val_loader)
        )

        print(
            f"Val Loss: "
            f"{val_loss:.4f}"
        )

        # =====================================================
        # FTW EVALUATION
        # =====================================================

        country_results, mean_iou = evaluate_ftw(
            ema.shadow,
            val_loader,
            device
        )

        print(
            f"Val FTW Mean IoU: "
            f"{mean_iou:.4f}"
        )

        scheduler.step(epoch)

        current_lr = optimizer.param_groups[0]["lr"]

        # =====================================================
        # SAVE HISTORY
        # =====================================================

        history["train_loss"].append(
            float(train_loss)
        )

        history["val_loss"].append(
            float(val_loss)
        )

        history["val_mean_iou"].append(
            float(mean_iou)
        )

        history["learning_rate"].append(
            float(current_lr)
        )

        history["val_per_country"].append(
            country_results
        )

        with open(METRICS_PATH, "w") as f:

            json.dump(
                history,
                f,
                indent=4
            )

        # =====================================================
        # SAVE BEST MODEL
        # =====================================================

        if mean_iou > best_iou:

            best_iou = mean_iou

            patience_counter = 0

            torch.save(
                ema.shadow.state_dict(),
                BEST_MODEL_PATH
            )

            print(
                f"\nBest model saved "
                f"(IoU={best_iou:.4f})"
            )

        else:

            patience_counter += 1

            print(
                f"\nEarly stopping patience: "
                f"{patience_counter}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        # =====================================================
        # SAVE CHECKPOINT
        # =====================================================

        save_checkpoint(
            model,
            optimizer,
            scheduler,
            ema,
            epoch,
            best_iou,
            history
        )

        print(
            f"Checkpoint saved -> "
            f"{CHECKPOINT_PATH}"
        )

        # =====================================================
        # EARLY STOPPING
        # =====================================================

        if patience_counter >= EARLY_STOPPING_PATIENCE:

            print(
                "\n================================="
            )

            print(
                "EARLY STOPPING TRIGGERED"
            )

            print(
                "=================================\n"
            )

            break

    # =====================================================
    # FINAL TEST
    # =====================================================

    print(
        "\n================================="
    )

    print(
        "FINAL TEST EVALUATION"
    )

    print(
        "=================================\n"
    )

    evaluate_ftw(
        ema.shadow,
        test_loader,
        device
    )

    print("\nTraining completed.\n")

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    train()