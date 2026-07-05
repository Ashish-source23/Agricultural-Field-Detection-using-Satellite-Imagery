import os
import json
import numpy as np
import torch

from torch.utils.data import Dataset

import albumentations as A
from albumentations.pytorch import ToTensorV2

# =========================================================
# CONFIG
# =========================================================

IGNORE_INDEX = 255

IMG_SIZE = 512

PRESENCE_ONLY_COUNTRIES = [
    "india",
    "kenya",
    "rwanda",
    "brazil"
]

# =========================================================
# SAFE TRAIN TRANSFORMS
# =========================================================

train_transform = A.Compose([

    A.HorizontalFlip(p=0.5),

    A.VerticalFlip(p=0.5),

    A.RandomRotate90(p=0.5),

    # -----------------------------------------------------
    # SAFE GEOMETRIC AUGMENTATION
    # -----------------------------------------------------
    # IMPORTANT:
    # keep same spatial size
    # prevent odd dimensions
    # -----------------------------------------------------

    A.ShiftScaleRotate(
        shift_limit=0.1,
        scale_limit=0.15,
        rotate_limit=25,

        interpolation=1,
        border_mode=0,

        value=0,
        mask_value=0,

        p=0.7
    ),

    A.RandomBrightnessContrast(
        brightness_limit=0.2,
        contrast_limit=0.2,
        p=0.5
    ),

    A.GaussNoise(
        std_range=(0.01, 0.04),
        p=0.4
    ),

    A.GaussianBlur(
        blur_limit=(3, 5),
        p=0.2
    ),

    A.CoarseDropout(
        num_holes_range=(4, 8),
        hole_height_range=(16, 48),
        hole_width_range=(16, 48),
        fill=0,
        p=0.3
    ),

    # -----------------------------------------------------
    # CRITICAL FIX
    # -----------------------------------------------------
    # Force EXACT size after augmentations
    # -----------------------------------------------------

    A.Resize(
        height=IMG_SIZE,
        width=IMG_SIZE,
        interpolation=1
    ),

    ToTensorV2()

])

# =========================================================
# VALIDATION TRANSFORMS
# =========================================================

val_transform = A.Compose([

    A.Resize(
        height=IMG_SIZE,
        width=IMG_SIZE,
        interpolation=1
    ),

    ToTensorV2()

])

# =========================================================
# DATASET
# =========================================================

class FTWDataset(Dataset):

    def __init__(
        self,
        data_dir,
        split_json,
        split="train"
    ):

        self.samples = []
        self.split = split

        with open(split_json) as f:
            split_data = json.load(f)

        for country, country_splits in split_data.items():

            country_path = os.path.join(data_dir, country)

            if not os.path.isdir(country_path):
                continue

            sample_ids = country_splits[split]

            for sample_id in sample_ids:

                img_path = os.path.join(
                    country_path,
                    f"{sample_id}_img.npy"
                )

                mask_path = os.path.join(
                    country_path,
                    f"{sample_id}_mask.npy"
                )

                if os.path.exists(img_path) and os.path.exists(mask_path):

                    self.samples.append((
                        img_path,
                        mask_path,
                        country
                    ))

        print(f"\nLoaded {len(self.samples)} samples for split={split}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):

        img_path, mask_path, country = self.samples[idx]

        # =================================================
        # LOAD
        # =================================================

        image = np.load(img_path).astype(np.float32)
        mask = np.load(mask_path).astype(np.int64)

        # =================================================
        # FIX PRESENCE-ONLY LABELS
        # =================================================

        if country in PRESENCE_ONLY_COUNTRIES:

            mask[mask == 3] = IGNORE_INDEX

        # =================================================
        # SAFETY CHECKS
        # =================================================

        # image: (C,H,W)
        # mask: (H,W)

        if image.ndim != 3:
            raise ValueError(
                f"Invalid image shape: {image.shape}"
            )

        if mask.ndim != 2:
            raise ValueError(
                f"Invalid mask shape: {mask.shape}"
            )

        # =================================================
        # FORCE DIVISIBLE BY 32
        # =================================================

        _, h, w = image.shape

        h = (h // 32) * 32
        w = (w // 32) * 32

        image = image[:, :h, :w]
        mask = mask[:h, :w]

        # =================================================
        # CHW -> HWC
        # =================================================

        image = np.transpose(image, (1, 2, 0))

        # =================================================
        # AUGMENT
        # =================================================

        if self.split == "train":

            transformed = train_transform(
                image=image,
                mask=mask
            )

        else:

            transformed = val_transform(
                image=image,
                mask=mask
            )

        image = transformed["image"].float()
        mask = transformed["mask"].long()

        # =================================================
        # FINAL SAFETY ASSERTIONS
        # =================================================

        _, h, w = image.shape

        assert h % 32 == 0, f"Invalid H={h}"
        assert w % 32 == 0, f"Invalid W={w}"

        assert h == IMG_SIZE, f"Unexpected H={h}"
        assert w == IMG_SIZE, f"Unexpected W={w}"

        # =================================================
        # NAN CHECK
        # =================================================

        if torch.isnan(image).any():
            raise ValueError(
                f"NaNs found in image: {img_path}"
            )

        return image, mask, country