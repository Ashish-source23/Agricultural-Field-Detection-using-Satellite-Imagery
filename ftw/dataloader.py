from torch.utils.data import DataLoader

from dataset import FTWDataset

from config import *

def get_dataloaders():

    train_ds = FTWDataset(
        data_dir=DATA_DIR,
        split_json=SPLIT_JSON,
        split="train"
    )

    val_ds = FTWDataset(
        data_dir=DATA_DIR,
        split_json=SPLIT_JSON,
        split="val"
    )

    test_ds = FTWDataset(
        data_dir=DATA_DIR,
        split_json=SPLIT_JSON,
        split="test"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
        drop_last=True
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY
    )

    return train_loader, val_loader, test_loader