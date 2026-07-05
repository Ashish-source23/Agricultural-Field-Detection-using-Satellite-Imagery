import os
import csv
import json
import random
from collections import defaultdict

# =========================================================
# CONFIG
# =========================================================

DATA_DIR = "../../class3_512_processed_data"

MANIFEST_PATH = os.path.join(
    DATA_DIR,
    "dataset_manifest.csv"
)

OUTPUT_FILE = "spatial512_splits.json"

random.seed(42)

# =========================================================
# LOAD MANIFEST
# =========================================================

country_samples = defaultdict(list)

with open(MANIFEST_PATH, "r") as f:

    reader = csv.DictReader(f)

    for row in reader:

        country = row["country"]
        filename = row["filename"]

        country_samples[country].append(filename)

print(
    f"\nLoaded manifest for "
    f"{len(country_samples)} countries"
)

# =========================================================
# CREATE SPLITS
# =========================================================

splits = {}

for country in sorted(country_samples.keys()):

    sample_ids = country_samples[country]

    random.shuffle(sample_ids)

    n = len(sample_ids)

    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    train_ids = sample_ids[:train_end]
    val_ids = sample_ids[train_end:val_end]
    test_ids = sample_ids[val_end:]

    # -----------------------------------------------------
    # SAFETY FOR SMALL COUNTRIES
    # -----------------------------------------------------

    if len(val_ids) == 0 and len(train_ids) > 1:
        val_ids.append(train_ids.pop())

    if len(test_ids) == 0 and len(val_ids) > 1:
        test_ids.append(val_ids.pop())

    # -----------------------------------------------------
    # STORE
    # -----------------------------------------------------

    splits[country] = {
        "train": train_ids,
        "val": val_ids,
        "test": test_ids
    }

    # -----------------------------------------------------
    # PRINT
    # -----------------------------------------------------

    print(
        f"{country:15s} | "
        f"train={len(train_ids)} "
        f"val={len(val_ids)} "
        f"test={len(test_ids)}"
    )

# =========================================================
# SAVE JSON
# =========================================================

with open(OUTPUT_FILE, "w") as f:

    json.dump(
        splits,
        f,
        indent=4
    )

print("\n====================================")
print("splits.json created successfully")
print(f"Saved to: {OUTPUT_FILE}")
print("====================================")