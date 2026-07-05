import os
import numpy as np
import rasterio
import cv2
from tqdm import tqdm
import csv

# ================= CONFIG =================

DATASET_DIR = "../../../fields-of-the-world"
OUTPUT_DIR = "../../class3_512_processed_data"
IMG_SIZE = 512

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================= HELPERS =================

def read_tif(path):
    with rasterio.open(path) as src:
        return src.read()  # (C, H, W)


def resize_multichannel(img, size=256):
    resized = []
    for ch in img:
        resized.append(cv2.resize(ch, (size, size), interpolation=cv2.INTER_NEAREST))
    return np.stack(resized)


# def normalize(img):
#     return img / 3000.0


# =========================================================
# PER-BAND NORMALIZATION STATS
# =========================================================
# Estimated Sentinel-2 stats
# [B2, B3, B4, B8] x 2 windows

BAND_MEANS = np.array([
    1100, 1150, 1200, 2400,
    1100, 1150, 1200, 2400
], dtype=np.float32)

BAND_STDS = np.array([
    700, 700, 750, 1200,
    700, 700, 750, 1200
], dtype=np.float32)

def normalize(img):

    # img shape: (C,H,W)

    img = img.astype(np.float32)
    for c in range(img.shape[0]):
        img[c] = (
            img[c] - BAND_MEANS[c]
        ) / (BAND_STDS[c] + 1e-6)

    return img



def process_sample(window_a_path, window_b_path, mask_path):
    # ---------- LOAD ----------
    img_a = read_tif(window_a_path)
    img_b = read_tif(window_b_path)

    # ---------- RESIZE ----------
    img_a = resize_multichannel(img_a, IMG_SIZE)
    img_b = resize_multichannel(img_b, IMG_SIZE)

    # ---------- NORMALIZE ----------
    img_a = normalize(img_a)
    img_b = normalize(img_b)

    # ---------- STACK ----------
    img = np.concatenate([img_a, img_b], axis=0)  # (8, 256, 256)

    # ---------- MASK ----------
    mask = read_tif(mask_path)

    if mask.shape[0] == 1:
        mask = mask[0]

    mask = cv2.resize(mask, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
    mask = mask.astype(np.int64)

    # ---------- VALIDATION ----------
    unique_vals = np.unique(mask)
    if not set(unique_vals).issubset({0, 1, 2}):
        print(f"Invalid labels {unique_vals} in {mask_path}")

    return img.astype(np.float32), mask


# ================= MAIN =================

def preprocess_dataset():

    total_samples = 0
    total_skipped = 0

    manifest_path = os.path.join(OUTPUT_DIR, "dataset_manifest.csv")

    with open(manifest_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["country", "filename", "img_path", "mask_path"])

        for country in os.listdir(DATASET_DIR):

            country_path = os.path.join(DATASET_DIR, country)

            if not os.path.isdir(country_path):
                continue

            print(f"\nProcessing country: {country}")

            country_output_dir = os.path.join(OUTPUT_DIR, country)
            os.makedirs(country_output_dir, exist_ok=True)

            window_a_dir = os.path.join(country_path, "s2_images", "window_a")
            window_b_dir = os.path.join(country_path, "s2_images", "window_b")
            mask_dir = os.path.join(country_path, "label_masks", "semantic_3class")

            if not os.path.exists(window_a_dir):
                print(f"Skipping {country} (no data)")
                continue

            files = sorted(os.listdir(window_a_dir))

            for file in tqdm(files):

                try:
                    wa = os.path.join(window_a_dir, file)
                    wb = os.path.join(window_b_dir, file)
                    mask_path = os.path.join(mask_dir, file)

                    # -------- SKIP CHECK --------
                    if not os.path.exists(wb) or not os.path.exists(mask_path):
                        print(f"Skipped (missing file): {file}")
                        total_skipped += 1
                        continue

                    # -------- PROCESS --------
                    img, mask = process_sample(wa, wb, mask_path)

                    # -------- PRESERVE NAME --------
                    name = os.path.splitext(file)[0]

                    img_save_path = os.path.join(country_output_dir, f"{name}_img.npy")
                    mask_save_path = os.path.join(country_output_dir, f"{name}_mask.npy")

                    np.save(img_save_path, img)
                    np.save(mask_save_path, mask)

                    # -------- LOG --------
                    writer.writerow([country, name, img_save_path, mask_save_path])

                    total_samples += 1

                except Exception as e:
                    print(f"Error processing {file}: {e}")
                    total_skipped += 1

            print(f"Saved samples for {country}")

    print("\n===== SUMMARY =====")
    print(f"Total processed: {total_samples}")
    print(f"Total skipped: {total_skipped}")
    print(f"Manifest saved at: {manifest_path}")


if __name__ == "__main__":
    preprocess_dataset()