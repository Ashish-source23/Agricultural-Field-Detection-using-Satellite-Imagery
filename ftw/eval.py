import torch
import torch.nn.functional as F
import numpy as np

from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score

from scipy.ndimage import label

IGNORE_INDEX = 255

# =========================================================
# PREDICTIONS
# =========================================================

def get_predictions(logits):
    return torch.argmax(logits, dim=1)


# =========================================================
# PIXEL-LEVEL METRICS
# =========================================================

def compute_pixel_metrics(pred, target):

    # ---------------------------------------------
    # IGNORE UNKNOWN PIXELS
    # ---------------------------------------------

    valid = target != IGNORE_INDEX

    pred = pred[valid]
    target = target[valid]

    # ---------------------------------------------
    # FOREGROUND MASKS
    # ---------------------------------------------
    # foreground = classes > 0
    # 0 = background
    # 1 = field interior
    # 2 = field boundary
    # ---------------------------------------------

    pred_fg = pred > 0
    target_fg = target > 0

    # ---------------------------------------------
    # IoU
    # ---------------------------------------------

    intersection = np.logical_and(
        pred_fg,
        target_fg
    ).sum()

    union = np.logical_or(
        pred_fg,
        target_fg
    ).sum()

    pixel_iou = (
        intersection / (union + 1e-6)
    )

    # ---------------------------------------------
    # PRECISION
    # ---------------------------------------------

    pixel_precision = precision_score(
        target_fg.flatten(),
        pred_fg.flatten(),
        zero_division=0
    )

    # ---------------------------------------------
    # RECALL
    # ---------------------------------------------

    pixel_recall = recall_score(
        target_fg.flatten(),
        pred_fg.flatten(),
        zero_division=0
    )

    # ---------------------------------------------
    # F1 SCORE
    # ---------------------------------------------

    pixel_f1 = f1_score(
        target_fg.flatten(),
        pred_fg.flatten(),
        zero_division=0
    )

    return (
        pixel_iou,
        pixel_precision,
        pixel_recall,
        pixel_f1
    )


# =========================================================
# OBJECT-LEVEL METRICS
# =========================================================

def compute_object_metrics(pred, target):

    # ---------------------------------------------
    # IGNORE UNKNOWN PIXELS
    # ---------------------------------------------

    valid = target != IGNORE_INDEX

    pred = pred.copy()
    target = target.copy()

    pred[~valid] = 0
    target[~valid] = 0

    # ---------------------------------------------
    # BINARY OBJECT MAPS
    # ---------------------------------------------

    pred_binary = pred > 0
    target_binary = target > 0

    # ---------------------------------------------
    # CONNECTED COMPONENTS
    # ---------------------------------------------

    pred_instances, pred_count = label(pred_binary)
    gt_instances, gt_count = label(target_binary)

    tp = 0
    matched_gt = set()

    # ---------------------------------------------
    # MATCH OBJECTS USING IoU
    # ---------------------------------------------

    for p in range(1, pred_count + 1):

        pred_mask = pred_instances == p

        best_iou = 0
        best_gt = None

        for g in range(1, gt_count + 1):

            if g in matched_gt:
                continue

            gt_mask = gt_instances == g

            intersection = np.logical_and(
                pred_mask,
                gt_mask
            ).sum()

            union = np.logical_or(
                pred_mask,
                gt_mask
            ).sum()

            iou = (
                intersection / (union + 1e-6)
            )

            if iou > best_iou:

                best_iou = iou
                best_gt = g

        # -----------------------------------------
        # TRUE POSITIVE MATCH
        # -----------------------------------------

        if best_iou >= 0.5:

            tp += 1

            matched_gt.add(best_gt)

    # ---------------------------------------------
    # OBJECT PRECISION
    # ---------------------------------------------

    object_precision = (
        tp / (pred_count + 1e-6)
    )

    # ---------------------------------------------
    # OBJECT RECALL
    # ---------------------------------------------

    object_recall = (
        tp / (gt_count + 1e-6)
    )

    # ---------------------------------------------
    # OBJECT F1
    # ---------------------------------------------

    object_f1 = (
        2 * object_precision * object_recall
    ) / (
        object_precision + object_recall + 1e-6
    )

    return (
        object_precision,
        object_recall,
        object_f1
    )


# =========================================================
# MULTI-SCALE INFERENCE
# =========================================================

def multi_scale_predict(
    model,
    images,
    scales=[0.75, 1.0, 1.25]
):

    final_logits = None

    for scale in scales:

        # -----------------------------------------
        # RESIZE INPUT
        # -----------------------------------------

        if scale != 1.0:

            scaled_images = F.interpolate(
                images,
                scale_factor=scale,
                mode="bilinear",
                align_corners=False
            )

        else:

            scaled_images = images

        # -----------------------------------------
        # FORWARD
        # -----------------------------------------

        logits = model(scaled_images)

        # Deep supervision output
        if isinstance(logits, (list, tuple)):
            logits = logits[0]

        # -----------------------------------------
        # RESIZE BACK
        # -----------------------------------------

        logits = F.interpolate(
            logits,
            size=images.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        # -----------------------------------------
        # ACCUMULATE
        # -----------------------------------------

        if final_logits is None:

            final_logits = logits

        else:

            final_logits += logits

    # ---------------------------------------------
    # AVERAGE
    # ---------------------------------------------

    final_logits /= len(scales)

    return final_logits


# =========================================================
# FTW EVALUATION
# =========================================================

def evaluate_ftw(
    model,
    dataloader,
    device,
    use_multiscale=True
):

    model.eval()

    country_results = {}

    with torch.no_grad():

        for images, masks, countries in dataloader:

            images = images.to(device)

            # =====================================
            # MULTI-SCALE INFERENCE
            # =====================================

            if use_multiscale:

                outputs = multi_scale_predict(
                    model,
                    images
                )

            else:

                outputs = model(images)

                if isinstance(outputs, (list, tuple)):
                    outputs = outputs[0]

            # =====================================
            # PREDICTIONS
            # =====================================

            preds = torch.argmax(
                outputs,
                dim=1
            )

            preds = preds.cpu().numpy()
            masks = masks.numpy()

            # =====================================
            # PER SAMPLE
            # =====================================

            for i in range(len(countries)):

                country = countries[i]

                pred = preds[i]
                mask = masks[i]

                # =================================
                # PIXEL METRICS
                # =================================

                (
                    pixel_iou,
                    pixel_precision,
                    pixel_recall,
                    pixel_f1
                ) = compute_pixel_metrics(
                    pred,
                    mask
                )

                # =================================
                # OBJECT METRICS
                # =================================

                (
                    object_precision,
                    object_recall,
                    object_f1
                ) = compute_object_metrics(
                    pred,
                    mask
                )

                # =================================
                # INIT COUNTRY STORAGE
                # =================================

                if country not in country_results:

                    country_results[country] = {

                        "pixel_iou": [],
                        "pixel_precision": [],
                        "pixel_recall": [],
                        "pixel_f1": [],

                        "object_precision": [],
                        "object_recall": [],
                        "object_f1": []
                    }

                # =================================
                # STORE METRICS
                # =================================

                country_results[country]["pixel_iou"].append(
                    pixel_iou
                )

                country_results[country]["pixel_precision"].append(
                    pixel_precision
                )

                country_results[country]["pixel_recall"].append(
                    pixel_recall
                )

                country_results[country]["pixel_f1"].append(
                    pixel_f1
                )

                country_results[country]["object_precision"].append(
                    object_precision
                )

                country_results[country]["object_recall"].append(
                    object_recall
                )

                country_results[country]["object_f1"].append(
                    object_f1
                )

    # =====================================================
    # FINAL REPORT
    # =====================================================

    print("\n========== FTW RESULTS ==========\n")

    mean_ious = []

    final_results = {}

    for country, vals in country_results.items():

        # -----------------------------------------
        # MEAN METRICS
        # -----------------------------------------

        pixel_iou = np.mean(vals["pixel_iou"])

        pixel_precision = np.mean(
            vals["pixel_precision"]
        )

        pixel_recall = np.mean(
            vals["pixel_recall"]
        )

        pixel_f1 = np.mean(
            vals["pixel_f1"]
        )

        object_precision = np.mean(
            vals["object_precision"]
        )

        object_recall = np.mean(
            vals["object_recall"]
        )

        object_f1 = np.mean(
            vals["object_f1"]
        )

        # -----------------------------------------
        # STORE FINAL RESULTS
        # -----------------------------------------

        final_results[country] = {

            "pixel_iou":
                float(pixel_iou),

            "pixel_precision":
                float(pixel_precision),

            "pixel_recall":
                float(pixel_recall),

            "pixel_f1":
                float(pixel_f1),

            "object_precision":
                float(object_precision),

            "object_recall":
                float(object_recall),

            "object_f1":
                float(object_f1)
        }

        mean_ious.append(pixel_iou)

        # -----------------------------------------
        # PRINT
        # -----------------------------------------

        print(
            f"{country:15s} | "
            f"IoU {pixel_iou:.4f} | "
            f"PPrec {pixel_precision:.4f} | "
            f"PRec {pixel_recall:.4f} | "
            f"PF1 {pixel_f1:.4f} | "
            f"OPrec {object_precision:.4f} | "
            f"ORec {object_recall:.4f} | "
            f"OF1 {object_f1:.4f}"
        )

    # =====================================================
    # GLOBAL MEAN IoU
    # =====================================================

    mean_iou = np.mean(mean_ious)

    print("\n=================================")

    print(
        f"Mean FTW IoU: "
        f"{mean_iou:.4f}"
    )

    print("=================================\n")

    return final_results, mean_iou