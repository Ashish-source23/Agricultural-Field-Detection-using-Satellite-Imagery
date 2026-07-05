import torch
import torch.nn as nn
import torch.nn.functional as F

IGNORE_INDEX = 255


# =========================================================
# DICE LOSS
# =========================================================

class DiceLoss(nn.Module):

    def __init__(self, smooth=1e-6):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, targets):

        num_classes = logits.shape[1]

        probs = torch.softmax(logits, dim=1)

        valid_mask = targets != IGNORE_INDEX

        targets = targets.clone()
        targets[~valid_mask] = 0

        targets_onehot = F.one_hot(
            targets,
            num_classes=num_classes
        ).permute(0, 3, 1, 2).float()

        valid_mask = valid_mask.unsqueeze(1)

        probs = probs * valid_mask
        targets_onehot = targets_onehot * valid_mask

        intersection = (probs * targets_onehot).sum(dim=(0, 2, 3))
        union = probs.sum(dim=(0, 2, 3)) + targets_onehot.sum(dim=(0, 2, 3))

        dice = (2 * intersection + self.smooth) / (
            union + self.smooth
        )

        return 1 - dice.mean()


# =========================================================
# FOCAL TVERSKY LOSS
# =========================================================

class FocalTverskyLoss(nn.Module):

    def __init__(
        self,
        alpha=0.7,
        beta=0.3,
        gamma=0.75,
        smooth=1e-6
    ):
        super().__init__()

        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits, targets):

        num_classes = logits.shape[1]

        probs = torch.softmax(logits, dim=1)

        valid_mask = targets != IGNORE_INDEX

        targets = targets.clone()
        targets[~valid_mask] = 0

        targets_onehot = F.one_hot(
            targets,
            num_classes=num_classes
        ).permute(0, 3, 1, 2).float()

        valid_mask = valid_mask.unsqueeze(1)

        probs = probs * valid_mask
        targets_onehot = targets_onehot * valid_mask

        tp = (probs * targets_onehot).sum(dim=(0, 2, 3))

        fp = (
            probs * (1 - targets_onehot)
        ).sum(dim=(0, 2, 3))

        fn = (
            (1 - probs) * targets_onehot
        ).sum(dim=(0, 2, 3))

        tversky = (
            tp + self.smooth
        ) / (
            tp +
            self.alpha * fp +
            self.beta * fn +
            self.smooth
        )

        loss = (1 - tversky) ** self.gamma

        return loss.mean()


# =========================================================
# BOUNDARY LOSS
# =========================================================

class BoundaryLoss(nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, logits, targets):

        boundary_targets = (targets == 2).float()

        boundary_logits = logits[:, 2]

        valid_mask = (targets != IGNORE_INDEX).float()

        # ============================================
        # MEMORY-EFFICIENT BCE
        # ============================================

        loss = F.binary_cross_entropy_with_logits(
            boundary_logits,
            boundary_targets,
            reduction="none"
        )

        loss = loss * valid_mask

        return loss.sum() / (valid_mask.sum() + 1e-6)

# =========================================================
# COMBINED FTW LOSS
# =========================================================

class FTWLoss(nn.Module):

    def __init__(
        self,
        dice_weight=0.4,
        tversky_weight=0.4,
        boundary_weight=0.2
    ):

        super().__init__()

        self.dice_weight = dice_weight
        self.tversky_weight = tversky_weight
        self.boundary_weight = boundary_weight

        self.dice = DiceLoss()
        self.tversky = FocalTverskyLoss()
        self.boundary = BoundaryLoss()

    def compute_single(self, logits, targets):

        dice_loss = self.dice(logits, targets)

        tversky_loss = self.tversky(logits, targets)

        boundary_loss = self.boundary(logits, targets)

        total = (
            self.dice_weight * dice_loss +
            self.tversky_weight * tversky_loss +
            self.boundary_weight * boundary_loss
        )

        return total

    def forward(self, outputs, targets):

        if isinstance(outputs, (list, tuple)):
            weights = [1.0, 0.4, 0.2]
            total_loss = 0
            for out, w in zip(outputs, weights):
                total_loss += (
                    w * self.compute_single(out, targets)
                )

            return total_loss
        return self.compute_single(outputs, targets)