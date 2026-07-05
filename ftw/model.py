import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class FTWSegmenter(nn.Module):

    def __init__(
        self,
        architecture="unet",
        encoder_name="timm-efficientnet-b3",
        encoder_weights="imagenet",
        in_channels=8,
        num_classes=3,
        activation=None,
        deep_supervision=False
    ):

        super().__init__()

        self.deep_supervision = deep_supervision

        # =====================================================
        # UNET
        # =====================================================

        if architecture.lower() == "unet":

            self.model = smp.Unet(
                encoder_name=encoder_name,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=num_classes,
                activation=activation
            )

        # =====================================================
        # UNET++
        # =====================================================

        elif architecture.lower() == "unetplusplus":

            self.model = smp.UnetPlusPlus(
                encoder_name=encoder_name,
                encoder_weights=encoder_weights,
                in_channels=in_channels,
                classes=num_classes,
                activation=activation,
                decoder_attention_type="scse"
            )

        # =====================================================
        # INVALID
        # =====================================================

        else:

            raise ValueError(
                f"Unsupported architecture: {architecture}"
            )

    # =========================================================
    # FORWARD
    # =========================================================

    def forward(self, x):

        logits = self.model(x)

        return logits