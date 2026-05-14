"""CNN encoder that extracts spatial visual features from images.

Supports ResNet50, ResNet101, and EfficientNet-B0 backbones. The encoder
returns a feature map of shape (B, num_pixels, feature_dim) so the decoder
can attend over spatial locations.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as tv_models


class CNNEncoder(nn.Module):
    """Extracts spatial features from an image using a pre-trained CNN.

    Args:
        backbone:    Name of the backbone ('resnet50', 'resnet101',
                     'efficientnet_b0').
        pretrained:  Whether to load ImageNet weights.
        freeze:      If True, encoder weights are frozen (no gradients).

    Output shape: (batch, num_pixels, feature_dim) where num_pixels
    depends on the backbone (49 for ResNet on 224x224, 7x7 spatial map).
    """

    SUPPORTED = {
        "resnet50": (tv_models.resnet50, 2048, "IMAGENET1K_V2"),
        "resnet101": (tv_models.resnet101, 2048, "IMAGENET1K_V2"),
        "efficientnet_b0": (tv_models.efficientnet_b0, 1280, "IMAGENET1K_V1"),
    }

    @staticmethod
    def _build_tiny_cnn() -> tuple[nn.Module, int]:
        """Tiny 4-block CNN for fast CPU demos / tests.

        Produces a 6x6 spatial map from 96x96 input. ~80k params total.
        Not for real use — train a real model with one of the SUPPORTED
        backbones.
        """
        net = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
        )
        return net, 128

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        freeze: bool = True,
    ) -> None:
        super().__init__()

        if backbone == "tiny_cnn":
            self.backbone, self.feature_dim = self._build_tiny_cnn()
            self.backbone_name = backbone
            if freeze:
                for p in self.backbone.parameters():
                    p.requires_grad = False
            return

        if backbone not in self.SUPPORTED:
            raise ValueError(
                f"Unknown backbone '{backbone}'. "
                f"Supported: {[*self.SUPPORTED.keys(), 'tiny_cnn']}"
            )

        ctor, feature_dim, weights = self.SUPPORTED[backbone]
        net = ctor(weights=weights if pretrained else None)

        if backbone.startswith("resnet"):
            # Drop avgpool + fc to keep the spatial feature map.
            modules = list(net.children())[:-2]
        else:  # efficientnet
            modules = [net.features]

        self.backbone = nn.Sequential(*modules)
        self.feature_dim = feature_dim
        self.backbone_name = backbone

        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

    def fine_tune(self, fine_tune: bool = True, num_layers: int = 2) -> None:
        """Unfreeze the last `num_layers` blocks for fine-tuning."""
        if not fine_tune:
            for p in self.backbone.parameters():
                p.requires_grad = False
            return

        # Freeze everything first
        for p in self.backbone.parameters():
            p.requires_grad = False

        # Unfreeze last N blocks. For ResNet, children() = [conv1, bn1,
        # relu, maxpool, layer1, layer2, layer3, layer4]. For EfficientNet
        # it's the indexed `features` submodules.
        children = list(self.backbone.children())
        if self.backbone_name.startswith("resnet"):
            for child in children[-num_layers:]:
                for p in child.parameters():
                    p.requires_grad = True
        else:
            features = children[0]
            for sub in list(features.children())[-num_layers:]:
                for p in sub.parameters():
                    p.requires_grad = True

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, 3, H, W)
        Returns:
            (B, num_pixels, feature_dim) - flattened spatial features.
        """
        feats = self.backbone(images)            # (B, C, H', W')
        feats = feats.permute(0, 2, 3, 1)        # (B, H', W', C)
        b, h, w, c = feats.shape
        return feats.reshape(b, h * w, c)        # (B, H'*W', C)
