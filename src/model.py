import os
from pathlib import Path
import torch
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights
from typing import Tuple

# Ensure PyTorch model cache is inside workspace
cache_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".cache", "torch"))
os.environ.setdefault("TORCH_HOME", cache_dir)


class AggregatePSDResNet50(nn.Module):
    """
    ResNet50-based architecture for Aggregate Particle Size Distribution (PSD)
    estimation with an uncertainty estimation head (alpha).
    
    Early layers (conv1, bn1, layer1, layer2, layer3) are frozen.
    Only layer4 and the dual heads are trainable.
    """
    def __init__(
        self,
        num_bins: int = 6,
        pretrained: bool = True
    ):
        """
        Args:
            num_bins: Number of sieve size bins (default: 6 for 2/16 aggregate).
            pretrained: Whether to load ImageNet pretrained weights.
        """
        super().__init__()
        self.num_bins = num_bins

        weights = ResNet50_Weights.DEFAULT if pretrained else None
        base_resnet = resnet50(weights=weights)

        # Backbone components
        self.conv1 = base_resnet.conv1
        self.bn1 = base_resnet.bn1
        self.relu = base_resnet.relu
        self.maxpool = base_resnet.maxpool
        self.layer1 = base_resnet.layer1
        self.layer2 = base_resnet.layer2
        self.layer3 = base_resnet.layer3
        self.layer4 = base_resnet.layer4
        self.avgpool = base_resnet.avgpool

        # Freeze early layers: conv1, bn1, layer1, layer2, layer3
        frozen_modules = [
            self.conv1,
            self.bn1,
            self.layer1,
            self.layer2,
            self.layer3
        ]
        for module in frozen_modules:
            for param in module.parameters():
                param.requires_grad = False

        # Verify layer4 is trainable
        for param in self.layer4.parameters():
            param.requires_grad = True

        # Feature dimension after ResNet50 avgpool is 2048
        feature_dim = 2048

        # Dual Head 1: PSD Head
        # Dropout(0.4) -> Linear(2048, 256) -> BatchNorm1d -> ReLU -> Dropout(0.3) -> Linear(256, num_bins) -> Softmax
        self.psd_head = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(feature_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_bins),
            nn.Softmax(dim=-1)
        )

        # Dual Head 2: Alpha Head (Uncertainty attenuation parameter)
        # Dropout(0.3) -> Linear(2048, 64) -> ReLU -> Linear(64, 1) -> Sigmoid
        self.alpha_head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(feature_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            # Ensure early frozen layers stay in eval mode
            self.conv1.eval()
            self.bn1.eval()
            self.layer1.eval()
            self.layer2.eval()
            self.layer3.eval()
        return self

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract global feature vector."""
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input image tensor of shape [Batch, 3, H, W]
            
        Returns:
            pred_psd: Predicted sieve fraction distribution of shape [Batch, num_bins]
            alpha: Predicted uncertainty attenuation parameter of shape [Batch, 1]
        """
        features = self.forward_features(x)
        pred_psd = self.psd_head(features)
        alpha = self.alpha_head(features)
        return pred_psd, alpha

    def print_trainable_status(self):
        """Displays number of trainable vs frozen parameters."""
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.parameters() if not p.requires_grad)
        total = trainable + frozen
        print(f"Total Parameters:     {total:,}")
        print(f"Trainable Parameters: {trainable:,} ({trainable/total*100:.2f}%)")
        print(f"Frozen Parameters:    {frozen:,} ({frozen/total*100:.2f}%)")
