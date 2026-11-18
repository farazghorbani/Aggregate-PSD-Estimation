import math
from typing import Dict, Tuple
import torch
import torch.nn as nn


class UncertaintyHellingerLoss(nn.Module):
    """
    Uncertainty-Aware Hellinger Distance Loss for Discrete Probability Distributions.
    
    Formula:
        Loss = (1 - alpha) * Hellinger(pred, true) - log(1 - alpha + eps)
        
    where:
        Hellinger(pred, true) = (1 / sqrt(2)) * sqrt(sum((sqrt(pred_i) - sqrt(true_i))^2))
        alpha in [0, 1) is the predicted uncertainty parameter.

    Note: All computations are strictly performed in FP32 (float) with eps=1e-6
    to guarantee numerical stability under mixed precision (AMP).
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.inv_sqrt2 = 1.0 / math.sqrt(2.0)

    def hellinger_distance(
        self,
        pred: torch.Tensor,
        true: torch.Tensor
    ) -> torch.Tensor:
        """
        Computes the Hellinger distance between two discrete distributions in FP32.
        """
        # Ensure FP32 precision
        p = pred.float()
        q = true.float()

        sqrt_pred = torch.sqrt(torch.clamp(p, min=self.eps))
        sqrt_true = torch.sqrt(torch.clamp(q, min=self.eps))
        diff_sq = (sqrt_pred - sqrt_true) ** 2
        sum_sq = torch.sum(diff_sq, dim=-1, keepdim=True)
        h_dist = self.inv_sqrt2 * torch.sqrt(torch.clamp(sum_sq, min=self.eps))
        return h_dist

    def forward(
        self,
        pred: torch.Tensor,
        true: torch.Tensor,
        alpha: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Computes total loss and metrics in FP32.
        
        Args:
            pred: Predicted PSD distribution [Batch, num_bins]
            true: Ground truth PSD distribution [Batch, num_bins]
            alpha: Predicted uncertainty parameter [Batch, 1]
        """
        # Explicitly cast to float32 to prevent float16 underflow/overflow in sqrt & log
        pred = pred.float()
        true = true.float()
        alpha = alpha.float()

        if alpha.ndim == 1:
            alpha = alpha.unsqueeze(-1)

        # Clamp alpha slightly away from 1.0 to prevent log(0)
        alpha = torch.clamp(alpha, min=0.0, max=1.0 - self.eps)

        h_dist = self.hellinger_distance(pred, true)

        # Attenuation term: (1 - alpha) * Hellinger(pred, true)
        attenuated_error = (1.0 - alpha) * h_dist

        # Regularizer penalty: -log(1 - alpha + eps)
        uncertainty_penalty = -torch.log(torch.clamp(1.0 - alpha, min=self.eps))

        sample_loss = attenuated_error + uncertainty_penalty
        total_loss = torch.mean(sample_loss)

        metrics = {
            "loss": total_loss.item(),
            "hellinger": torch.mean(h_dist).item(),
            "attenuated_error": torch.mean(attenuated_error).item(),
            "uncertainty_penalty": torch.mean(uncertainty_penalty).item(),
            "alpha": torch.mean(alpha).item()
        }

        return total_loss, metrics
