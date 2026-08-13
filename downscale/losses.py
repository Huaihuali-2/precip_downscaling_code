"""
Regression objectives for the deterministic stage.

Total regression objective (Eq. 3):
    L_reg = λ_H * L_WH + λ_z * L_latent + λ_l * L_lowres

Paper defaults: λ_H=1.0, λ_z=0.1, λ_l=0.3, Huber δ=1.0.
"""

from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedHuberLoss(nn.Module):
    """
    Weighted Huber loss L_WH (Eq. 4):

        L_WH = sum_i w(y_i) * ℓ_H(ŷ_mean,i - y_i) / sum_i w(y_i)

    where ℓ_H(e) = 0.5 e^2 if |e| ≤ δ, else δ(|e| - 0.5 δ), with δ=1.0.
    Pixel weights w(y_i) are assigned by precipitation intensity bins.
    """

    def __init__(
        self,
        thresholds: list = None,
        weights: Optional[list] = None,
        beta: float = 0.5,
        delta: float = 1.0,
        auto_calculate: bool = True,
    ):
        super().__init__()
        if thresholds is None:
            thresholds = [0.2, 1.0, 4.0]
        self.register_buffer(
            "thresholds", torch.tensor(sorted(thresholds), dtype=torch.float32)
        )
        self.delta = delta
        self.beta = beta
        self.auto_calculate = auto_calculate

        if weights is None:
            weights_tensor = torch.tensor([0.5, 1.0, 3.0, 8.0], dtype=torch.float32)
        else:
            weights_tensor = torch.tensor(weights, dtype=torch.float32)
        self.register_buffer("weights", weights_tensor)
        self.bin_proportions = None

    def calculate_weights_from_data(self, targets: torch.Tensor):
        """Estimate bin weights from a batch: w_k ∝ (1/p_k)^β, then normalize."""
        r = targets.flatten()
        thresholds = self.thresholds.to(targets.device)
        bin_counts = torch.zeros(4, device=targets.device)
        bin_counts[0] = (r < thresholds[0]).sum().float()
        bin_counts[1] = ((r >= thresholds[0]) & (r < thresholds[1])).sum().float()
        bin_counts[2] = ((r >= thresholds[1]) & (r < thresholds[2])).sum().float()
        bin_counts[3] = (r >= thresholds[2]).sum().float()

        pk = bin_counts / bin_counts.sum().clamp(min=1.0)
        pk = torch.clamp(pk, min=1e-8)
        wk = (1.0 / pk) ** self.beta
        wk = wk / (pk * wk).sum()
        self.weights.data = wk.to(self.weights.device)
        self.bin_proportions = pk
        return wk, pk

    def get_weight_for_pixel(self, value: torch.Tensor) -> torch.Tensor:
        if not isinstance(value, torch.Tensor):
            value = torch.tensor(value, dtype=torch.float32)
        device = value.device
        thresholds = self.thresholds.to(device)
        weights = self.weights.to(device)
        bin_mask = torch.zeros_like(value, dtype=torch.long, device=device)
        bin_mask[value < thresholds[0]] = 0
        bin_mask[(value >= thresholds[0]) & (value < thresholds[1])] = 1
        bin_mask[(value >= thresholds[1]) & (value < thresholds[2])] = 2
        bin_mask[value >= thresholds[2]] = 3
        return weights[bin_mask]

    def huber_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        error = pred - target
        abs_error = torch.abs(error)
        quadratic = torch.clamp(abs_error, max=self.delta)
        linear = abs_error - quadratic
        return 0.5 * quadratic ** 2 + self.delta * linear

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        update_weights: bool = False,
    ) -> torch.Tensor:
        if update_weights and self.auto_calculate:
            self.calculate_weights_from_data(target)
        pixel_weights = self.get_weight_for_pixel(target)
        huber = self.huber_loss(pred, target)
        return (pixel_weights * huber).sum() / pixel_weights.sum().clamp(min=1e-8)


class LatentRegularization(nn.Module):
    """Encoder latent regularization (variance + off-diagonal covariance)."""

    def __init__(self, variance_weight: float = 1.0, covariance_weight: float = 1.0):
        super().__init__()
        self.variance_weight = variance_weight
        self.covariance_weight = covariance_weight

    def variance_regularization(self, z: torch.Tensor) -> torch.Tensor:
        channel_var = z.var(dim=[2, 3])
        return torch.exp(-channel_var).mean()

    def covariance_regularization(self, z: torch.Tensor) -> torch.Tensor:
        B, C, H, W = z.shape
        z_flat = z.view(B, C, H * W)
        cov_loss = 0.0
        for b in range(B):
            z_b = z_flat[b] - z_flat[b].mean(dim=1, keepdim=True)
            cov = torch.mm(z_b, z_b.t()) / max(H * W - 1, 1)
            off = cov - torch.diag(torch.diag(cov))
            cov_loss = cov_loss + (off ** 2).mean()
        return cov_loss / B

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return (
            self.variance_weight * self.variance_regularization(z)
            + self.covariance_weight * self.covariance_regularization(z)
        )


class CombinedRegressionLoss(nn.Module):
    """
    RainUNet++ regression loss (Eq. 3):

        L_reg = λ_H * L_WH + λ_z * L_latent + λ_l * L_lowres
    """

    def __init__(
        self,
        lambda_huber: float = 1.0,
        lambda_z: float = 0.1,
        lambda_lowres: float = 0.3,
        thresholds: list = None,
        weights: Optional[list] = None,
        beta: float = 0.5,
        delta: float = 1.0,
        auto_calculate_weights: bool = True,
        lowres_scales: Optional[List[int]] = None,
        lowres_loss_type: str = "huber",
        lowres_beta: float = 0.5,
        variance_weight: float = 1.0,
        covariance_weight: float = 1.0,
        **kwargs,
    ):
        # kwargs accepted for backward compatibility with older training scripts
        super().__init__()
        if thresholds is None:
            thresholds = [0.2, 1.0, 4.0]
        if lowres_scales is None:
            lowres_scales = [4, 8]

        self.lambda_huber = lambda_huber
        self.lambda_z = lambda_z
        self.lambda_lowres = lambda_lowres
        self.lowres_scales = lowres_scales
        self.lowres_loss_type = lowres_loss_type
        self.lowres_beta = lowres_beta

        self.weighted_huber = WeightedHuberLoss(
            thresholds=thresholds,
            weights=weights,
            beta=beta,
            delta=delta,
            auto_calculate=auto_calculate_weights,
        )
        self.latent_reg = LatentRegularization(
            variance_weight=variance_weight,
            covariance_weight=covariance_weight,
        )

    def set_epoch(self, epoch: int):
        """No-op kept for compatibility with training loops."""
        pass

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        latent_features: Optional[torch.Tensor] = None,
        update_weights: bool = False,
    ) -> Tuple[torch.Tensor, dict]:
        huber_loss = self.weighted_huber(pred, target, update_weights=update_weights)

        latent_loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        if latent_features is not None and self.lambda_z > 0:
            latent_loss = self.latent_reg(latent_features)

        lowres_loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        if self.lambda_lowres > 0 and self.lowres_scales:
            scale_losses = []
            for scale in self.lowres_scales:
                pred_lr = F.avg_pool2d(pred, kernel_size=scale, stride=scale)
                target_lr = F.avg_pool2d(target, kernel_size=scale, stride=scale)
                if self.lowres_loss_type == "l1":
                    scale_losses.append(F.l1_loss(pred_lr, target_lr))
                else:
                    diff = pred_lr - target_lr
                    abs_diff = diff.abs()
                    scale_losses.append(
                        torch.where(
                            abs_diff < self.lowres_beta,
                            0.5 * diff ** 2 / self.lowres_beta,
                            abs_diff - 0.5 * self.lowres_beta,
                        ).mean()
                    )
            lowres_loss = torch.stack(scale_losses).mean()

        total = (
            self.lambda_huber * huber_loss
            + self.lambda_z * latent_loss
            + self.lambda_lowres * lowres_loss
        )
        loss_dict = {
            "huber_loss": float(huber_loss.detach()),
            "huber_weight": self.lambda_huber,
            "latent_loss": float(latent_loss.detach()),
            "lowres_loss": float(lowres_loss.detach()),
            "lowres_weight": self.lambda_lowres,
            "total_loss": float(total.detach()),
        }
        return total, loss_dict
