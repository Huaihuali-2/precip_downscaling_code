"""Nested U-Net backbone and residual EDM downscaler."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class TimeEmbedding(nn.Module):
    """Time step embedding module (prepared for diffusion)"""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        
    def forward(self, time: torch.Tensor) -> torch.Tensor:
        """Args:
            time: (B,) time step tensor
        Returns:
            (B, dim) time embedding"""
        device = time.device
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000.0)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = time[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


def _make_norm(norm_type: str, num_channels: int) -> nn.Module:
    """Create a normalization layer based on type string."""
    if norm_type == 'group':
        num_groups = min(32, num_channels)
        while num_channels % num_groups != 0 and num_groups > 1:
            num_groups -= 1
        return nn.GroupNorm(num_groups, num_channels)
    return nn.BatchNorm2d(num_channels)


class ConvBlock(nn.Module):
    """Basic convolution block"""
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: Optional[int] = None,
        use_time_emb: bool = False,
        norm_type: str = 'batch',
    ):
        super().__init__()
        self.use_time_emb = use_time_emb
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = _make_norm(norm_type, out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = _make_norm(norm_type, out_channels)
        
        if use_time_emb and time_emb_dim is not None:
            self.time_proj = nn.Linear(time_emb_dim, out_channels)
        
    def forward(self, x: torch.Tensor, time_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = F.relu(self.norm1(self.conv1(x)))
        
        if self.use_time_emb and time_emb is not None:
            time_emb = self.time_proj(time_emb)
            time_emb = time_emb[:, :, None, None]
            x = x + time_emb
        
        x = F.relu(self.norm2(self.conv2(x)))
        return x


class NestedUNet(nn.Module):
    """
    RainUNet++: lightweight UNet++ regression backbone (paper).

    Nested skip connections for multi-scale encoder–decoder fusion.
    Default depth=3 and base_channels=48 (reduced vs full CorrDiff).
    Optional time embedding for the diffusion / PrecipDiff stage.
    """
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 48,
        depth: int = 3,
        use_time_emb: bool = False,
        time_emb_dim: int = 128,
        norm_type: str = 'batch',
    ):
        """Args:
            in_channels: number of input channels
            out_channels: Number of output channels
            base_channels: number of base channels (default 48 in the paper)
            depth: network depth (paper default 3)
            use_time_emb: whether to use time embedding (for diffusion)
            time_emb_dim: time embedding dimension
            norm_type: normalization type ('batch' or 'group')"""
        super().__init__()
        self.depth = depth
        self.use_time_emb = use_time_emb
        self.out_channels = out_channels
        
        if use_time_emb:
            self.time_embed = TimeEmbedding(time_emb_dim)
        else:
            self.time_embed = None
        
        self.encoder = nn.ModuleList()
        for i in range(depth):
            in_ch = in_channels if i == 0 else base_channels * (2 ** (i - 1))
            out_ch = base_channels * (2 ** i)
            self.encoder.append(
                ConvBlock(in_ch, out_ch, time_emb_dim, use_time_emb, norm_type)
            )
        
        self.nodes = nn.ModuleList()
        for i in range(depth):
            level_nodes = nn.ModuleList()
            for j in range(depth - i):
                if i == 0:
                    in_ch = base_channels * (2 ** j)
                else:
                    left_ch = base_channels * (2 ** (j - 1)) if j > 0 else 0
                    down_ch = base_channels * (2 ** j)
                    right_down_ch = base_channels * (2 ** j) if j < depth - i else 0
                    in_ch = left_ch + down_ch + right_down_ch
                
                out_ch = base_channels * (2 ** j)
                level_nodes.append(
                    ConvBlock(in_ch, out_ch, time_emb_dim, use_time_emb, norm_type)
                )
            self.nodes.append(level_nodes)
        
        self.upsample_layers = {}
        for i in range(1, depth):
            for j in range(depth - i):
                key = (i, j)
                self.upsample_layers[key] = nn.Sequential(
                    nn.ConvTranspose2d(
                        base_channels * (2 ** (j + 1)),
                        base_channels * (2 ** j),
                        kernel_size=2,
                        stride=2
                    ),
                    _make_norm(norm_type, base_channels * (2 ** j))
                )
        self.upsample_layers = nn.ModuleDict({
            f"{i}_{j}": layer for (i, j), layer in self.upsample_layers.items()
        })
        
        # final output layer
        self.final_conv = nn.Conv2d(base_channels, out_channels, 1)
        
    def forward(
        self,
        x: torch.Tensor,
        time: Optional[torch.Tensor] = None,
        return_latent: bool = False,
    ) -> torch.Tensor:
        """Args:
            x: (B, C, H, W) input image
            time: (B,) optional time step (for diffusion)
            return_latent: whether to return intermediate layer features (used for latent space regularization)
        Returns:
            If return_latent=False: (B, out_channels, H, W) output image
            if return_latent=True: (output, latent_features)
                - output: (B, out_channels, H, W) output image
                - latent_features: (B, C_latent, H_latent, W_latent) middle layer features"""
        # time embedding
        time_emb = None
        if self.use_time_emb and time is not None:
            time_emb = self.time_embed(time)
        
        # Encoder path
        encoder_features = []
        for i, encoder_block in enumerate(self.encoder):
            x = encoder_block(x, time_emb)
            encoder_features.append(x)
            if i < self.depth - 1:
                x = F.max_pool2d(x, 2)
        
        # UNet++ dense connections
        # Construct the feature map: nodes[i][j] represents the j-th node of the i-th layer
        node_outputs = []
        
        for i in range(self.depth):
            level_outputs = []
            for j in range(self.depth - i):
                if i == 0:
                    # The lowest level: using encoder features
                    node_input = encoder_features[j]
                else:
                    # Upper layer: concatenate features from multiple sources
                    inputs = []
                    # From the left (previous node on the same level) - the spatial size of this node is the target size
                    target_h, target_w = None, None
                    if j > 0:
                        left_input = level_outputs[j - 1]
                        inputs.append(left_input)
                        target_h, target_w = left_input.shape[2], left_input.shape[3]
                    
                    # From below (lower corresponding node) - may need to be upsampled to target size
                    down_input = node_outputs[i - 1][j]
                    if target_h is not None and target_w is not None:
                        # If the target size has been determined and the sizes of the nodes below are different, upsampling is required.
                        if down_input.shape[2] != target_h or down_input.shape[3] != target_w:
                            down_input = F.interpolate(
                                down_input, 
                                size=(target_h, target_w), 
                                mode='bilinear', 
                                align_corners=False
                            )
                    else:
                        # If there is no target size yet, use the size of the node below as the target
                        target_h, target_w = down_input.shape[2], down_input.shape[3]
                    inputs.append(down_input)
                    
                    # From the lower right (the next node in the lower layer, upsampling is required)
                    # Condition: j < depth - i and j + 1 < len(node_outputs[i - 1])
                    if j < self.depth - i and j + 1 < len(node_outputs[i - 1]):
                        key = f"{i}_{j}"
                        if key in self.upsample_layers:
                            right_down_input = self.upsample_layers[key](
                                node_outputs[i - 1][j + 1]
                            )
                            # Make sure the space size of the lower right node is consistent with the target size
                            if right_down_input.shape[2] != target_h or right_down_input.shape[3] != target_w:
                                right_down_input = F.interpolate(
                                    right_down_input,
                                    size=(target_h, target_w),
                                    mode='bilinear',
                                    align_corners=False
                                )
                            inputs.append(right_down_input)
                    
                    node_input = torch.cat(inputs, dim=1) if len(inputs) > 0 else node_outputs[i - 1][j]
                
                # through node
                node_output = self.nodes[i][j](node_input, time_emb)
                level_outputs.append(node_output)
            
            node_outputs.append(level_outputs)
        
        # Use the topmost and leftmost node as the final feature
        final_feature = node_outputs[-1][0]
        
        # Extracting intermediate layer features for latent space regularization
        # Select features for the middle layer of the encoder (e.g. second layer)
        latent_features = None
        if return_latent and len(encoder_features) > 1:
            # Use features from the second layer of the encoder as latent features
            latent_features = encoder_features[min(1, len(encoder_features) - 1)]
        
        # final output
        output = self.final_conv(final_feature)
        
        if return_latent:
            return output, latent_features
        else:
            return output




import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

SQRT_MAX = 181.01657104492188  # NIMROD sqrt-normalization upper bound (training-set stats)

def mmh_to_normalized(mmh: float) -> float:
    """Convert precipitation rate (mm/h) to normalized [-1, 1] space."""
    return 2.0 * math.sqrt(mmh * 32.0) / SQRT_MAX - 1.0


# ---------------------------------------------------------------------------
# EDM Preconditioning Wrapper
# ---------------------------------------------------------------------------

class EDMPrecond(nn.Module):
    """
    EDM preconditioning wrapper (Karras et al., 2022).

    Wraps a raw backbone network F_θ and applies input/output scaling so that
    the combined output D(x; σ) is an estimate of the clean signal x_0:

        D(x; σ) = c_skip(σ) · x + c_out(σ) · F_θ(c_in(σ) · x; c_noise(σ))

    This keeps the backbone's internal activations well-conditioned regardless
    of σ, which is the single most important design choice in EDM.
    """

    def __init__(self, backbone: nn.Module, sigma_data: float = 0.5):
        super().__init__()
        self.backbone = backbone
        self.sigma_data = sigma_data

    @property
    def out_channels(self):
        return self.backbone.out_channels

    def forward(
        self,
        x: torch.Tensor,
        sigma: torch.Tensor,
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x:         noisy input  (B, C_out, H, W)  — the noisy residual
            sigma:     noise level  (B,) or (B,1,1,1)
            condition: conditioning (B, C_cond, H, W)  — [y_mean, lr_up] etc.
        Returns:
            denoised:  (B, C_out, H, W) — estimate of clean residual x_0
        """
        sigma = sigma.view(-1, 1, 1, 1) if sigma.ndim == 1 else sigma
        sd = self.sigma_data

        c_skip = sd ** 2 / (sigma ** 2 + sd ** 2)
        c_out = sigma * sd / (sigma ** 2 + sd ** 2).sqrt()
        c_in = 1.0 / (sigma ** 2 + sd ** 2).sqrt()
        c_noise = sigma.flatten().log() / 4.0

        net_input = c_in * x
        if condition is not None:
            net_input = torch.cat([net_input, condition], dim=1)

        F_out = self.backbone(net_input, c_noise)
        denoised = c_skip * x + c_out * F_out
        return denoised


# ---------------------------------------------------------------------------
# Main Model
# ---------------------------------------------------------------------------

class ResidualEDM(nn.Module):
    """Lightweight CorrDiff model (v2)
    - regression_net: UNet++ with BatchNorm (unchanged, loads existing weights)
    - diffusion_net: UNet++ with GroupNorm + EDM preconditioning (new)"""

    def __init__(
        self,
        in_channels: int = 54,
        out_channels: int = 1,
        base_channels: int = 48,
        depth: int = 3,
        img_resolution: Tuple[int, int] = (1372, 1012),
        lr_resolution: Tuple[int, int] = (50, 57),
        use_time_emb: bool = True,
        time_emb_dim: int = 128,
        hr_mean_conditioning: bool = True,
        sigma_data: float = 0.5,
    ):
        super().__init__()
        self.hr_mean_conditioning = hr_mean_conditioning
        self.img_resolution = img_resolution
        self.lr_resolution = lr_resolution
        self.sigma_data = sigma_data

        # --- Regression net (Stage 1): BatchNorm, no time embedding ---
        self.regression_net = NestedUNet(
            in_channels=out_channels + in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
            use_time_emb=False,
            norm_type='batch',
        )

        # --- Diffusion backbone (Stage 2): GroupNorm + time embedding ---
        if hr_mean_conditioning:
            cond_channels = in_channels + out_channels
        else:
            cond_channels = in_channels

        diffusion_backbone = NestedUNet(
            in_channels=out_channels + cond_channels,  # c_in·x + condition
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
            use_time_emb=use_time_emb,
            time_emb_dim=time_emb_dim,
            norm_type='group',
        )

        # Wrap with EDM preconditioning
        self.diffusion_net = EDMPrecond(diffusion_backbone, sigma_data=sigma_data)

    # ------------------------------------------------------------------
    # Stage 1: Regression
    # ------------------------------------------------------------------

    def regression_step(
        self,
        img_lr: torch.Tensor,
    ) -> torch.Tensor:
        """Regression step: predict conditional mean y_mean
        Args:
            img_lr: (B, C_in, H_lr, W_lr)
        Returns:
            y_mean: (B, C_out, H_hr, W_hr)"""
        batch_size = img_lr.shape[0]
        h_hr, w_hr = self.img_resolution

        img_lr_up = F.interpolate(img_lr, size=(h_hr, w_hr),
                                  mode='bilinear', align_corners=False)
        zero_input = torch.zeros(
            (batch_size, self.regression_net.out_channels, h_hr, w_hr),
            dtype=img_lr.dtype, device=img_lr.device,
        )
        x = torch.cat([zero_input, img_lr_up], dim=1)
        return self.regression_net(x)

    # ------------------------------------------------------------------
    # Stage 2: Build condition tensor (shared by loss & sampler)
    # ------------------------------------------------------------------

    def _build_condition(
        self,
        img_lr: torch.Tensor,
        y_mean: torch.Tensor,
    ) -> torch.Tensor:
        h_hr, w_hr = self.img_resolution
        img_lr_up = F.interpolate(img_lr, size=(h_hr, w_hr),
                                  mode='bilinear', align_corners=False)
        if self.hr_mean_conditioning:
            return torch.cat([y_mean, img_lr_up], dim=1)
        return img_lr_up

    # ------------------------------------------------------------------
    # Convenience forward (backward-compatible for regression-only use)
    # ------------------------------------------------------------------

    def forward(
        self,
        img_lr: torch.Tensor,
        mode: str = "regression",
        **kwargs,
    ) -> torch.Tensor:
        if mode == "regression":
            return self.regression_step(img_lr)
        raise ValueError(
            f"mode={mode!r} not supported in forward(); "
            "use EDMDiffusionLoss for training and sample_edm for inference."
        )


# ---------------------------------------------------------------------------
# EDM Diffusion Loss (t-EDM objective, Eqs. 5–6)
# ---------------------------------------------------------------------------

class EDMDiffusionLoss:
    """
    PrecipDiff residual diffusion loss with EDM weighting and optional t-EDM noise.

    L_t-EDM = E[ w(σ) || D_θ(x_t, ŷ_mean, y_LR, σ) - y_resid ||² ]
    with x_t = y_resid + σ · ε / √κ  (κ ~ χ²(ν)/ν; ν=5 in the paper).
    """

    def __init__(
        self,
        regression_net: nn.Module,
        P_mean: float = -1.2,
        P_std: float = 1.2,
        sigma_data: float = 0.5,
        hr_mean_conditioning: bool = True,
        img_resolution: Tuple[int, int] = (1372, 1012),
        student_t_nu: float = 5.0,
        **kwargs,
    ):
        # kwargs absorbed for compatibility with older training scripts
        self.regression_net = regression_net
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data
        self.hr_mean_conditioning = hr_mean_conditioning
        self.img_resolution = img_resolution
        self.student_t_nu = student_t_nu

    def forward(
        self,
        diffusion_net: EDMPrecond,
        img_clean: torch.Tensor,
        img_lr: torch.Tensor,
        return_details: bool = False,
    ):
        B = img_clean.shape[0]
        device = img_clean.device
        h_hr, w_hr = img_clean.shape[2:]

        img_lr_up = F.interpolate(
            img_lr, size=(h_hr, w_hr), mode="bilinear", align_corners=False
        )
        with torch.no_grad():
            zero_in = torch.zeros_like(img_clean)
            y_mean = self.regression_net(torch.cat([zero_in, img_lr_up], dim=1))

        x_0 = img_clean - y_mean

        rnd = torch.randn([B, 1, 1, 1], device=device)
        sigma = (rnd * self.P_std + self.P_mean).exp()

        sd = self.sigma_data
        weight = (sigma ** 2 + sd ** 2) / (sigma * sd) ** 2

        eps = torch.randn_like(x_0)
        if self.student_t_nu > 0:
            nu = self.student_t_nu
            kappa = torch.distributions.Chi2(nu).sample([B]).to(device) / nu
            kappa = kappa.view(B, 1, 1, 1).clamp(min=1e-3)
            x_t = x_0 + sigma * eps / kappa.sqrt()
        else:
            kappa = None
            x_t = x_0 + sigma * eps

        if self.hr_mean_conditioning:
            cond = torch.cat([y_mean, img_lr_up], dim=1)
        else:
            cond = img_lr_up

        D_out = diffusion_net(x_t, sigma, condition=cond)
        loss = (weight * ((D_out - x_0) ** 2)).mean()

        if return_details:
            details = {
                "total_loss": loss.item(),
                "loss_edm": loss.item(),
                "loss_fa": 0.0,
                "loss_fss": 0.0,
                "loss_asym": 0.0,
                "sigma_min": sigma.min().item(),
                "sigma_max": sigma.max().item(),
                "sigma_mean": sigma.mean().item(),
                "weight_mean": weight.mean().item(),
                "residual_std": x_0.std().item(),
                "denoised_std": D_out.std().item(),
                "student_t_nu": self.student_t_nu,
            }
            if kappa is not None:
                details["kappa_mean"] = kappa.mean().item()
                details["kappa_min"] = kappa.min().item()
            return loss, details
        return loss


# ---------------------------------------------------------------------------
# EDM Euler Sampler (multi-step reverse diffusion)
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# EDM Euler Sampler (multi-step reverse diffusion)
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_edm(
    diffusion_net: EDMPrecond,
    condition: torch.Tensor,
    shape: Tuple[int, ...],
    num_steps: int = 32,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    rho: float = 7.0,
    S_churn: float = 0.0,
    S_min: float = 0.0,
    S_max: float = float('inf'),
    S_noise: float = 1.0,
    device: torch.device = None,
    seed: Optional[int] = None,
    cfg_scale: float = 1.0,
    student_t_nu: float = 5.0,
) -> torch.Tensor:
    """
    EDM sampler (Karras et al., 2022) with paper inference schedule:
        σ_max ≈ 80, σ_min ≈ 0.002, ρ = 7.

    When student_t_nu > 0 (paper: ν=5), initial latent / churn noise use
    Student-t (ε/√κ) following t-EDM; set ν=0 for Gaussian EDM.
    """
    if device is None:
        device = condition.device
    if seed is not None:
        torch.manual_seed(seed)

    use_cfg = (cfg_scale != 1.0)
    if use_cfg:
        cond_null = torch.zeros_like(condition)

    def _sample_student_t(sz):
        """Draw a sample from multivariate Student-t: ε / √κ."""
        eps = torch.randn(sz, device=device)
        kappa = torch.distributions.Chi2(student_t_nu).sample([sz[0]]).to(device)
        kappa = (kappa / student_t_nu).view(sz[0], 1, 1, 1).clamp(min=1e-3)
        return eps / kappa.sqrt()

    # Build sigma schedule (decreasing)
    step_indices = torch.arange(num_steps, dtype=torch.float64, device=device)
    t_steps = (
        sigma_max ** (1 / rho)
        + step_indices / (num_steps - 1)
        * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])
    t_steps = t_steps.float()

    # Initial sample: x_T ~ t_ν(0, σ_max² I) or N(0, σ_max² I)
    if student_t_nu > 0:
        x = t_steps[0] * _sample_student_t(shape)
    else:
        x = t_steps[0] * torch.randn(shape, device=device)

    for i in range(num_steps):
        sigma_cur = t_steps[i]
        sigma_next = t_steps[i + 1]

        # Optional stochastic churn
        gamma = min(S_churn / num_steps, math.sqrt(2.0) - 1)
        if S_min <= sigma_cur <= S_max:
            sigma_hat = sigma_cur + gamma * sigma_cur
        else:
            sigma_hat = sigma_cur
            gamma = 0.0

        if gamma > 0:
            if student_t_nu > 0:
                eps_churn = S_noise * _sample_student_t(x.shape)
            else:
                eps_churn = S_noise * torch.randn_like(x)
            x = x + (sigma_hat ** 2 - sigma_cur ** 2).sqrt() * eps_churn

        sigma_batch = sigma_hat.expand(shape[0])

        if use_cfg:
            denoised_cond = diffusion_net(x, sigma_batch, condition=condition)
            denoised_uncond = diffusion_net(x, sigma_batch, condition=cond_null)
            denoised = denoised_uncond + cfg_scale * (denoised_cond - denoised_uncond)
        else:
            denoised = diffusion_net(x, sigma_batch, condition=condition)

        # Euler step
        d_cur = (x - denoised) / sigma_hat

        if sigma_next > 0:
            x = x + (sigma_next - sigma_hat) * d_cur
        else:
            x = denoised

    return x


# ---------------------------------------------------------------------------
# EMA (Exponential Moving Average)
# ---------------------------------------------------------------------------

class EMA:
    """Maintains an exponential moving average of model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = {k: v.clone().detach()
                       for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: nn.Module):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v, alpha=1 - self.decay)

    def apply(self, model: nn.Module):
        """Copy shadow params into model (for inference)."""
        model.load_state_dict(self.shadow, strict=False)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, state_dict):
        self.shadow = {k: v.clone() for k, v in state_dict.items()}
