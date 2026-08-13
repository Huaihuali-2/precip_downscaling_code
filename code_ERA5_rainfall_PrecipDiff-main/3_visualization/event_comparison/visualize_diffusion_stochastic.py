"""LightweightCorrDiff Diffusion model randomness visualization script

Show the difference in prediction results of the same sample under different sigma_init sampling

Supports three sampling modes:
1. Truncated distribution sampling (truncated): Sample from the training distribution, but limit sigma <= sigma_cap
2. Percentile sampling: use specific percentiles of the training distribution (such as P20, P50, P80)
3. Sigma sweep (sweep): scan a series of fixed sigma values and draw the RMSE/MAE/Corr curve

Purpose: Demonstrate the stochasticity of the diffusion model while avoiding image quality problems caused by extreme sigma"""

import os
import sys
import argparse
from pathlib import Path
# Ensure 1_model and evaluation helpers are importable
_ROOT = Path(__file__).resolve().parents[2]
_EVAL = _ROOT / "2_evaluation"
sys.path.insert(0, str(_ROOT / "1_model"))
sys.path.insert(0, str(_EVAL / "common"))
sys.path.insert(0, str(_EVAL / "fss"))
sys.path.insert(0, str(_EVAL / "sal"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from typing import Optional, Tuple, List
import datetime as _dt

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import h5py
import torch
import torch.nn.functional as F

# Add project path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import local module
from unet_plus_plus import UNetPlusPlus

# sigma distribution parameters during training (must be consistent with the training script!)
# ChatGPT checkpoint A1: The most robust method is to read from checkpoint or config instead of manually writing constants
# Currently: Use hard-coded constants (need to ensure consistency with training)
# TODO: P_mean and P_std can be read from checkpoint's args in the future
P_MEAN = -2.0  # Modification: changed from 0.0 to -2.0, consistent with training (P_mean=-2.0 during training)
P_STD = 1.0    # Modification: changed from 1.2 to 1.0, consistent with training (P_std=1.0 during training)
SIGMA_MIN = 0.02  # Consistent with training (sigma_min=0.02 during training)


def create_rainfall_colormap():
    """Create a rainfall color map (Met Office scheme)"""
    levels = [0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
    colors_rgb = [
        [15/255, 31/255, 151/255],
        [2/255, 77/255, 178/255],
        [58/255, 108/255, 255/255],
        [5/255, 182/255, 5/255],
        [220/255, 205/255, 7/255],
        [255/255, 154/255, 0/255],
        [202/255, 49/255, 51/255],
        [255/255, 2/255, 255/255],
    ]
    cmap = colors.ListedColormap(colors_rgb)
    norm = colors.BoundaryNorm(levels, cmap.N)
    return cmap, norm, levels


def create_uncertainty_colormap():
    """Create uncertainty (standard deviation) color map"""
    levels = [0, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]
    colors_rgb = [
        [0/255, 0/255, 128/255],      # dark blue
        [0/255, 128/255, 255/255],    # light blue
        [0/255, 255/255, 255/255],    # blue
        [255/255, 255/255, 0/255],    # yellow
        [255/255, 128/255, 0/255],    # orange color
        [255/255, 0/255, 0/255],      # red
    ]
    cmap = colors.ListedColormap(colors_rgb)
    norm = colors.BoundaryNorm(levels, cmap.N)
    return cmap, norm, levels


def get_training_distribution_percentiles(n_samples: int = 100000):
    """Calculate each quantile of the training distribution
    
    Returns:
        dict: mapping of quantile names to sigma values"""
    rnd_normal = np.random.randn(n_samples)
    sigmas = np.exp(rnd_normal * P_STD + P_MEAN)
    sigmas = np.clip(sigmas, SIGMA_MIN, None)
    
    percentiles = {
        'P5': np.percentile(sigmas, 5),
        'P10': np.percentile(sigmas, 10),
        'P20': np.percentile(sigmas, 20),
        'P30': np.percentile(sigmas, 30),
        'P40': np.percentile(sigmas, 40),
        'P50': np.percentile(sigmas, 50),  # median
        'P60': np.percentile(sigmas, 60),
        'P70': np.percentile(sigmas, 70),
        'P80': np.percentile(sigmas, 80),
        'P90': np.percentile(sigmas, 90),
        'P95': np.percentile(sigmas, 95),
        'P99': np.percentile(sigmas, 99),
    }
    
    return percentiles


def sample_sigma_truncated(n_samples: int = 1, sigma_cap: float = None, seed: int = None) -> np.ndarray:
    """Sample sigma from a truncated training distribution
    
    Args:
        n_samples: number of samples
        sigma_cap: sigma upper limit (if None, no truncation)
        seed: random seed
    
    Returns:
        sigmas: array of sampled sigma values"""
    if seed is not None:
        np.random.seed(seed)
    
    sigmas = []
    max_attempts = n_samples * 100  # Prevent infinite loops
    attempts = 0
    
    while len(sigmas) < n_samples and attempts < max_attempts:
        rnd_normal = np.random.randn(1)
        sigma = np.exp(rnd_normal * P_STD + P_MEAN)[0]
        sigma = max(sigma, SIGMA_MIN)
        
        if sigma_cap is None or sigma <= sigma_cap:
            sigmas.append(sigma)
        
        attempts += 1
    
    # If the sampling is not enough, fill it directly with the upper limit value
    while len(sigmas) < n_samples:
        sigmas.append(sigma_cap if sigma_cap else SIGMA_MIN)
    
    return np.array(sigmas)


def sample_sigma_by_percentiles(percentile_list: List[int] = [20, 50, 80]) -> Tuple[np.ndarray, List[str]]:
    """Uses the specified quantile of the training distribution as the sigma value
    
    Args:
        percentile_list: list of percentile points (such as [20, 50, 80] represents P20, P50, P80)
    
    Returns:
        sigmas: array of sigma values
        labels: list of quantile labels"""
    all_percentiles = get_training_distribution_percentiles()
    
    sigmas = []
    labels = []
    
    for p in percentile_list:
        key = f'P{p}'
        if key in all_percentiles:
            sigmas.append(all_percentiles[key])
            labels.append(key)
        else:
            # If it is not among the precalculated quantiles, calculate it directly
            rnd_normal = np.random.randn(100000)
            all_sigmas = np.exp(rnd_normal * P_STD + P_MEAN)
            all_sigmas = np.clip(all_sigmas, SIGMA_MIN, None)
            sigma = np.percentile(all_sigmas, p)
            sigmas.append(sigma)
            labels.append(f'P{p}')
    
    return np.array(sigmas), labels


def generate_sigma_distribution_histogram(
    ax, 
    sampled_sigmas: List[float], 
    sigma_labels: List[str] = None,
    sigma_cap: float = None,
    n_samples: int = 100000
):
    """Plot a log10(sigma) histogram of the training distribution, with sampling points and cutoff lines marked
    
    Args:
        ax: matplotlib axes
        sampled_sigmas: list of sigma values sampled this time
        sigma_labels: sigma label list (such as ["P20", "P50", "P80"])
        sigma_cap: truncation upper limit (if any)
        n_samples: Number of samples used to generate the histogram"""
    # Generate complete training distribution samples
    np.random.seed(12345)  # Fixed seeds for consistency
    rnd_normal = np.random.randn(n_samples)
    sigma_samples = np.exp(rnd_normal * P_STD + P_MEAN)
    sigma_samples = np.clip(sigma_samples, SIGMA_MIN, None)
    log_sigma_samples = np.log10(sigma_samples)
    
    # Plot a complete distribution histogram
    ax.hist(log_sigma_samples, bins=50, density=True, alpha=0.7, color='steelblue', 
            edgecolor='none', label='Full p(σ)')
    
    # If there is truncation, display the truncated distribution in different colors
    if sigma_cap is not None:
        truncated_samples = sigma_samples[sigma_samples <= sigma_cap]
        if len(truncated_samples) > 0:
            log_truncated = np.log10(truncated_samples)
            # Display the truncated area in a semi-transparent overlay
            ax.axvspan(ax.get_xlim()[0], np.log10(sigma_cap), alpha=0.2, color='green', 
                      label=f'σ ≤ {sigma_cap:.2f}')
            # Label cutoff line
            ax.axvline(x=np.log10(sigma_cap), color='darkgreen', linestyle='-', linewidth=2, 
                      label=f'σ_cap={sigma_cap:.2f}')
    
    # Mark the sampled sigma value with a vertical line
    colors_list = ['red', 'orange', 'purple', 'cyan', 'magenta']
    for i, sigma in enumerate(sampled_sigmas):
        log_sigma = np.log10(sigma)
        color = colors_list[i % len(colors_list)]
        if sigma_labels and i < len(sigma_labels):
            label = f'{sigma_labels[i]}={sigma:.3f}'
        else:
            label = f'σ_{i+1}={sigma:.3f}'
        ax.axvline(x=log_sigma, color=color, linestyle='--', linewidth=2, label=label)
    
    ax.set_xlabel('log₁₀(σ)', fontsize=9)
    ax.set_ylabel('Density', fontsize=9)
    ax.set_title('Training σ Distribution', fontsize=10, fontweight='bold')
    ax.legend(fontsize=6, loc='upper right')
    ax.tick_params(axis='both', which='major', labelsize=8)
    ax.set_xlim(-3, 3)


def load_regression_net(checkpoint_path: str, device: str = 'cuda') -> torch.nn.Module:
    """Loading the regression network (UNetPlusPlus)"""
    print(f"Loading regression network from: {checkpoint_path}")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Regression checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    in_channels = 55
    out_channels = 1
    
    for key in state_dict.keys():
        if 'encoder.0.conv1.weight' in key:
            in_channels = state_dict[key].shape[1]
            break
    
    model = UNetPlusPlus(
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=48,
        depth=3,
        use_time_emb=False,
    )
    
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.to(device)
    
    print("Regression network loaded successfully")
    return model


def load_diffusion_net(checkpoint_path: str, device: str = 'cuda', hr_mean_conditioning: bool = True) -> torch.nn.Module:
    """Load Diffusion Network (UNetPlusPlus)"""
    print(f"Loading diffusion network from: {checkpoint_path}")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Diffusion checkpoint not found: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
    elif 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    else:
        state_dict = checkpoint
    
    if hr_mean_conditioning:
        in_channels = 1 + 54 + 1
    else:
        in_channels = 1 + 54
    
    out_channels = 1
    
    for key in state_dict.keys():
        if 'encoder.0.conv1.weight' in key:
            in_channels = state_dict[key].shape[1]
            break
    
    model = UNetPlusPlus(
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=48,
        depth=3,
        use_time_emb=True,
        time_emb_dim=128,
    )
    
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.to(device)
    
    print("Diffusion network loaded successfully")
    return model


def v_prediction_sample_with_sigma_init(
    diffusion_net: torch.nn.Module,
    regression_net: torch.nn.Module,
    img_lr: torch.Tensor,
    target_shape: Tuple[int, int],
    sigma_init: float,
    device: str = 'cuda',
    num_steps: int = 18,
    sigma_min: float = 0.02,  # Modification: changed from 0.002 to 0.02, consistent with training to avoid OOD
    rho: float = 7.0,
    seed: int = 42,
    hr_mean_conditioning: bool = True,
    eta: float = 0.0,  # New: DDIM eta parameter, used to add randomness (0.0=deterministic, 0.05-0.2=stochastic)
) -> torch.Tensor:
    """V-Prediction multi-step sampling using specified sigma_init
    
    Args:
        eta: DDIM randomness parameter. 0.0 means deterministic sampling, 0.05-0.2 means adding light randomness
        Note: eta will be automatically clamped to the [0, 1] range to prevent NaN from appearing in sqrt(1-eta^2)"""
    # ChatGPT Checkpoint B3: Enforcing the legal range of eta
    # Must ensure 0 <= eta <= 1, otherwise sqrt(1-eta^2) will be NaN
    # More robust: clamp to [0, 0.3] because engineering experience shows that 0.05-0.2 is commonly used and 1.0 usually degrades the mean
    eta = max(0.0, min(0.3, eta))  # Modification: changed from min(1.0) to min(0.3), more robust
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    
    batch_size = img_lr.shape[0]
    H, W = target_shape
    
    img_lr_upsampled = F.interpolate(
        img_lr, size=(H, W), mode='bilinear', align_corners=False
    )
    
    # ChatGPT checkpoint: UNet++ baseline must be completely consistent during inference
    # 1. Make sure regression_net is in eval() mode (disable dropout/BN updates)
    regression_net.eval()
    
    with torch.no_grad():
        zero_input = torch.zeros(batch_size, 1, H, W, device=device, dtype=img_lr.dtype)
        regression_input = torch.cat([zero_input, img_lr_upsampled], dim=1)
        y_mean = regression_net(regression_input)
        
        # ChatGPT checkpoint: ensure UNet++ output is not clip/threshold/masked
        # (Even a small clip will change the residual statistics and thus affect diffusion)
        # No clipping is performed here, the original output is maintained
    
    step_indices = torch.arange(num_steps, device=device, dtype=torch.float32)
    sigma_steps = (
        sigma_init ** (1 / rho)
        + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_init ** (1 / rho))
    ) ** rho
    sigma_steps = torch.cat([sigma_steps, torch.zeros(1, device=device)])
    
    # ChatGPT Checkpoint 3: Confirm the direction and boundaries of sigma_steps
    # Required: sigma_steps[0] == sigma_init, sigma_steps[-2] ≈ sigma_min, sigma_steps[-1] == 0
    assert torch.allclose(sigma_steps[0], torch.tensor(sigma_init, device=device)),\
        f"sigma_steps[0] ({sigma_steps[0].item():.4f}) != sigma_init ({sigma_init:.4f})"
    assert torch.allclose(sigma_steps[-2], torch.tensor(sigma_min, device=device), atol=1e-3),\
        f"sigma_steps[-2] ({sigma_steps[-2].item():.4f}) != sigma_min ({sigma_min:.4f})"
    assert sigma_steps[-1].item() == 0.0,\
        f"sigma_steps[-1] ({sigma_steps[-1].item():.4f}) != 0.0"
    assert torch.all(sigma_steps[:-1] >= sigma_steps[1:]),\
        "sigma_steps must strictly decrease monotonically"
    
    # Print the sigma_steps of the first few steps and the last few steps (ChatGPT suggestion: confirm the actual sampling range)
    if batch_size == 1:  # Only print when a single sample is used to avoid excessive output
        print(f"✅ sigma_steps boundary check passed:")
        print(f"      sigma_steps[0] = {sigma_steps[0].item():.4f}(Should be sigma_init={sigma_init:.4f})")
        print(f"      sigma_steps[-2] = {sigma_steps[-2].item():.4f}(Should be sigma_min={sigma_min:.4f})")
        print(f"      sigma_steps[-1] = {sigma_steps[-1].item():.4f}(should be 0.0)")
        print(f"Monotonically decreasing:{torch.all(sigma_steps[:-1] >= sigma_steps[1:]).item()}")
        print(f"sigma_steps first 5 steps:{sigma_steps[:5].cpu().numpy()}")
        print(f"sigma_steps 2 steps after:{sigma_steps[-2:].cpu().numpy()}")
    
    x_t = torch.randn(batch_size, 1, H, W, device=device, dtype=img_lr.dtype) * sigma_steps[0]
    
    if hr_mean_conditioning:
        condition = torch.cat([y_mean, img_lr_upsampled], dim=1)
    else:
        condition = img_lr_upsampled
    
    with torch.no_grad():
        for i in range(num_steps):
            sigma = sigma_steps[i]
            sigma_next = sigma_steps[i + 1]
            
            # ChatGPT Checkpoint 2: Confirm that the c_noise fed to the network for training/inference is exactly the same
            # During training: time = 500 + 250 * (log(sigma) - P_mean) / P_std
            # When reasoning: must use the same formula and the same P_MEAN/P_STD
            # ChatGPT checkpoint A1: P_mean / P_std of t = 500 + 250*(log(sigma)-P_mean)/P_std in reasoning
            # It must be confirmed that the P_MEAN/P_STD used during inference is consistent with that used during training
            # Currently: using hardcoded constants P_MEAN=-2.0, P_STD=1.0 (consistent with training)
            # TODO: The most robust approach in the future is to read from checkpoint or config instead of manually writing constants
            t = 500 + 250 * (torch.log(sigma.clamp(min=1e-8)) - P_MEAN) / P_STD
            t = t.clamp(0, 999)
            
            # ChatGPT checkpoint D6: batch_size check
            # If an inference is batch_size>1, you need to ensure that the batch dimensions of t are consistent
            # Current: t.expand(batch_size) ensures batch dimensions are consistent
            t = t.expand(batch_size)
            
            # Verification: Ensure that P_MEAN/P_STD during inference is consistent with training
            # P_mean=-2.0, P_std=1.0 during training, this value must also be used during inference
            
            net_input = torch.cat([x_t, condition], dim=1)
            v_hat = diffusion_net(net_input, t)
            
            # ChatGPT Checkpoint 13: Ensure that the sigma broadcast dimension is correct (B,1,1,1)
            sigma_expanded = sigma.view(1, 1, 1, 1) if sigma.dim() == 0 else sigma.view(-1, 1, 1, 1)
            assert sigma_expanded.shape == (batch_size, 1, 1, 1),\
                f"sigma_expanded shape {sigma_expanded.shape} != ({batch_size}, 1, 1, 1)"
            
            # ChatGPT checkpoint 1: v-prediction formula is consistent with training
            # During training: x_0_hat = (x_t - sigma * v_hat) / (1 + sigma^2)
            x_0_hat = (x_t - sigma_expanded * v_hat) / (1 + sigma_expanded ** 2)
            
            # ChatGPT checkpoint 6: eps_hat cannot be calculated when sigma_next=0 (avoid division by zero)
            if sigma_next > 0:
                eps_hat = (x_t - x_0_hat) / (sigma_expanded + 1e-8)
                
                # DDIM sampling: adding eta randomness
                # ChatGPT checkpoint B4: eta injection location (strongly recommended)
                # Current: Add noise at each step
                # More robust strategy: only add eta in the initial steps (when sigma is high), such as the first 30% steps, and eta=0 in subsequent steps.
                # This can significantly reduce the risk of "member noise + mean degradation"
                # Current implementation: add at each step (if eta > 0)
                # TODO: The strategy of "only adding eta in the first 30% steps" can be implemented in the future.
                eta_current = eta if i < int(num_steps * 0.3) else 0.0  # Only add eta in the first 30% steps
                
                if eta_current > 0:
                    # ChatGPT checkpoint B3: eta has been clamped to [0, 0.3] at the function entry, which is safe
                    # DDIM random sampling: x_{t-1} = x_0_hat + sqrt(1-eta^2) * sigma_next * eps_hat + eta * sigma_next * z
                    sigma_pred = sigma_next * (1 - eta_current**2).sqrt()  # Modified forecast sigma (using eta_current)
                    
                    # ChatGPT checkpoint 6: Security check implemented by eta (preventing numerical anomalies)
                    assert not torch.isnan(sigma_pred).any(), f"sigma_pred contains NaN! eta={eta}, sigma_next={sigma_next}"
                    assert torch.all(sigma_pred <= sigma_next + 1e-6),\
                        f"sigma_pred ({sigma_pred.max().item():.6f}) > sigma_next ({sigma_next:.6f})"
                    # Make sure the magnitude of eta * sigma_next is reasonable relative to sigma_next
                    eta_noise_scale = eta * sigma_next
                    if eta_noise_scale > 0.5 * sigma_next:
                        import warnings
                        warnings.warn(f"eta * sigma_next ({eta_noise_scale:.6f}) is large relative to sigma_next ({sigma_next:.6f}), noise might dominate signal")
                    
                    noise = torch.randn_like(x_t)
                    x_t = x_0_hat + sigma_pred * eps_hat + eta_current * sigma_next * noise
                else:
                    # Deterministic sampling (eta = 0): x_{t-1} = x_0_hat + sigma_next * eps_hat
                    x_t = x_0_hat + sigma_next * eps_hat
            else:
                # ChatGPT checkpoint 6: x_0_hat is returned directly when sigma_next=0
                x_t = x_0_hat
    
    prediction = y_mean + x_t
    return prediction


def v_prediction_sample_single_step_with_sigma(
    diffusion_net: torch.nn.Module,
    regression_net: torch.nn.Module,
    img_lr: torch.Tensor,
    target_shape: Tuple[int, int],
    sigma_init: float,
    device: str = 'cuda',
    seed: int = 42,
    hr_mean_conditioning: bool = True,
    n_samples: int = 1,
) -> torch.Tensor:
    """Single step sampling using specified sigma_init"""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    
    batch_size = img_lr.shape[0]
    H, W = target_shape
    
    img_lr_upsampled = F.interpolate(
        img_lr, size=(H, W), mode='bilinear', align_corners=False
    )
    
    with torch.no_grad():
        zero_input = torch.zeros(batch_size, 1, H, W, device=device, dtype=img_lr.dtype)
        regression_input = torch.cat([zero_input, img_lr_upsampled], dim=1)
        y_mean = regression_net(regression_input)
    
    if hr_mean_conditioning:
        condition = torch.cat([y_mean, img_lr_upsampled], dim=1)
    else:
        condition = img_lr_upsampled
    
    predictions = []
    sigma_val = torch.ones([batch_size, 1, 1, 1], device=device) * sigma_init
    
    with torch.no_grad():
        for _ in range(n_samples):
            noise = torch.randn(batch_size, 1, H, W, device=device, dtype=img_lr.dtype) * sigma_val
            x_t = noise
            
            time_val = 500 + 250 * (torch.log(sigma_val.squeeze()) - P_MEAN) / P_STD
            time_val = time_val.clamp(0, 999)
            time_val = time_val.view(-1)
            
            net_input = torch.cat([x_t, condition], dim=1)
            v_hat = diffusion_net(net_input, time_val)
            
            residual_hat = (x_t - sigma_val * v_hat) / (1 + sigma_val ** 2)
            y_pred = y_mean + residual_hat
            predictions.append(y_pred)
    
    prediction = torch.stack(predictions).mean(dim=0)
    return prediction


def predict_ensemble(
    diffusion_net: torch.nn.Module,
    regression_net: torch.nn.Module,
    img_lr: torch.Tensor,
    target_shape: Tuple[int, int],
    ensemble_size: int = 10,
    device: str = 'cuda',
    num_steps: int = 18,
    sigma_min: float = 1e-4,
    sigma_max: float = 1e-2,
    rho: float = 7.0,
    base_seed: int = 0,
    hr_mean_conditioning: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    """Ensemble sampling: fixed sigma range, only change seed
    
    Parameters:
        diffusion_net: Diffusion network
        regression_net: regression network
        img_lr: low resolution input (B, C, H_lr, W_lr)
        target_shape: target shape (H, W)
        ensemble_size: Number of ensemble members (default 10)
        device: device
        num_steps: number of sampling steps
        sigma_min: minimum sigma (default 1e-4)
        sigma_max: maximum sigma (default 1e-2, according to the most stable range of sigma sweep)
        rho: time step scheduling parameters
        base_seed: base random seed (use base_seed + i for each member)
        hr_mean_conditioning: whether to use high resolution mean condition
    
    Return:
        ensemble_mean: ensemble mean (B, 1, H, W)
        ensemble_std: ensemble standard deviation (B, 1, H, W)
        ensemble_members: list of all ensemble members"""
    batch_size = img_lr.shape[0]
    H, W = target_shape
    
    # Upsampling low-resolution input
    img_lr_upsampled = F.interpolate(
        img_lr, size=(H, W), mode='bilinear', align_corners=False
    )
    
    # Predict the mean using a regression network (computed only once)
    with torch.no_grad():
        zero_input = torch.zeros(batch_size, 1, H, W, device=device, dtype=img_lr.dtype)
        regression_input = torch.cat([zero_input, img_lr_upsampled], dim=1)
        y_mean = regression_net(regression_input)
    
    # Build condition (only calculated once)
    if hr_mean_conditioning:
        condition = torch.cat([y_mean, img_lr_upsampled], dim=1)
    else:
        condition = img_lr_upsampled
    
    # EDM-style time-step scheduling (fixed, all members use the same schedule)
    step_indices = torch.arange(num_steps, device=device, dtype=torch.float32)
    sigma_steps = (
        sigma_max ** (1 / rho)
        + step_indices / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))
    ) ** rho
    sigma_steps = torch.cat([sigma_steps, torch.zeros(1, device=device)])
    
    # Store predictions for all set members
    ensemble_predictions = []
    
    # Generate ensemble_size predictions
    for i in range(ensemble_size):
        seed = base_seed + i
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        
        print(f"  Generating ensemble member {i+1}/{ensemble_size} (seed={seed})...")
        
        # Start with pure noise (use first sigma_steps[0] = sigma_max)
        x_t = torch.randn(batch_size, 1, H, W, device=device, dtype=img_lr.dtype) * sigma_steps[0]
        
        # Iterative denoising (using fixed sigma schedule)
        with torch.no_grad():
            for step_idx in range(num_steps):
                sigma = sigma_steps[step_idx]
                sigma_next = sigma_steps[step_idx + 1]
                
                # time step mapping
                t = 500 + 250 * (torch.log(sigma.clamp(min=1e-8)) - P_MEAN) / P_STD
                t = t.clamp(0, 999)
                t = t.expand(batch_size)
                
                # network input
                net_input = torch.cat([x_t, condition], dim=1)
                
                # predict v
                v_hat = diffusion_net(net_input, t)
                
                # Compute x_0_hat (residual estimate) from v_hat
                sigma_expanded = sigma.view(1, 1, 1, 1)
                x_0_hat = (x_t - sigma_expanded * v_hat) / (1 + sigma_expanded ** 2)
                
                # Compute noise estimate
                eps_hat = (x_t - x_0_hat) / (sigma_expanded + 1e-8)
                
                # Update x_t (Euler method)
                if sigma_next > 0:
                    x_t = x_0_hat + sigma_next * eps_hat
                else:
                    x_t = x_0_hat
        
        # Recover full predictions from residuals
        prediction = y_mean + x_t
        ensemble_predictions.append(prediction.cpu())
    
    # Stack all predictions (ensemble_size, batch, 1, H, W)
    ensemble_stack = torch.stack(ensemble_predictions, dim=0)
    
    # Calculate mean and standard deviation
    ensemble_mean = ensemble_stack.mean(dim=0)  # (batch, 1, H, W)
    ensemble_std = ensemble_stack.std(dim=0)     # (batch, 1, H, W)
    
    # Return all members (keeping batch dimension)
    ensemble_members = ensemble_predictions
    
    return ensemble_mean, ensemble_std, ensemble_members


def denormalize_data(data: np.ndarray) -> np.ndarray:
    """Convert normalized data back to physical units (mm/h)"""
    if isinstance(data, torch.Tensor):
        data = data.cpu().numpy()
    
    sqrt_max = 181.01657104492188
    data_denorm = (data + 1.0) / 2.0 * sqrt_max
    data_denorm = data_denorm ** 2
    data_denorm = data_denorm / 32.0
    data_denorm = np.maximum(data_denorm, 0)
    
    return data_denorm


# FSS (Fraction Skill Score) calculation
try:
    from scores.spatial import fss_2d_single_field
    from scores.fast.fss.typing import FssComputeMethod
    FSS_AVAILABLE = True
except ImportError:
    print("Warning: 'scores' library not available. FSS metrics will be disabled.")
    FSS_AVAILABLE = False

FSS_THRESHOLDS = [0.5, 2.0, 8.0]  # mm/h: light rain, moderate rain, heavy rain
FSS_WINDOW_SIZES = [(100, 100), (150, 150), (200, 200)]  # Pixel window size


def compute_fss(
    prediction: np.ndarray, 
    target: np.ndarray,
    thresholds: List[float] = None,
    window_sizes: List[Tuple[int, int]] = None
) -> dict:
    """Calculate Fraction Skill Score (FSS)"""
    if not FSS_AVAILABLE:
        return {}
    
    if thresholds is None:
        thresholds = FSS_THRESHOLDS
    if window_sizes is None:
        window_sizes = FSS_WINDOW_SIZES
    
    fss_results = {}
    
    # Make sure the data is a valid numpy array
    pred = np.asarray(prediction, dtype=np.float64)
    targ = np.asarray(target, dtype=np.float64)
    
    # Replace NaN with 0 (valid value required for FSS calculation)
    pred = np.nan_to_num(pred, nan=0.0)
    targ = np.nan_to_num(targ, nan=0.0)
    
    # Set negative values ​​to 0 (precipitation cannot be negative)
    pred = np.maximum(pred, 0.0)
    targ = np.maximum(targ, 0.0)
    
    for threshold in thresholds:
        for window_size in window_sizes:
            try:
                fss_score = fss_2d_single_field(
                    fcst=pred,
                    obs=targ,
                    event_threshold=threshold,
                    window_size=window_size,
                    zero_padding=False,
                    compute_method=FssComputeMethod.NUMPY,
                )
                key = f"fss_{threshold}mm_n{window_size[0]}"
                fss_results[key] = float(fss_score)
            except Exception as e:
                pass
    
    # Add representative FSS (2mm threshold, 150 pixel window)
    rep_key = "fss_2.0mm_n150"
    if rep_key in fss_results:
        fss_results['fss_representative'] = fss_results[rep_key]
    
    return fss_results


def compute_metrics(prediction: np.ndarray, target: np.ndarray, compute_fss_flag: bool = True) -> dict:
    """Calculate evaluation metrics"""
    pred_flat = prediction.flatten()
    target_flat = target.flatten()
    
    rmse = np.sqrt(np.mean((pred_flat - target_flat) ** 2))
    mae = np.mean(np.abs(pred_flat - target_flat))
    bias = np.mean(pred_flat - target_flat)
    
    if np.std(pred_flat) > 0 and np.std(target_flat) > 0:
        correlation = np.corrcoef(pred_flat, target_flat)[0, 1]
    else:
        correlation = 0.0
    
    metrics = {
        'rmse': float(rmse),
        'mae': float(mae),
        'bias': float(bias),
        'correlation': float(correlation),
    }
    
    # FSS
    if compute_fss_flag:
        fss_results = compute_fss(prediction, target)
        metrics.update(fss_results)
    
    return metrics


def filter_small_connected_components(data: np.ndarray, threshold: float, min_area: int = 25) -> np.ndarray:
    """Connected domain filtering: remove small blobs with an area smaller than min_area pixels (for visualization only)
    
    Parameters:
        data: input data (H, W)
        threshold: binarization threshold
        min_area: minimum connected domain area (number of pixels)
    
    Return:
        Filtered data (small blobs are set to 0)"""
    from scipy import ndimage
    
    # Create a binary image: the area >= threshold is 1, otherwise it is 0
    binary = (data >= threshold).astype(np.uint8)
    
    # connected domain label
    labeled, num_features = ndimage.label(binary)
    
    # Calculate the area of ​​each connected domain
    component_sizes = ndimage.sum(binary, labeled, range(1, num_features + 1))
    
    # Create mask: Preserve connected areas with area >= min_area
    mask = np.zeros_like(binary, dtype=bool)
    for i in range(1, num_features + 1):
        if component_sizes[i - 1] >= min_area:
            mask[labeled == i] = True
    
    # Apply mask: small blob area set to 0
    filtered_data = data.copy()
    filtered_data[~mask] = 0.0
    
    return filtered_data


def create_coordinate_grids(data_shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Create OSGB coordinate grid"""
    x_left = -177720.2
    x_right = 833391.0
    y_bottom = -15992.8
    y_top = 1355818.3
    
    nrows, ncols = data_shape
    
    def get_edges(arr):
        edges = np.zeros(len(arr) + 1)
        edges[1:-1] = (arr[:-1] + arr[1:]) / 2
        edges[0] = arr[0] - (arr[1] - arr[0]) / 2
        edges[-1] = arr[-1] + (arr[-1] - arr[-2]) / 2
        return edges
    
    x_centers = np.linspace(x_left, x_right, ncols)
    y_centers = np.linspace(y_top, y_bottom, nrows)
    x_edges = get_edges(x_centers)
    y_edges = get_edges(y_centers)
    
    return x_edges, y_edges


def find_sample_by_timestamp(data_dir: str, timestamp: str, search_all_splits: bool = True):
    """Find the corresponding sample based on the timestamp"""
    data_dir = Path(data_dir)
    
    splits_to_search = ["train", "valid", "test"] if search_all_splits else ["valid"]
    
    for current_split in splits_to_search:
        if current_split == "train":
            pattern = "qpe_train_part*.h5"
        elif current_split in ["valid", "val"]:
            pattern = "qpe_valid*.h5"
        elif current_split == "test":
            pattern = "qpe_test_part*.h5"
        else:
            continue
        
        files = sorted(data_dir.glob(pattern))
        
        for file_path in files:
            try:
                with h5py.File(file_path, 'r') as f:
                    if 'timestamps' in f:
                        file_timestamps = f['timestamps'][:]
                        
                        for local_idx in range(len(file_timestamps)):
                            file_ts = file_timestamps[local_idx]
                            if isinstance(file_ts, bytes):
                                file_ts_str = file_ts.decode('utf-8')
                            else:
                                file_ts_str = str(file_ts)
                            
                            if timestamp in file_ts_str or file_ts_str in timestamp:
                                print(f"  Found '{timestamp}' in {file_path.name}, local_idx={local_idx}")
                                return str(file_path), local_idx, current_split
            except Exception as e:
                continue
    
    return None, None, None


def visualize_ensemble_panel(
    ensemble_mean: np.ndarray,
    ensemble_std: np.ndarray,
    target: np.ndarray,
    ensemble_members: List[np.ndarray],
    member_indices: List[int],
    timestamp: str,
    metrics_mean: dict,
    metrics_members: List[dict],
    output_path: str,
    x_edges: np.ndarray = None,
    y_edges: np.ndarray = None,
    ensemble_size: int = 10,
):
    """Visualizing Ensemble prediction results: 2x3 panel layout
    
    First line:
    - (0,0) Ground Truth (NIMROD)
    - (0,1) Ensemble Mean (N=10) - Displays RMSE, MAE, Bias, Corr, FSS
    - (0,2) Ensemble Uncertainty (Std Dev) - Displays Mean Std and Max Std
    
    Second line:
    - 3 fixed members: Member #2, #6, #9 (default)
    - Each displays RMSE and Corr"""
    uk_extent = [-10.0, 4.0, 49.6, 62.0]
    # Separate thresholds: use 0.05 for GT/mean (retaining weak rain), and also use 0.05 for members (use area threshold instead of intensity threshold)
    # The threshold is only used to mask noise (make low values ​​transparent) and does not change the lower limit of the color bar.
    THRESHOLD_GT_MEAN = 0.05   # mm/h for GT and Ensemble Mean
    THRESHOLD_MEMBER = 0.05    # mm/h, for membership graphs (same as GT/mean, uses area threshold to filter noise)
    MEMBER_MIN_AREA = 25       # Pixels, connected domain filtering for membership graphs
    
    # Calculate the global maximum of all precipitation maps (computed from unmasked raw data)
    # Used to ensure that all images share the same colorbar range to avoid all blue in the upper row
    all_rainfall_data = [target, ensemble_mean] + ensemble_members
    global_vmax = max([np.nanmax(data) for data in all_rainfall_data])
    global_vmin = 0.0  # Fixed to 0.0
    
    # Create colormaps and norms
    # All precipitation maps (GT/Ensemble Mean/Members) share the same colorbar and vmin is fixed to 0.0
    rain_cmap, _, rain_levels_base = create_rainfall_colormap()
    # If the global maximum is less than 32, use dynamic levels; otherwise use fixed levels
    if global_vmax < 32.0:
        # Dynamically adjust levels but maintain reasonable intervals
        # Make sure to include 0 and global_vmax
        rain_levels = [0.0]
        # Add intermediate values: 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0 (if less than global_vmax)
        for level in [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]:
            if level <= global_vmax * 1.1:  # Leave 10% margin
                rain_levels.append(level)
        if global_vmax > rain_levels[-1]:
            rain_levels.append(global_vmax * 1.1)  # Add maximum value (leave margin)
    else:
        rain_levels = rain_levels_base
    
    rain_norm = colors.BoundaryNorm(rain_levels, rain_cmap.N)
    
    # Std Dev uses independent colorbar
    std_cmap, std_norm, std_levels = create_uncertainty_colormap()
    
    # Create a 2x3 graphic
    fig = plt.figure(figsize=(36, 24))
    
    # ========== First line ==========
    
    # (0,0) Ground Truth
    ax1 = fig.add_subplot(2, 3, 1, projection=ccrs.PlateCarree())
    ax1.set_extent(uk_extent, crs=ccrs.PlateCarree())
    ax1.add_feature(cfeature.COASTLINE, linewidth=1.2, color='black')
    ax1.add_feature(cfeature.BORDERS, linewidth=1.0, color='gray')
    ax1.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.3)
    ax1.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.2)
    
    target_plot = target.copy()
    # Use a masked array to make values ​​below a threshold transparent (without changing the colorbar range)
    target_plot = np.ma.masked_less(target_plot, THRESHOLD_GT_MEAN)
    
    if x_edges is not None and y_edges is not None:
        im1 = ax1.pcolormesh(x_edges, y_edges, target_plot, cmap=rain_cmap, norm=rain_norm, 
                            shading='auto', alpha=0.8, transform=ccrs.OSGB())
    else:
        im1 = ax1.imshow(target_plot, cmap=rain_cmap, norm=rain_norm, origin='upper', 
                         extent=uk_extent, alpha=0.8, transform=ccrs.PlateCarree())
    
    gl1 = ax1.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                       linewidth=0.8, alpha=0.6, color='darkgray', linestyle='-',
                       xlocs=np.arange(-10, 5, 2), ylocs=np.arange(50, 63, 2))
    gl1.xlabel_style = {"size": 12, "color": "black", "weight": "bold"}
    gl1.ylabel_style = {"size": 12, "color": "black", "weight": "bold"}
    gl1.top_labels = False
    gl1.right_labels = False
    
    ax1.set_title(f"Ground Truth (NIMROD)\n{timestamp}", 
                  fontsize=16, fontweight='bold', pad=15)
    
    # (0,1) Ensemble Mean
    ax2 = fig.add_subplot(2, 3, 2, projection=ccrs.PlateCarree())
    ax2.set_extent(uk_extent, crs=ccrs.PlateCarree())
    ax2.add_feature(cfeature.COASTLINE, linewidth=1.2, color='black')
    ax2.add_feature(cfeature.BORDERS, linewidth=1.0, color='gray')
    ax2.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.3)
    ax2.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.2)
    
    mean_plot = ensemble_mean.copy()
    # Use a masked array to make values ​​below a threshold transparent (without changing the colorbar range)
    mean_plot = np.ma.masked_less(mean_plot, THRESHOLD_GT_MEAN)
    
    if x_edges is not None and y_edges is not None:
        im2 = ax2.pcolormesh(x_edges, y_edges, mean_plot, cmap=rain_cmap, norm=rain_norm, 
                            shading='auto', alpha=0.8, transform=ccrs.OSGB())
    else:
        im2 = ax2.imshow(mean_plot, cmap=rain_cmap, norm=rain_norm, origin='upper',
                         extent=uk_extent, alpha=0.8, transform=ccrs.PlateCarree())
    
    gl2 = ax2.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                       linewidth=0.8, alpha=0.6, color='darkgray', linestyle='-',
                       xlocs=np.arange(-10, 5, 2), ylocs=np.arange(50, 63, 2))
    gl2.xlabel_style = {"size": 12, "color": "black", "weight": "bold"}
    gl2.ylabel_style = {"size": 12, "color": "black", "weight": "bold"}
    gl2.top_labels = False
    gl2.right_labels = False
    
    # Build indicator string
    metrics_str = (f"RMSE: {metrics_mean['rmse']:.4f} | MAE: {metrics_mean['mae']:.4f} | "
                   f"Bias: {metrics_mean['bias']:.4f} | Corr: {metrics_mean['correlation']:.4f}")
    if 'fss_representative' in metrics_mean and not np.isnan(metrics_mean.get('fss_representative', np.nan)):
        metrics_str += f"\nFSS@2mm(n=150): {metrics_mean['fss_representative']:.4f}"
    
    ax2.set_title(f"Ensemble Mean (N={ensemble_size})\n{timestamp}\n{metrics_str}", 
                  fontsize=16, fontweight='bold', pad=15)
    
    # (0,2) Ensemble Uncertainty (Std Dev) - Adjusts the colorbar range to fit small values
    ax3 = fig.add_subplot(2, 3, 3, projection=ccrs.PlateCarree())
    ax3.set_extent(uk_extent, crs=ccrs.PlateCarree())
    ax3.add_feature(cfeature.COASTLINE, linewidth=1.2, color='black')
    ax3.add_feature(cfeature.BORDERS, linewidth=1.0, color='gray')
    ax3.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.3)
    ax3.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.2)
    
    std_plot = ensemble_std.copy()
    # Std Dev can also apply a threshold mask, but this is usually not needed (as the uncertainty itself may be small)
    # std_plot = np.ma.masked_less(std_plot, THRESHOLD_VALUE)
    
    # Dynamically adjust colorbar range to fit actual standard deviation values
    std_max = np.nanmax(std_plot)
    std_p99 = np.nanpercentile(std_plot, 99)
    
    # Create a more fine-grained colorbar based on actual value ranges
    if std_max < 0.1:
        # If the maximum value is small, use a fine-grained range
        std_vmax = max(0.05, std_p99 * 1.2)  # At least 0.05, or 1.2 times P99
        std_levels = [0, 0.005, 0.01, 0.02, 0.05, std_vmax]
    elif std_max < 0.5:
        # medium range
        std_vmax = max(0.1, std_p99 * 1.2)
        std_levels = [0, 0.01, 0.02, 0.05, 0.1, std_vmax]
    else:
        # Larger range, uses the original range but limits the upper limit
        std_vmax = max(0.5, min(16.0, std_p99 * 1.2))
        std_levels = [0, 0.5, 1.0, 2.0, 4.0, 8.0, std_vmax]
    
    std_norm_dynamic = colors.BoundaryNorm(std_levels, std_cmap.N)
    
    if x_edges is not None and y_edges is not None:
        im3 = ax3.pcolormesh(x_edges, y_edges, std_plot, cmap=std_cmap, norm=std_norm_dynamic, 
                            shading='auto', alpha=0.8, transform=ccrs.OSGB())
    else:
        im3 = ax3.imshow(std_plot, cmap=std_cmap, norm=std_norm_dynamic, origin='upper',
                         extent=uk_extent, alpha=0.8, transform=ccrs.PlateCarree())
    
    gl3 = ax3.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                       linewidth=0.8, alpha=0.6, color='darkgray', linestyle='-',
                       xlocs=np.arange(-10, 5, 2), ylocs=np.arange(50, 63, 2))
    gl3.xlabel_style = {"size": 12, "color": "black", "weight": "bold"}
    gl3.ylabel_style = {"size": 12, "color": "black", "weight": "bold"}
    gl3.top_labels = False
    gl3.right_labels = False
    
    # Calculating Uncertainty Statistics
    std_mean = np.nanmean(ensemble_std)
    std_max = np.nanmax(ensemble_std)
    uncertainty_str = f"Mean Std: {std_mean:.4f} | Max Std: {std_max:.4f}"
    ax3.set_title(f"Ensemble Uncertainty (Std Dev)\n{timestamp}\n{uncertainty_str}", 
                  fontsize=16, fontweight='bold', pad=15)
    
    # ========== Second row: 3 fixed members ==========
    # Apply threshold only to member graph, use masked array to make low value areas transparent
    
    for i, member_idx in enumerate(member_indices):
        ax_member = fig.add_subplot(2, 3, 4 + i, projection=ccrs.PlateCarree())
        ax_member.set_extent(uk_extent, crs=ccrs.PlateCarree())
        ax_member.add_feature(cfeature.COASTLINE, linewidth=1.2, color='black')
        ax_member.add_feature(cfeature.BORDERS, linewidth=1.0, color='gray')
        ax_member.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.3)
        ax_member.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.2)
        
        member_plot = ensemble_members[member_idx].copy()
        # Processing sequence: filter small spots first, then masked
        # 1. Connected domain filtering: remove small blobs with area < MEMBER_MIN_AREA pixels (for visualization only)
        #    Replace higher intensity threshold with larger area threshold to retain more weak rain
        member_plot_filtered = filter_small_connected_components(
            member_plot, threshold=THRESHOLD_MEMBER, min_area=MEMBER_MIN_AREA
        )
        # 2. Use masked array to make values ​​below the threshold transparent (without changing the color bar range)
        member_plot_masked = np.ma.masked_less(member_plot_filtered, THRESHOLD_MEMBER)
        
        if x_edges is not None and y_edges is not None:
            im_member = ax_member.pcolormesh(x_edges, y_edges, member_plot_masked, cmap=rain_cmap, norm=rain_norm, 
                                            shading='auto', alpha=0.8, transform=ccrs.OSGB())
        else:
            im_member = ax_member.imshow(member_plot_masked, cmap=rain_cmap, norm=rain_norm, origin='upper',
                                        extent=uk_extent, alpha=0.8, transform=ccrs.PlateCarree())
        
        gl_member = ax_member.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                                       linewidth=0.8, alpha=0.6, color='darkgray', linestyle='-',
                                       xlocs=np.arange(-10, 5, 2), ylocs=np.arange(50, 63, 2))
        gl_member.xlabel_style = {"size": 12, "color": "black", "weight": "bold"}
        gl_member.ylabel_style = {"size": 12, "color": "black", "weight": "bold"}
        gl_member.top_labels = False
        gl_member.right_labels = False
        
        # Calculate the member's metrics
        member_metrics = metrics_members[i]
        member_metrics_str = (f"RMSE: {member_metrics['rmse']:.4f} | "
                             f"Corr: {member_metrics['correlation']:.4f}")
        # member_idx is an index starting from 0, incremented by 1 when displayed
        ax_member.set_title(f"Ensemble Member #{member_idx+1}\n{timestamp}\n{member_metrics_str}", 
                           fontsize=16, fontweight='bold', pad=15)
    
    # ========== Add color bar ==========
    fig.subplots_adjust(right=0.92, wspace=0.12, hspace=0.15)
    
    # Rainfall colorbar (for true value, ensemble mean, and all members)
    cbar_ax1 = fig.add_axes([0.93, 0.15, 0.012, 0.70])
    cbar1 = fig.colorbar(im2, cax=cbar_ax1, extend='max')
    cbar1.set_label("Rainfall Rate (mm/h)", fontsize=14, fontweight="bold", labelpad=10)
    cbar1.ax.tick_params(labelsize=12, length=5, width=1.5)
    cbar1.set_ticks(rain_levels)
    cbar1.set_ticklabels([f"{level:.2g}" if level < 1 else f"{level:.0f}" for level in rain_levels])
    
    # Uncertainty color bar (placed at the bottom inside the 3rd subplot)
    cbar2 = fig.colorbar(im3, ax=ax3, orientation='horizontal', pad=0.08, 
                         shrink=0.8, aspect=30, extend='max')
    cbar2.set_label("Standard Deviation (mm/h)", fontsize=12, fontweight="bold", labelpad=8)
    cbar2.ax.tick_params(labelsize=10, length=4, width=1.2)
    cbar2.set_ticks(std_levels)
    # Choose the appropriate format based on the size of the value
    if std_max < 0.1:
        # Small values ​​use more precise format
        cbar2.set_ticklabels([f"{level:.3f}" if level < 0.01 else f"{level:.2f}" for level in std_levels])
    else:
        # Larger values ​​use standard format
        cbar2.set_ticklabels([f"{level:.1f}" for level in std_levels])
    
    # save image
    plt.savefig(output_path, dpi=250, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def visualize_stochastic_comparison(
    predictions: List[np.ndarray],
    target: np.ndarray,
    timestamp: str,
    metrics_list: List[dict],
    sigma_inits: List[float],
    sigma_labels: List[str],
    seeds: List[int],
    output_path: str,
    x_edges: np.ndarray = None,
    y_edges: np.ndarray = None,
    sampling_mode: str = "multi_step",
    num_steps: int = 18,
    sigma_cap: float = None,
    sigma_source: str = "truncated",
):
    """Visual randomness comparison chart"""
    cmap, norm, levels = create_rainfall_colormap()
    
    num_predictions = len(predictions)
    fig = plt.figure(figsize=(6 * (num_predictions + 1) + 2, 8))
    
    uk_extent = [-10.0, 4.0, 49.6, 62.0]
    THRESHOLD_VALUE = 0.1
    total_cols = num_predictions + 1
    
    # Draw Ground Truth
    ax1 = fig.add_subplot(1, total_cols, 1, projection=ccrs.PlateCarree())
    ax1.set_extent(uk_extent, crs=ccrs.PlateCarree())
    ax1.add_feature(cfeature.COASTLINE, linewidth=1.2, color='black')
    ax1.add_feature(cfeature.BORDERS, linewidth=1.0, color='gray')
    ax1.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.3)
    ax1.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.2)
    
    target_plot = target.copy()
    target_plot[target_plot <= THRESHOLD_VALUE] = np.nan
    
    if x_edges is not None and y_edges is not None:
        im1 = ax1.pcolormesh(x_edges, y_edges, target_plot, cmap=cmap, norm=norm, 
                            shading='auto', alpha=0.8, transform=ccrs.OSGB())
    else:
        im1 = ax1.imshow(target_plot, cmap=cmap, norm=norm, origin='upper', 
                         extent=uk_extent, alpha=0.8, transform=ccrs.PlateCarree())
    
    gl1 = ax1.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                       linewidth=0.8, alpha=0.6, color='darkgray', linestyle='-',
                       xlocs=np.arange(-10, 5, 2), ylocs=np.arange(50, 63, 2))
    gl1.xlabel_style = {"size": 10, "color": "black", "weight": "bold"}
    gl1.ylabel_style = {"size": 10, "color": "black", "weight": "bold"}
    gl1.top_labels = False
    gl1.right_labels = False
    
    ax1.set_title(f"Ground Truth\n{timestamp}", fontsize=12, fontweight='bold', pad=10)
    
    # Plot each prediction
    for i, (pred, metrics, sigma_init, sigma_label, seed) in enumerate(
        zip(predictions, metrics_list, sigma_inits, sigma_labels, seeds)
    ):
        ax = fig.add_subplot(1, total_cols, i + 2, projection=ccrs.PlateCarree())
        ax.set_extent(uk_extent, crs=ccrs.PlateCarree())
        ax.add_feature(cfeature.COASTLINE, linewidth=1.2, color='black')
        ax.add_feature(cfeature.BORDERS, linewidth=1.0, color='gray')
        ax.add_feature(cfeature.LAND, facecolor='lightgray', alpha=0.3)
        ax.add_feature(cfeature.OCEAN, facecolor='lightblue', alpha=0.2)
        
        pred_plot = pred.copy()
        pred_plot[pred_plot <= THRESHOLD_VALUE] = np.nan
        
        if x_edges is not None and y_edges is not None:
            im = ax.pcolormesh(x_edges, y_edges, pred_plot, cmap=cmap, norm=norm, 
                              shading='auto', alpha=0.8, transform=ccrs.OSGB())
        else:
            im = ax.imshow(pred_plot, cmap=cmap, norm=norm, origin='upper',
                          extent=uk_extent, alpha=0.8, transform=ccrs.PlateCarree())
        
        gl = ax.gridlines(crs=ccrs.PlateCarree(), draw_labels=True,
                         linewidth=0.8, alpha=0.6, color='darkgray', linestyle='-',
                         xlocs=np.arange(-10, 5, 2), ylocs=np.arange(50, 63, 2))
        gl.xlabel_style = {"size": 10, "color": "black", "weight": "bold"}
        gl.ylabel_style = {"size": 10, "color": "black", "weight": "bold"}
        gl.top_labels = False
        gl.right_labels = False
        
        # Title: Show sigma_init (with quantile labels) and seed
        metrics_str = f"RMSE: {metrics['rmse']:.3f} | MAE: {metrics['mae']:.3f} | Corr: {metrics['correlation']:.3f}"
        title = f'Prediction #{i+1}\nσ_init={sigma_init:.4f} ({sigma_label}), seed={seed}\n{metrics_str}'
        ax.set_title(title, fontsize=11, fontweight='bold', pad=10)
    
    # add colorbar
    fig.subplots_adjust(right=0.88, wspace=0.15)
    cbar_ax = fig.add_axes([0.89, 0.15, 0.015, 0.70])
    cbar = fig.colorbar(im1, cax=cbar_ax, extend='max')
    cbar.set_label("Rainfall Rate (mm/h)", fontsize=11, fontweight="bold", labelpad=8)
    cbar.ax.tick_params(labelsize=9)
    cbar.set_ticks(levels)
    cbar.set_ticklabels([f"{level:.2g}" if level < 1 else f"{level:.0f}" for level in levels])
    
    # Add the inset plot of the sigma distribution in the lower left corner
    inset_ax = fig.add_axes([0.02, 0.02, 0.15, 0.25])
    generate_sigma_distribution_histogram(inset_ax, sigma_inits, sigma_labels, sigma_cap)
    
    # Add sampling mode description
    if sampling_mode == "single_step":
        mode_text = "Single-step sampling"
    else:
        mode_text = f"Multi-step sampling (steps={num_steps})"
    
    # Add sigma source description
    if sigma_source == "percentile":
        source_text = "σ from percentiles"
    elif sigma_source == "truncated":
        source_text = f"σ ~ p(σ|σ≤{sigma_cap:.2f})" if sigma_cap else "σ ~ p(σ)"
    else:
        source_text = f"σ = fixed"
    
    fig.text(0.02, 0.98, f"Sampling: {mode_text}\nσ source: {source_text}", fontsize=9, 
             ha='left', va='top', fontweight='bold',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def visualize_sigma_sweep(
    sigma_values: List[float],
    metrics_list: List[dict],
    output_path: str,
    timestamp: str,
):
    """Visualizing sigma scan results
    
    Plot RMSE/MAE/Corr as a function of sigma"""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    sigmas = np.array(sigma_values)
    rmse_values = [m['rmse'] for m in metrics_list]
    mae_values = [m['mae'] for m in metrics_list]
    corr_values = [m['correlation'] for m in metrics_list]
    
    # RMSE
    ax1 = axes[0]
    ax1.plot(sigmas, rmse_values, 'o-', color='blue', linewidth=2, markersize=8)
    ax1.set_xscale('log')
    ax1.set_xlabel('σ', fontsize=12, fontweight='bold')
    ax1.set_ylabel('RMSE', fontsize=12, fontweight='bold')
    ax1.set_title('RMSE vs σ', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # mark minimum value
    min_idx = np.argmin(rmse_values)
    ax1.axvline(x=sigmas[min_idx], color='red', linestyle='--', alpha=0.7)
    ax1.annotate(f'Best: σ={sigmas[min_idx]:.4f}\nRMSE={rmse_values[min_idx]:.4f}',
                xy=(sigmas[min_idx], rmse_values[min_idx]),
                xytext=(10, 10), textcoords='offset points',
                fontsize=9, color='red',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # MAE
    ax2 = axes[1]
    ax2.plot(sigmas, mae_values, 'o-', color='green', linewidth=2, markersize=8)
    ax2.set_xscale('log')
    ax2.set_xlabel('σ', fontsize=12, fontweight='bold')
    ax2.set_ylabel('MAE', fontsize=12, fontweight='bold')
    ax2.set_title('MAE vs σ', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    min_idx = np.argmin(mae_values)
    ax2.axvline(x=sigmas[min_idx], color='red', linestyle='--', alpha=0.7)
    ax2.annotate(f'Best: σ={sigmas[min_idx]:.4f}\nMAE={mae_values[min_idx]:.4f}',
                xy=(sigmas[min_idx], mae_values[min_idx]),
                xytext=(10, 10), textcoords='offset points',
                fontsize=9, color='red',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # Correlation
    ax3 = axes[2]
    ax3.plot(sigmas, corr_values, 'o-', color='purple', linewidth=2, markersize=8)
    ax3.set_xscale('log')
    ax3.set_xlabel('σ', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Correlation', fontsize=12, fontweight='bold')
    ax3.set_title('Correlation vs σ', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    max_idx = np.argmax(corr_values)
    ax3.axvline(x=sigmas[max_idx], color='red', linestyle='--', alpha=0.7)
    ax3.annotate(f'Best: σ={sigmas[max_idx]:.4f}\nCorr={corr_values[max_idx]:.4f}',
                xy=(sigmas[max_idx], corr_values[max_idx]),
                xytext=(10, -20), textcoords='offset points',
                fontsize=9, color='red',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    fig.suptitle(f'Sigma Sweep Analysis - {timestamp}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="LightweightCorrDiff Diffusion randomness visualization")
    parser.add_argument("--diffusion_checkpoint", type=str, required=True,
                        help="Diffusion network checkpoint path")
    parser.add_argument("--regression_checkpoint", type=str, required=True,
                        help="Return network checkpoint path")
    parser.add_argument("--data_dir", type=str, required=True,
                        help="Data directory path")
    parser.add_argument("--output_dir", type=str, default="./diffusion_stochastic",
                        help="output directory")
    parser.add_argument("--timestamp", type=str, required=True,
                        help="timestamp to visualize")
    parser.add_argument("--num_predictions", type=int, default=3,
                        help="Number of forecasts generated")
    
    # Sigma sampling method
    parser.add_argument("--sigma_source", type=str, default="percentile",
                        choices=["truncated", "percentile", "sweep", "fixed", "ensemble"],
                        help="Sigma sampling method: truncated (truncated distribution), percentile (quantile point), sweep (scan), fixed (fixed value), ensemble (collection sampling)")
    parser.add_argument("--ensemble_size", type=int, default=10,
                        help="Number of collection members in Ensemble mode (default 10)")
    parser.add_argument("--member_indices", type=int, nargs="+", default=[1, 5, 8],
                        help="Fixed member index to be displayed (default [1, 5, 8], corresponding to Member #2, #6, #9, index starts from 0)")
    parser.add_argument("--sigma_cap", type=float, default=None,
                        help="The upper limit of sigma when truncating sampling (recommended to use P90=3.3 or P95=6.6)")
    parser.add_argument("--percentiles", type=int, nargs="+", default=[20, 50, 80],
                        help="The list of quantiles used in quantile sampling (for example, 20 50 80 represents P20, P50, P80)")
    parser.add_argument("--sweep_sigmas", type=float, nargs="+", 
                        default=[0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0],
                        help="Sigma list of sigma values ​​during sweep")
    parser.add_argument("--fixed_sigmas", type=float, nargs="+", default=None,
                        help="List of fixed sigma values")
    
    # Sampling method
    parser.add_argument("--sampling_mode", type=str, default="single_step",
                        choices=["single_step", "multi_step"],
                        help="Sampling mode: single_step (single step) or multi_step (multiple steps)")
    parser.add_argument("--num_steps", type=int, default=18,
                        help="The number of steps in multi-step sampling (ChatGPT recommendation: fix num_steps to evaluate eta effect, do not change num_steps and eta at the same time)")
    parser.add_argument("--base_seed", type=int, default=42,
                        help="Basic random seed")
    parser.add_argument("--eta", type=float, default=0.0,
                        help="DDIM eta parameter, used to add randomness (0.0=deterministic, it is recommended to start with 0.05, do not use 0.2 from the beginning)\n"
                             "Verification steps: 1) eta=0, seed=0-9 → should be completely consistent; 2) eta=0.05, seed=0-9 → there should be differences but mean does not collapse; 3) gradually increase to 0.1-0.15")
    parser.add_argument("--use_same_noise_seed", action="store_true",
                        help="All predictions use the same noise seed")
    parser.add_argument("--device", type=str, default="cuda",
                        help="computing equipment")
    parser.add_argument("--hr_mean_conditioning", action="store_true", default=True,
                        help="Whether to use the high-resolution mean condition")
    
    args = parser.parse_args()
    
    # ChatGPT checkpoint F9: hard protection of eta and churn
    # If eta > 0 AND S_churn > 0, directly raise an error (instead of a warning)
    # Because the superposition of two sets of randomness will collapse the mean, it is difficult to determine whose fault it is.
    # Note: There is no S_churn parameter in the current code, but adding a check in case it is added in the future
    if hasattr(args, 's_churn') and args.s_churn is not None and args.s_churn > 0:
        if args.eta > 0:
            raise ValueError(
                f"❌ Error: Cannot enable both eta ({args.eta}) and S_churn ({args.s_churn})！\n"
                f"The superposition of two sets of randomness will cause the mean to collapse. Please enable only one of them."
            )
    
    # Check equipment
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'
    
    print("=" * 70)
    print("LightweightCorrDiff Diffusion Stochastic Visualization")
    print("=" * 70)
    print(f"Diffusion checkpoint: {args.diffusion_checkpoint}")
    print(f"Regression checkpoint: {args.regression_checkpoint}")
    print(f"Data directory: {args.data_dir}")
    print(f"Output directory: {args.output_dir}")
    print(f"Timestamp: {args.timestamp}")
    print(f"Sigma source: {args.sigma_source}")
    print(f"Eta (randomness parameter):{args.eta} {'(deterministic sampling)' if args.eta == 0.0 else '(stochastic sampling)'}")
    if args.sigma_source == "truncated":
        print(f"Sigma cap: {args.sigma_cap}")
    elif args.sigma_source == "percentile":
        print(f"Percentiles: {args.percentiles}")
    elif args.sigma_source == "sweep":
        print(f"Sweep sigmas: {args.sweep_sigmas}")
    print(f"Sampling mode: {args.sampling_mode}")
    print(f"Device: {args.device}")
    print("=" * 70)
    
    # Print quantile information of the training distribution
    print("\nQuantiles of the training distribution p(σ):")
    percentiles = get_training_distribution_percentiles()
    for k, v in percentiles.items():
        print(f"  {k}: {v:.4f}")
    print()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    print("\nLoading models...")
    regression_net = load_regression_net(args.regression_checkpoint, device=args.device)
    diffusion_net = load_diffusion_net(
        args.diffusion_checkpoint, 
        device=args.device,
        hr_mean_conditioning=args.hr_mean_conditioning
    )
    
    # Find samples
    print(f"\nSearching for timestamp: {args.timestamp}")
    file_path, local_idx, split_name = find_sample_by_timestamp(args.data_dir, args.timestamp)
    
    if file_path is None:
        print(f"Timestamp '{args.timestamp}' not found!")
        return
    
    print(f"Found in {split_name} split")
    
    # Load data
    with h5py.File(file_path, 'r') as f:
        img_lr = f['inputs'][local_idx]
        img_clean = f['targets'][local_idx]
    
    img_lr_tensor = torch.from_numpy(img_lr).float().unsqueeze(0).to(args.device)
    img_clean_tensor = torch.from_numpy(img_clean).float().unsqueeze(0)
    
    target_shape = img_clean_tensor.shape[-2:]
    
    print(f"Input shape: {img_lr_tensor.shape}")
    print(f"Target shape: {target_shape}")
    
    # denormalization target
    target_np = denormalize_data(img_clean_tensor.squeeze().numpy())
    data_shape = target_np.shape
    x_edges, y_edges = create_coordinate_grids(data_shape)
    
    # Determine sigma value based on sigma source
    if args.sigma_source == "percentile":
        sigma_inits, sigma_labels = sample_sigma_by_percentiles(args.percentiles)
        print(f"\nUse quantile sampling:")
        for label, sigma in zip(sigma_labels, sigma_inits):
            print(f"  {label}: σ = {sigma:.4f}")
        sigma_cap = None
        
    elif args.sigma_source == "truncated":
        if args.sigma_cap is None:
            # By default, P95 is used as the upper limit
            args.sigma_cap = percentiles['P95']
            print(f"\nNo sigma_cap specified, use P95 ={args.sigma_cap:.4f}")
        
        sigma_inits = sample_sigma_truncated(
            n_samples=args.num_predictions, 
            sigma_cap=args.sigma_cap, 
            seed=args.base_seed
        )
        sigma_labels = [f"σ_{i+1}" for i in range(len(sigma_inits))]
        sigma_cap = args.sigma_cap
        print(f"\nSampling using a truncated distribution (σ ≤{sigma_cap:.4f}):")
        for i, sigma in enumerate(sigma_inits):
            print(f"  σ_{i+1} = {sigma:.4f}")
            
    elif args.sigma_source == "fixed":
        if args.fixed_sigmas:
            sigma_inits = np.array(args.fixed_sigmas)
        else:
            sigma_inits = np.array([0.01, 0.05, 0.1])
        sigma_labels = [f"σ={s:.3f}" for s in sigma_inits]
        sigma_cap = None
        print(f"\nUse fixed sigma value:")
        for sigma in sigma_inits:
            print(f"  σ = {sigma:.4f}")

    elif args.sigma_source == "sweep":
        # Sigma scan mode: test multiple sigma values and output curves
        sigma_values = args.sweep_sigmas
        print(f"\nPerform Sigma scan:{sigma_values}")
        
        metrics_list = []
        for sigma in sigma_values:
            print(f"\n  Testing σ = {sigma:.4f}...")
            
            if args.sampling_mode == "single_step":
                prediction = v_prediction_sample_single_step_with_sigma(
                    diffusion_net=diffusion_net,
                    regression_net=regression_net,
                    img_lr=img_lr_tensor,
                    target_shape=target_shape,
                    sigma_init=sigma,
                    device=args.device,
                    seed=args.base_seed,
                    hr_mean_conditioning=args.hr_mean_conditioning,
                    n_samples=1,
                )
            else:
                prediction = v_prediction_sample_with_sigma_init(
                    diffusion_net=diffusion_net,
                    regression_net=regression_net,
                    img_lr=img_lr_tensor,
                    target_shape=target_shape,
                    sigma_init=sigma,
                    device=args.device,
                    num_steps=args.num_steps,
                    seed=args.base_seed,
                    hr_mean_conditioning=args.hr_mean_conditioning,
                    eta=args.eta,
                )
            
            pred_np = denormalize_data(prediction.squeeze().cpu().numpy())
            metrics = compute_metrics(pred_np, target_np)
            metrics_list.append(metrics)
            
            print(f"    RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, Corr={metrics['correlation']:.4f}")
        
        safe_timestamp = args.timestamp.replace(" ", "_").replace(":", "").replace("-", "")
        output_path = output_dir / f"sigma_sweep_{safe_timestamp}.png"
        visualize_sigma_sweep(sigma_values, metrics_list, str(output_path), args.timestamp)
        
        print(f"\n{'='*70}")
        print("Sigma sweep complete!")
        print(f"Output: {output_path}")
        print(f"{'='*70}")
        return
    
    elif args.sigma_source == "ensemble":
        # Ensemble mode: fixed sigma range, only change seed
        print(f"\nPerform Ensemble Sampling (N={args.ensemble_size})...")
        print(f"  Sigma range: [{1e-4:.0e}, {1e-2:.0e}]")
        print(f"  Base seed: {args.base_seed}")
        print(f"  Num steps: {args.num_steps}")
        
        # Generate ensemble predictions
        ensemble_mean, ensemble_std, ensemble_members = predict_ensemble(
            diffusion_net=diffusion_net,
            regression_net=regression_net,
            img_lr=img_lr_tensor,
            target_shape=target_shape,
            ensemble_size=args.ensemble_size,
            device=args.device,
            num_steps=args.num_steps,
            sigma_min=1e-4,
            sigma_max=1e-2,
            base_seed=args.base_seed,
            hr_mean_conditioning=args.hr_mean_conditioning,
        )
        
        # denormalization
        ensemble_mean_np = denormalize_data(ensemble_mean.squeeze().cpu().numpy())
        ensemble_std_np = ensemble_std.squeeze().cpu().numpy()
        ensemble_members_np = [denormalize_data(m.squeeze().cpu().numpy()) for m in ensemble_members]
        
        # Indicator for calculating the set mean
        metrics_mean = compute_metrics(ensemble_mean_np, target_np, compute_fss_flag=True)
        
        # Calculate metrics for members to display
        member_indices = args.member_indices
        # Make sure the index is within the valid range
        member_indices = [idx for idx in member_indices if 0 <= idx < len(ensemble_members_np)]
        if len(member_indices) < 3:
            # If not enough, add more
            for i in range(len(ensemble_members_np)):
                if i not in member_indices and len(member_indices) < 3:
                    member_indices.append(i)
        
        metrics_members = []
        for idx in member_indices[:3]:  # Only take the first 3
            member_metrics = compute_metrics(ensemble_members_np[idx], target_np, compute_fss_flag=False)
            metrics_members.append(member_metrics)
        
        # Visualization
        safe_timestamp = args.timestamp.replace(" ", "_").replace(":", "").replace("-", "")
        output_path = output_dir / f"corrdiff_panel_{safe_timestamp}.png"
        
        visualize_ensemble_panel(
            ensemble_mean=ensemble_mean_np,
            ensemble_std=ensemble_std_np,
            target=target_np,
            ensemble_members=ensemble_members_np,
            member_indices=member_indices[:3],
            timestamp=args.timestamp,
            metrics_mean=metrics_mean,
            metrics_members=metrics_members,
            output_path=str(output_path),
            x_edges=x_edges,
            y_edges=y_edges,
            ensemble_size=args.ensemble_size,
        )
        
        # Print indicators
        print(f"\nEnsemble Mean Metrics:")
        print(f"  RMSE: {metrics_mean['rmse']:.4f}")
        print(f"  MAE: {metrics_mean['mae']:.4f}")
        print(f"  Bias: {metrics_mean['bias']:.4f}")
        print(f"  Correlation: {metrics_mean['correlation']:.4f}")
        if 'fss_representative' in metrics_mean:
            print(f"  FSS@2mm(n=150): {metrics_mean['fss_representative']:.4f}")
        
        print(f"\nUncertainty Statistics:")
        print(f"  Mean Std: {np.nanmean(ensemble_std_np):.4f}")
        print(f"  Max Std: {np.nanmax(ensemble_std_np):.4f}")
        
        print(f"\n{'='*70}")
        print("Ensemble visualization complete!")
        print(f"Output: {output_path}")
        print(f"{'='*70}")
        return
    
    # Clip sigma_init for percentile / truncated / fixed modes
    sigma_min_inference = 0.02  # Consistent with training
    sigma_inits = np.maximum(sigma_inits, sigma_min_inference)
    sigma_inits_before = sigma_inits.copy()
    sigma_inits = np.minimum(sigma_inits, 3.0)  # Cap upper bound only
    if np.any(sigma_inits != sigma_inits_before):
        print(f"\n✅ sigma_init has restricted:")
        print(f"Make sure >= sigma_min ({sigma_min_inference}): applied")
        print(f"cap limit to 3.0: applied")
        print(f"Range before cropping: [{sigma_inits_before.min():.4f}, {sigma_inits_before.max():.4f}]")
        print(f"Range after cropping: [{sigma_inits.min():.4f}, {sigma_inits.max():.4f}]")
    else:
        print(f"\n✅ sigma_init range: [{sigma_inits.min():.4f}, {sigma_inits.max():.4f}] (ensured >={sigma_min_inference})")

    # Set the seed for each prediction
    # ChatGPT checkpoint 3: DDP/multi-card random number consistency
    # Ensure that the seed of each member is actually applied to torch, cuda, and numpy
    # If using DDP or multi-worker dataloader, you need to ensure that worker_init_fn does not reset the seed
    if args.use_same_noise_seed:
        seeds = [args.base_seed] * len(sigma_inits)
    else:
        seeds = [args.base_seed + i * 100 for i in range(len(sigma_inits))]
    
    # Validation: Make sure seeds are really different (if use_same_noise_seed=False)
    if not args.use_same_noise_seed and len(set(seeds)) != len(seeds):
        import warnings
        warnings.warn(f"Warning: seeds are duplicated! = seeds= seeds{seeds}")
    
    # Generate predictions
    predictions = []
    metrics_list = []
    
    # Print inference parameter confirmation (ChatGPT recommendation: prevent parameters from being overwritten)
    print(f"\n{'='*60}")
    print(f"📊 Inference parameter confirmation:")
    print(f"sigma_min: 0.02 (consistent with training)")
    print(f"sigma_init range: [{sigma_inits.min():.4f}, {sigma_inits.max():.4f}]")
    print(f"   eta: {args.eta} {'(deterministic sampling)' if args.eta == 0.0 else '(stochastic sampling)'}")
    # ChatGPT checkpoint F9: Hard protection for eta and churn has been added after args parsing (runtime error checking)
    
    # ChatGPT minimum check set 2: print the quantile points of inference sigma_init (if it is sampled)
    if len(sigma_inits) > 1:
        print(f"\n📊 Inference sigma_init quantile statistics (N={len(sigma_inits)}):")
        print(f"P50 (median):{np.percentile(sigma_inits, 50):.4f}")
        print(f"   P75: {np.percentile(sigma_inits, 75):.4f}")
        print(f"   P90: {np.percentile(sigma_inits, 90):.4f}")
        print(f"   P95: {np.percentile(sigma_inits, 95):.4f}")
        print(f"   P99: {np.percentile(sigma_inits, 99):.4f}")
    
    print(f"{'='*60}\n")
    
    # ChatGPT minimum check set 4: Print the mean/variance of seeds and latents member by member to confirm that they are really different
    print(f"\n📊 Member-by-member seed/latents statistics (confirm the source of randomness):")
    
    for i, (sigma_init, seed) in enumerate(zip(sigma_inits, seeds)):
        print(f"\n  Generating prediction {i+1}/{len(sigma_inits)}: σ_init={sigma_init:.4f}, seed={seed}, eta={args.eta}")
        
        # ChatGPT checkpoint D7: seed settings must actually affect "randn used to generate latents"
        # Problem: The generation of test_noise may "consume the RNG early", causing the actual x_t initialization noise used for sampling to become relevant
        # Solution: Use a separate Generator to generate test_noise, leaving the global RNG untouched
        # This will not affect the randomness of x_t = randn * sigma_steps[0] that is actually used for sampling
        g_test = torch.Generator(device=args.device).manual_seed(seed)
        test_noise = torch.randn(1, 1, target_shape[0], target_shape[1], device=args.device, generator=g_test)
        print(f"Initial noise statistics (use independent Generator, does not affect sampling RNG): mean={test_noise.mean().item():.6f}, std={test_noise.std().item():.6f}, min={test_noise.min().item():.6f}, max={test_noise.max().item():.6f}")
        
        if args.sampling_mode == "single_step":
            prediction = v_prediction_sample_single_step_with_sigma(
                diffusion_net=diffusion_net,
                regression_net=regression_net,
                img_lr=img_lr_tensor,
                target_shape=target_shape,
                sigma_init=sigma_init,
                device=args.device,
                seed=seed,
                hr_mean_conditioning=args.hr_mean_conditioning,
                n_samples=1,
            )
        else:
            prediction = v_prediction_sample_with_sigma_init(
                diffusion_net=diffusion_net,
                regression_net=regression_net,
                img_lr=img_lr_tensor,
                target_shape=target_shape,
                sigma_init=sigma_init,
                device=args.device,
                num_steps=args.num_steps,
                seed=seed,
                hr_mean_conditioning=args.hr_mean_conditioning,
                eta=args.eta,  # New: Passing eta parameter
            )
        
        pred_np = denormalize_data(prediction.squeeze().cpu().numpy())
        metrics = compute_metrics(pred_np, target_np)
        
        predictions.append(pred_np)
        metrics_list.append(metrics)
        
        print(f"    RMSE={metrics['rmse']:.4f}, MAE={metrics['mae']:.4f}, Corr={metrics['correlation']:.4f}")
    
    # Visualization
    safe_timestamp = args.timestamp.replace(" ", "_").replace(":", "").replace("-", "")
    output_path = output_dir / f"stochastic_{args.sigma_source}_{safe_timestamp}.png"
    
    visualize_stochastic_comparison(
        predictions=predictions,
        target=target_np,
        timestamp=args.timestamp,
        metrics_list=metrics_list,
        sigma_inits=sigma_inits.tolist(),
        sigma_labels=sigma_labels,
        seeds=seeds,
        output_path=str(output_path),
        x_edges=x_edges,
        y_edges=y_edges,
        sampling_mode=args.sampling_mode,
        num_steps=args.num_steps,
        sigma_cap=sigma_cap,
        sigma_source=args.sigma_source,
    )
    
    print(f"\n{'='*70}")
    print("Visualization complete!")
    print(f"Output: {output_path}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
