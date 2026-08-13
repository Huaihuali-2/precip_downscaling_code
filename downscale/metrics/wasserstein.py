"""Core implementation of three perceptual/distribution quality metrics:

  1. WD — Wasserstein Distance (Earth Mover's Distance, 1D)
           Measures the difference in probability distributions of valid pixel precipitation values
           After per-sample calculation, take the average value on the entire data set.

  2. LPIPS — Learned Perceptual Image Patch Similarity
           Cosine distance of AlexNet features (3 layers) pretrained using torchvision
           Single channel field → copy 3 channels → normalize to [-1, 1]
           The masked area is set to -1.0 (corresponding to 0 mm/h) in both predictions and observations
           per-sample calculate and average

  3. LSD — Log-Spectral Distance
           Compute log spectral difference in frequency domain (radial average of 2D power spectrum)
           LSD = sqrt(mean( (log10(S_pred/S_obs))^2 ))
           per-sample calculate and average

Dependencies:
  scipy(wasserstein_distance)
  torch, torchvision (LPIPS)
  numpy(LSD)

Installation instructions (if missing):
  pip install scipy torchvision

Note: If you need to use the official lpips library, you can replace the PerceptualLoss implementation:
  pip install lpips
  Then change PerceptualLoss to lpips.LPIPS(net='alex')"""

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models
from scipy.stats import wasserstein_distance as _scipy_wd


# ============================================================================
# NIMROD normalization constant (consistent with other scripts)
# ============================================================================
SQRT_MIN = 0.0
SQRT_MAX = 181.01657104492188


# ============================================================================
# Auxiliary: map mm/h field back to [-1, 1] (for LPIPS input)
# ============================================================================

def mmh_to_norm(x_mmh: np.ndarray) -> np.ndarray:
    """mm/h → [-1, 1] (sqrt normalized, consistent with training)"""
    sqrt_data = np.sqrt(np.maximum(x_mmh, 0.0) * 32.0)
    sqrt_data = np.clip(sqrt_data, SQRT_MIN, SQRT_MAX)
    return (sqrt_data - SQRT_MIN) / (SQRT_MAX - SQRT_MIN) * 2.0 - 1.0


# ============================================================================
# 1. WD — Wasserstein Distance
# ============================================================================

def compute_wd(pred_mmh: np.ndarray,
               obs_mmh: np.ndarray,
               valid_mask: np.ndarray) -> float:
    """Calculate the Wasserstein Distance (1D, effective pixel distribution) between predictions and observations for a single frame.

    parameters
    ----
    pred_mmh: (H, W) float, predicted precipitation mm/h
    obs_mmh: (H, W) float, observed precipitation mm/h
    valid_mask: (H, W) bool, True = valid pixels

    Return
    ----
    float, WD value (unit: mm/h)"""
    p = pred_mmh[valid_mask].astype(np.float64)
    o = obs_mmh[valid_mask].astype(np.float64)
    if len(p) == 0:
        return float('nan')
    return float(_scipy_wd(p, o))


# ============================================================================
# 2. LPIPS — Perceptual Similarity (AlexNet Features)
# ============================================================================

class PerceptualLoss(nn.Module):
    """Perceptual distance based on torchvision pre-trained AlexNet.

    Extract the features of the first 3 convolution blocks and calculate the sum of L2 differences of the normalized features of each layer.
    This is consistent with the design idea of the official lpips library, but the linear weights are all 1
    (Simplified version, suitable for relative comparison rather than absolute quantification).

    If full consistency with official LPIPS is required:
        pip install lpips
        loss_fn = lpips.LPIPS(net='alex')"""

    # Segmentation index of each Conv Block in AlexNet features module
    _ALEX_SLICES = [
        slice(0, 3),   # Conv1 + ReLU
        slice(3, 6),   # MaxPool + Conv2 + ReLU
        slice(6, 8),   # MaxPool + Conv3
    ]

    def __init__(self, device: torch.device):
        super().__init__()
        alex = tv_models.alexnet(weights=tv_models.AlexNet_Weights.IMAGENET1K_V1)
        feats = alex.features
        self.blocks = nn.ModuleList([
            feats[s] for s in self._ALEX_SLICES
        ])
        for p in self.parameters():
            p.requires_grad_(False)
        self.to(device)
        self.device = device

        # ImageNet normalization parameters (used during AlexNet pre-training)
        mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.register_buffer('mean', mean)
        self.register_buffer('std',  std)

    @torch.no_grad()
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """parameters
        ----
        pred, target: (1, 1, H, W) float, value range [-1, 1]

        Return
        ----
        scalar Tensor, perception distance (the smaller, the more similar)"""
        # Single channel → 3 channels
        p3 = pred.repeat(1, 3, 1, 1)
        t3 = target.repeat(1, 3, 1, 1)

        # [-1,1] → [0,1] → ImageNet normalization
        p3 = (p3 + 1.0) / 2.0
        t3 = (t3 + 1.0) / 2.0
        p3 = (p3 - self.mean) / self.std
        t3 = (t3 - self.mean) / self.std

        loss = torch.zeros(1, device=self.device)
        xp, xt = p3, t3
        for block in self.blocks:
            xp = block(xp)
            xt = block(xt)
            # Calculate L2 after normalizing features
            fp = xp / (xp.norm(dim=1, keepdim=True) + 1e-10)
            ft = xt / (xt.norm(dim=1, keepdim=True) + 1e-10)
            loss = loss + (fp - ft).pow(2).mean()

        return loss


def compute_lpips(pred_mmh: np.ndarray,
                  obs_mmh:  np.ndarray,
                  valid_mask: np.ndarray,
                  lpips_model: PerceptualLoss,
                  device: torch.device) -> float:
    """Calculate single frame LPIPS (Perceptual Similarity).

    The masked area (valid_mask=False) is set to -1.0 (corresponding to 0 mm/h) in both prediction and observation to ensure symmetry.

    parameters
    ----
    pred_mmh: (H, W) float, predicted precipitation mm/h
    obs_mmh: (H, W) float, observed precipitation mm/h
    valid_mask: (H, W) bool, True = valid pixels
    lpips_model: PerceptualLoss instance
    device:torch.device

    Return
    ----
    float, LPIPS value (the smaller, the more similar)"""
    # Convert to normalized space [-1, 1]
    p_norm = mmh_to_norm(pred_mmh).astype(np.float32)   # (H, W)
    o_norm = mmh_to_norm(obs_mmh).astype(np.float32)

    # Set the masked area to -1.0 (in normalized space -1.0 corresponds to 0 mm/h)
    # Note: 0.0 corresponds to ~256 mm/h, which will contaminate nearby effective pixels through the convolution receptive field.
    inv_mask = ~valid_mask
    p_norm[inv_mask] = -1.0
    o_norm[inv_mask] = -1.0

    p_t = torch.from_numpy(p_norm).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)
    o_t = torch.from_numpy(o_norm).unsqueeze(0).unsqueeze(0).to(device)

    with torch.no_grad():
        val = lpips_model(p_t, o_t)

    result = float(val.item())
    del p_t, o_t
    return result


# ============================================================================
# 3. LSD — Log-Spectral Distance
# ============================================================================

_rps_cache = {}   # {(H, W): (r_flat, count, max_r, window)}


def _get_rps_cache(H: int, W: int):
    """Cache radial index and Hann window (images of the same size are only calculated once)"""
    key = (H, W)
    if key not in _rps_cache:
        wy = np.hanning(H).astype(np.float64)
        wx = np.hanning(W).astype(np.float64)
        window = np.outer(wy, wx)

        cy, cx = H // 2, W // 2
        yi, xi = np.indices((H, W), dtype=np.int32)
        r = np.sqrt((yi - cy) ** 2 + (xi - cx) ** 2).astype(np.int32)

        max_r = min(cy, cx)
        valid = r < max_r
        r_flat = r[valid]

        count = np.bincount(r_flat, minlength=max_r).astype(np.float64)
        count = np.maximum(count, 1.0)

        _rps_cache[key] = (r_flat, count, max_r, window, valid)
    return _rps_cache[key]


def _radial_power_spectrum(field: np.ndarray) -> np.ndarray:
    """Calculates the radially averaged power spectral density of a 2D field.

    Steps:
      1. Apply 2D Hann window (reduce spectrum leakage)
      2. 2D FFT → Power Spectrum
      3. fftshift to center
      4. Radial averaging (by integer radius bin, using cache index)

    Return
    ----
    spectrum: (max_r,) float64, max_r = min(H//2, W//2)"""
    H, W = field.shape
    r_flat, count, max_r, window, valid = _get_rps_cache(H, W)

    field_w = field.astype(np.float64) * window

    F = np.fft.fft2(field_w)
    P = np.abs(F) ** 2
    P = np.fft.fftshift(P)

    P_flat = P[valid]
    weight_sum = np.bincount(r_flat, weights=P_flat, minlength=max_r)

    return (weight_sum / count)[:max_r]


def compute_lsd(pred_mmh: np.ndarray,
                obs_mmh:  np.ndarray,
                valid_mask: np.ndarray,
                eps: float = 1e-10) -> float:
    """Calculate single frame Log-Spectral Distance.

    Set the masked area (valid_mask=False) to 0 and calculate the FFT.

    LSD = sqrt( mean_k( (log10(S_pred(k)) - log10(S_obs(k)))^2 ) )

    parameters
    ----
    pred_mmh: (H, W) float, predicted precipitation mm/h
    obs_mmh: (H, W) float, observed precipitation mm/h
    valid_mask: (H, W) bool, True = valid pixels
    eps: Minimum value of power spectrum to prevent zero

    Return
    ----
    float, LSD value (dimensionless, log10 units)"""
    inv_mask = ~valid_mask
    p = pred_mmh.copy().astype(np.float64)
    o = obs_mmh.copy().astype(np.float64)
    p[inv_mask] = 0.0
    o[inv_mask] = 0.0

    S_pred = _radial_power_spectrum(p)
    S_obs  = _radial_power_spectrum(o)

    log_diff = np.log10(np.maximum(S_pred, eps)) - np.log10(np.maximum(S_obs, eps))
    return float(np.sqrt(np.mean(log_diff ** 2)))


# ============================================================================
# Cumulative statistical structure (per-sample indicator average)
# ============================================================================

def empty_metric_stats() -> dict:
    """Initialize the cumulative statistics of the three indicators (per-metric independent counts, including the sum of squares for standard deviation)"""
    return {
        'wd_sum':       0.0,
        'wd_sq_sum':    0.0,
        'wd_count':     0,
        'lpips_sum':    0.0,
        'lpips_sq_sum': 0.0,
        'lpips_count':  0,
        'lsd_sum':      0.0,
        'lsd_sq_sum':   0.0,
        'lsd_count':    0,
        'count':        0,
    }


def accumulate_metrics(stats: dict,
                       wd_val: float,
                       lpips_val: float,
                       lsd_val: float) -> None:
    """Accumulate single frame indicator values ​​into the stats dictionary (NaN is not included in the count of the corresponding indicator)"""
    if np.isfinite(wd_val):
        stats['wd_sum']      += wd_val
        stats['wd_sq_sum']   += wd_val ** 2
        stats['wd_count']    += 1
    if np.isfinite(lpips_val):
        stats['lpips_sum']   += lpips_val
        stats['lpips_sq_sum']+= lpips_val ** 2
        stats['lpips_count'] += 1
    if np.isfinite(lsd_val):
        stats['lsd_sum']     += lsd_val
        stats['lsd_sq_sum']  += lsd_val ** 2
        stats['lsd_count']   += 1
    stats['count'] += 1


def compute_final_metrics(stats: dict) -> dict:
    """Compute final mean and standard deviation from cumulative statistics (per-metric independent counts)"""
    n = stats['count']
    if n == 0:
        return {
            'wd': float('nan'), 'wd_std': float('nan'),
            'lpips': float('nan'), 'lpips_std': float('nan'),
            'lsd': float('nan'), 'lsd_std': float('nan'),
            'n_samples': 0,
        }

    def _mean_std(key):
        c = stats[f'{key}_count']
        if c < 1:
            return float('nan'), float('nan')
        mean = stats[f'{key}_sum'] / c
        if c < 2 or f'{key}_sq_sum' not in stats:
            return mean, 0.0
        var = stats[f'{key}_sq_sum'] / c - mean ** 2
        return mean, max(var, 0.0) ** 0.5

    wd_m, wd_s = _mean_std('wd')
    lp_m, lp_s = _mean_std('lpips')
    ls_m, ls_s = _mean_std('lsd')
    return {
        'wd': wd_m, 'wd_std': wd_s,
        'lpips': lp_m, 'lpips_std': lp_s,
        'lsd': ls_m, 'lsd_std': ls_s,
        'n_samples': n,
    }


def print_metrics(name: str, m: dict) -> None:
    """Format and print indicator results (mean ± standard deviation)"""
    def _f(v, std=None):
        if v is None or (isinstance(v, float) and v != v):
            return "N/A"
        if std is not None and isinstance(std, float) and np.isfinite(std) and std > 0:
            return f"{v:.4f}±{std:.4f}"
        return f"{v:.6f}"

    print(f"\n  {name}")
    if m is None or m.get('n_samples', 0) == 0:
        print("No data")
        return
    print(f"    WD    = {_f(m['wd'], m.get('wd_std')):>20}  mm/h  (Wasserstein Distance)")
    print(f"    LPIPS = {_f(m['lpips'], m.get('lpips_std')):>20}        (Perceptual Similarity)")
    print(f"    LSD   = {_f(m['lsd'], m.get('lsd_std')):>20}        (Log-Spectral Distance)")
    print(f"N frames ={m['n_samples']:>20,}")


def print_comparison_table(results: dict) -> None:
    """Print a multi-model comparison table (mean ± standard deviation)"""
    model_names = list(results.keys())
    col_w = 24
    print(f"\n{'Metric':<10}" + "".join(f"{n:<{col_w}}" for n in model_names))
    print("-" * (10 + col_w * len(model_names)))

    def _f(v, std=None):
        if v is None or (isinstance(v, float) and v != v):
            return "N/A"
        if std is not None and isinstance(std, float) and np.isfinite(std) and std > 0:
            return f"{v:.4f}±{std:.4f}"
        return f"{v:.6f}"

    for key in ['wd', 'lpips', 'lsd']:
        row = f"{key.upper():<10}"
        for n in model_names:
            m = results.get(n)
            val = m[key] if (m is not None and key in m) else float('nan')
            std = m.get(f'{key}_std') if m is not None else None
            row += f"{_f(val, std):<{col_w}}"
        print(row)
    print("-" * (10 + col_w * len(model_names)))
