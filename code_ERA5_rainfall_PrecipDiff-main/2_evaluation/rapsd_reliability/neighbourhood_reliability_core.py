"""
Neighbourhood exceedance fractions (spatial "probabilities") and reliability binning.

Forecast value p_ij: fraction of pixels in an n×n window (odd side length, avg_pool
with zero-padding outside domain — same convention as calculate_fss/fss_metrics_correct)
where the binary exceedance field is 1.

Verification value o_ij: same quantity from observations (radar/Nimrod target).

Reliability accumulation: histogram p into bins over [0,1]; within each bin,
record sum(p), sum(o), and count — mean(p) vs mean(o) plotted as reliability curve.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def odd_square_kernel_from_physical_neighbourhood(
    neighbourhood_side_km: float, grid_spacing_km: float
) -> int:
    """
    Map physical neighbourhood extent to odd kernel size (pixels per side).

    neighbourhood_side_km: square window side length in km (e.g. 100 km).
    """
    if grid_spacing_km <= 0:
        raise ValueError("grid_spacing_km must be positive")
    n = int(round(float(neighbourhood_side_km) / float(grid_spacing_km)))
    n = max(n, 1)
    if n % 2 == 0:
        n += 1
    return n


def neighbourhood_fraction_field(
    binary_exceedance: torch.Tensor,
    kernel_size: int,
) -> torch.Tensor:
    """
    GPU/CPU PyTorch implementation via avg_pool2d.

    Args:
        binary_exceedance: (H, W) or (1, H, W) float32 {0,1}
    Returns:
        fraction field (H, W) float32 — neighbourhood mean exceedance fraction.
    """
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be odd, got {kernel_size}")
    if binary_exceedance.dim() == 2:
        x = binary_exceedance.unsqueeze(0).unsqueeze(0)
    elif binary_exceedance.dim() == 3:
        x = binary_exceedance.unsqueeze(0)
    elif binary_exceedance.dim() == 4:
        x = binary_exceedance
    else:
        raise ValueError(f"Unexpected shape {tuple(binary_exceedance.shape)}")
    pad = kernel_size // 2
    out = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)
    return out.squeeze(0).squeeze(0)


def neighbourhood_fraction_field_np(
    binary_exceedance: np.ndarray,
    kernel_size: int,
) -> np.ndarray:
    """
    Pure NumPy / CPU implementation using uniform_filter (faster when no GPU needed).

    Args:
        binary_exceedance: (H, W) float or bool array {0,1}
    Returns:
        fraction field (H, W) float64.
    """
    from scipy.ndimage import uniform_filter
    if kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be odd, got {kernel_size}")
    arr = np.asarray(binary_exceedance, dtype=np.float64)
    # mode='constant' with cval=0 matches avg_pool2d zero-padding
    return uniform_filter(arr, size=kernel_size, mode="constant", cval=0.0)


def default_bin_edges(num_bins: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, num_bins + 1, dtype=np.float64)


def accumulate_reliability_bins(
    p_forecast: np.ndarray,
    o_obs: np.ndarray,
    valid_centre_mask: np.ndarray,
    edges: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sum forecast, sum observation, counts per histogram bin (vectorized).

    valid_centre_mask: bool (H,W) — pixel included only if True (typically Nimrod-valid).
    """
    if p_forecast.shape != o_obs.shape or p_forecast.shape != valid_centre_mask.shape:
        raise ValueError("p_forecast, o_obs and valid_centre_mask must share shape")
    p = np.asarray(p_forecast, dtype=np.float64).ravel()
    o = np.asarray(o_obs, dtype=np.float64).ravel()
    v = np.asarray(valid_centre_mask, dtype=bool).ravel()
    p = p[v]
    o = o[v]
    nb = len(edges) - 1
    # np.digitize: bin index 1..nb for values in [edges[0], edges[-1]]
    # right=False means bins are [edge[i], edge[i+1])
    bin_idx = np.digitize(p, edges[1:-1], right=False)  # 0..nb-1
    # Use bincount for vectorized sums
    sum_p = np.bincount(bin_idx, weights=p, minlength=nb).astype(np.float64)
    sum_o = np.bincount(bin_idx, weights=o, minlength=nb).astype(np.float64)
    counts = np.bincount(bin_idx, minlength=nb).astype(np.int64)
    return sum_p, sum_o, counts


def brier_neighbourhood_sparse(
    p_forecast: np.ndarray,
    o_obs: np.ndarray,
    valid_centre_mask: np.ndarray,
    max_pixels_per_sample: int | None = None,
    rng: np.random.Generator | None = None,
) -> Tuple[float, int]:
    """
    Mean squared difference (p-o)^2 over valid pixels; optional uniform subsampling
    for variance / memory control.
    Returns (mse_sum, count) merged across calls as sum_mse += mse*m, n += count.
    """
    p = np.asarray(p_forecast, dtype=np.float64).ravel()
    o = np.asarray(o_obs, dtype=np.float64).ravel()
    v = np.asarray(valid_centre_mask, dtype=bool).ravel()
    p = p[v]
    o = o[v]
    n = int(p.size)
    if n == 0:
        return 0.0, 0
    if max_pixels_per_sample is not None and n > max_pixels_per_sample:
        if rng is None:
            rng = np.random.default_rng()
        sel = rng.choice(n, size=max_pixels_per_sample, replace=False)
        p = p[sel]
        o = o[sel]
        n = max_pixels_per_sample
    diff = p - o
    return float(np.dot(diff, diff)), n


def accumulate_reliability_and_brier(
    p_forecast: np.ndarray,
    o_obs: np.ndarray,
    valid_centre_mask: np.ndarray,
    edges: np.ndarray,
    brier_subsample: int | None = None,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    """
    Combined reliability binning + Brier, sharing one mask operation.

    Returns:
        sum_p, sum_o, counts (per bin), brier_ss, brier_n
    """
    if p_forecast.shape != o_obs.shape or p_forecast.shape != valid_centre_mask.shape:
        raise ValueError("p_forecast, o_obs and valid_centre_mask must share shape")
    p = np.asarray(p_forecast, dtype=np.float64).ravel()
    o = np.asarray(o_obs, dtype=np.float64).ravel()
    v = np.asarray(valid_centre_mask, dtype=bool).ravel()
    p = p[v]
    o = o[v]

    # Reliability binning (vectorized)
    nb = len(edges) - 1
    bin_idx = np.digitize(p, edges[1:-1], right=False)
    sum_p = np.bincount(bin_idx, weights=p, minlength=nb).astype(np.float64)
    sum_o = np.bincount(bin_idx, weights=o, minlength=nb).astype(np.float64)
    counts = np.bincount(bin_idx, minlength=nb).astype(np.int64)

    # Brier
    n = int(p.size)
    if n == 0:
        return sum_p, sum_o, counts, 0.0, 0
    if brier_subsample is not None and n > brier_subsample:
        if rng is None:
            rng = np.random.default_rng()
        sel = rng.choice(n, size=brier_subsample, replace=False)
        diff = p[sel] - o[sel]
        brier_n = brier_subsample
    else:
        diff = p - o
        brier_n = n
    brier_ss = float(np.dot(diff, diff))
    return sum_p, sum_o, counts, brier_ss, brier_n

