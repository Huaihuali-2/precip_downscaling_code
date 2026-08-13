"""
Radial average power spectral density (RAPSD), pysteps-compatible.

Matches pysteps.utils.spectral.rapsd binning (rounded radial distance in
Fourier grid, mean |FFT|^2 / N over bins). See pysteps license for original idea.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Module-level cache: keyed by (m, n) so r_grid is only built once per shape.
# For the standard 1372×1012 Nimrod grid this saves ~5 ms and ~11 MB allocation
# on every sample call.
# ---------------------------------------------------------------------------
_RGRID_CACHE: dict = {}


def _get_rgrid(m: int, n: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (r_grid_flat, r_range, counts), building and caching on first call."""
    key = (m, n)
    if key not in _RGRID_CACHE:
        if m % 2 == 1:
            s1 = np.s_[-int(m / 2) : int(m / 2) + 1]
        else:
            s1 = np.s_[-int(m / 2) : int(m / 2)]
        if n % 2 == 1:
            s2 = np.s_[-int(n / 2) : int(n / 2) + 1]
        else:
            s2 = np.s_[-int(n / 2) : int(n / 2)]
        yc, xc = np.ogrid[s1, s2]
        r_grid_flat = np.sqrt(yc * yc + xc * xc).round().astype(np.int32).ravel()
        l = max(m, n)
        if l % 2 == 1:
            r_range = np.arange(0, int(l / 2) + 1, dtype=np.int32)
        else:
            r_range = np.arange(0, int(l / 2), dtype=np.int32)
        n_bins = int(r_range[-1]) + 1
        counts = np.bincount(r_grid_flat, minlength=n_bins)
        counts = np.where(counts > 0, counts, 1).astype(np.float64)
        _RGRID_CACHE[key] = (r_grid_flat, r_range, counts)
    return _RGRID_CACHE[key]


def rapsd_1d(field: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute 1D radially averaged PSD for a single 2D real field.

    Args:
        field: shape (m, n), finite values (NaNs must be removed beforehand by
               the caller; accumulate_field applies nan_to_num before calling here).

    Returns:
        rapsd: 1D array, length depends on l = max(m, n) (same as pysteps).
        r_bins: integer radial indices used (0 .. l/2-1 or l/2 inclusive if odd).
    """
    if field.ndim != 2:
        raise ValueError(f"field must be 2D, got shape {field.shape}")

    m, n = field.shape
    r_flat, r_range, safe_counts = _get_rgrid(m, n)

    psd = np.fft.fftshift(np.fft.fft2(field.astype(np.float64)))
    p_flat = (np.abs(psd) ** 2 / psd.size).ravel()

    n_bins = int(r_range[-1]) + 1
    sums = np.bincount(r_flat, weights=p_flat, minlength=n_bins)
    out = (sums / safe_counts)[r_range].astype(np.float64)
    return out, r_range


def rapsd_radial_freq(l: int, d: float = 1.0) -> np.ndarray:
    """Fourier frequency axis paired with r_bins (pysteps rapsd return_freq)."""
    freq = np.fft.fftfreq(l, d=d)
    if l % 2 == 1:
        r_range = np.arange(0, int(l / 2) + 1)
    else:
        r_range = np.arange(0, int(l / 2))
    return freq[r_range].astype(np.float64)
