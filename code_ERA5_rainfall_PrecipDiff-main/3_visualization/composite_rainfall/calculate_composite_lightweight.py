"""Calculate lightweight_corrdiff multi-model time composite plots (Composite plots)

In the process of traversing the test set, the following model/observation spatial fields are accumulated:
  - NIMROD (observation, as target)
  - UNet++(best_regression_model.pth)
  - Diffusion t-EDM ν=5 (checkpoints_diffusion_v2_tedm_nu5/best_diffusion_v2.pth)
  - UKV T+0 / T+6

Two statistics (--stat) are supported:
  - mean: time average precipitation rate (mm/h) = sum / count
  - sum: accumulated precipitation over time (mm) = sum × hours_per_sample
         (Default hours_per_sample=1.0, i.e. each sample represents 1 hour)

Default weights are consistent with the calculate_SAL / calculate-FSS script:
  - UNet++: ../checkpoints/best_regression_model.pth
  - Diffusion: checkpoints_diffusion_v2_tedm_nu5/best_diffusion_v2.pth
  - Regression (for diffusion): ../checkpoints/best_regression_model.pth
  - UKV: /path/to/ukv_precipitation

Denormalization instructions:
  - NIMROD / UNet++ / Diffusion → denormalize_nimrod() (including ÷32)
  - UKV → unit conversion kg/m²/s × 3600 → mm/h (excluding ÷32)

How to use:
    # Annual average precipitation rate (old behavior)
    python calculate_composite_lightweight.py --device cuda --stat mean --save_npy

    # Year cumulative precipitation (mm)
    python calculate_composite_lightweight.py --device cuda --stat sum --save_npy"""

from __future__ import annotations

import argparse
import gc
import sys
import traceback
from pathlib import Path
# Ensure 1_model and evaluation helpers are importable
_ROOT = Path(__file__).resolve().parents[2]
_EVAL = _ROOT / "2_evaluation"
sys.path.insert(0, str(_ROOT / "1_model"))
sys.path.insert(0, str(_EVAL / "common"))
sys.path.insert(0, str(_EVAL / "fss"))
sys.path.insert(0, str(_EVAL / "sal"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from typing import Dict, Optional, Tuple

import h5py
import matplotlib.pyplot as plt
import matplotlib.colors as colors
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import numpy as np
import torch
from tqdm import tqdm
import warnings

SCRIPT_DIR = Path(__file__).resolve().parent
CORRDIFF_DIR = _ROOT

from lightweight_corrdiff import LightweightCorrDiff
from calculate_fss import load_diffusion_model, predict_diffusion_single_sigma
from osgb import create_coordinate_grids

# Shared UKV I/O helpers
from ukv_io import (
    find_ukv_file,
    load_ukv_mmh,
    parse_timestamp,
)

warnings.filterwarnings("ignore")

# ============================================================================
# constant
# ============================================================================

SQRT_MIN = 0.0
SQRT_MAX = 181.01657104492188

OSGB_X_LEFT = -177720.2
OSGB_X_RIGHT = 833391.0
OSGB_Y_BOTTOM = -15992.8
OSGB_Y_TOP = 1355818.3

TARGET_HEIGHT = 1372
TARGET_WIDTH = 1012

DEFAULT_REGRESSION_CHECKPOINT = str(CORRDIFF_DIR / "checkpoints" / "best_regression_model.pth")
DEFAULT_DIFFUSION_CHECKPOINT = str(
    CORRDIFF_DIR / "checkpoints_diffusion_v2_tedm_nu5" / "best_diffusion_v2.pth"
)
DEFAULT_TEST_DATA_DIR = "/path/to/qpe_dataset"
DEFAULT_UKV_DATA_DIR = "/path/to/ukv_precipitation"
DEFAULT_MASK_FILE = str(CORRDIFF_DIR / "evaluation_mask" / "nimrod_missing_mask.npy")

MODEL_KEYS = ["nimrod", "unetpp", "diffusion_nu5", "ukv_t0", "ukv_t6"]
MODEL_TITLES = {
    "nimrod": "NIMROD",
    "unetpp": "UNet++",
    "diffusion_nu5": "Diffusion (t-EDM ν=5)",
    "ukv_t0": "UKV T+0",
    "ukv_t6": "UKV T+6",
}

CHECKPOINT_INTERVAL = 500


# ============================================================================
# Utility function
# ============================================================================

def denormalize_nimrod(data, sqrt_min=SQRT_MIN, sqrt_max=SQRT_MAX):
    """NIMROD / model output: [-1,1] → mm/h (including ÷32)"""
    if torch.is_tensor(data):
        sqrt_val = (data + 1.0) / 2.0 * (sqrt_max - sqrt_min) + sqrt_min
        return torch.clamp(sqrt_val ** 2 / 32.0, min=0.0)
    arr = np.asarray(data, dtype=np.float64)
    sqrt_val = (arr + 1.0) / 2.0 * (sqrt_max - sqrt_min) + sqrt_min
    return np.maximum(sqrt_val ** 2 / 32.0, 0.0)


def load_evaluation_mask(mask_path: str) -> np.ndarray:
    """True = valid, False = missing"""
    mask = np.load(Path(mask_path))
    if mask.shape == (TARGET_WIDTH, TARGET_HEIGHT):
        mask = mask.T
    elif mask.shape != (TARGET_HEIGHT, TARGET_WIDTH):
        raise ValueError(
            f"Mask shape {mask.shape} != expected ({TARGET_HEIGHT}, {TARGET_WIDTH})"
        )
    if mask.dtype != bool:
        mask = mask.astype(bool)
    evaluation_mask = ~mask
    valid_cnt = int(evaluation_mask.sum())
    total_cnt = evaluation_mask.size
    print(
        f"✓ Mask: shape={evaluation_mask.shape}, "
        f"valid={valid_cnt:,} ({valid_cnt / total_cnt:.1%})"
    )
    return evaluation_mask


def peek_student_t_nu_from_checkpoint(checkpoint_path: str) -> float:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    nu = float(ckpt.get("student_t_nu", 0.0))
    del ckpt
    return nu


def init_spatial_accumulator() -> Dict:
    return {"sum": None, "count": None, "n_samples": 0}


def accumulate_spatial(accum: Dict, field: np.ndarray, valid_mask: np.ndarray) -> None:
    """Perform online accumulation of [H,W] fields at a single time step (only valid pixels participate)"""
    if accum["sum"] is None:
        accum["sum"] = np.zeros(field.shape, dtype=np.float64)
        accum["count"] = np.zeros(field.shape, dtype=np.int32)

    valid = valid_mask & np.isfinite(field)
    accum["sum"] += np.where(valid, field, 0.0)
    accum["count"] += valid.astype(np.int32)
    accum["n_samples"] += 1


def finalize_spatial_average(accum: Dict) -> Tuple[np.ndarray, int]:
    """Time average precipitation rate (mm/h)."""
    if accum["sum"] is None:
        return None, 0
    avg = np.where(accum["count"] > 0, accum["sum"] / accum["count"], np.nan)
    return avg, accum["n_samples"]


def finalize_spatial_sum(
    accum: Dict, hours_per_sample: float = 1.0
) -> Tuple[np.ndarray, int]:
    """Time-accumulated precipitation (mm).

    Each sample is the instantaneous precipitation rate per hour (mm/h); multiply by hours_per_sample to get the mm contribution of that sample.
    Missing test moments do not participate in accumulation (consistent with the valid mask in averaging)."""
    if accum["sum"] is None:
        return None, 0
    total = np.where(
        accum["count"] > 0,
        accum["sum"] * float(hours_per_sample),
        np.nan,
    )
    return total, accum["n_samples"]


def finalize_spatial_field(
    accum: Dict, stat: str = "mean", hours_per_sample: float = 1.0
) -> Tuple[np.ndarray, int]:
    if stat == "sum":
        return finalize_spatial_sum(accum, hours_per_sample=hours_per_sample)
    if stat == "mean":
        return finalize_spatial_average(accum)
    raise ValueError(f"Unknown stat={stat!r}; expected 'mean' or 'sum'")


def stat_units(stat: str) -> str:
    return "mm" if stat == "sum" else "mm/h"


def stat_title(stat: str) -> str:
    return "Annual Accumulated Rainfall" if stat == "sum" else "Annual Mean Rainfall Rate"


def suggest_plot_levels(vmax: float) -> list:
    """Gives readable discrete levels by the upper limit of the color scale."""
    if vmax <= 0.5:
        levels = [0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, vmax]
    elif vmax <= 1.0:
        levels = [0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, vmax]
    elif vmax <= 2.0:
        levels = [0, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5, vmax]
    elif vmax <= 3.0:
        levels = [0, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2.0, vmax]
    elif vmax <= 5.0:
        levels = [0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 3.0, vmax]
    elif vmax <= 50:
        levels = [0, 1, 2, 5, 10, 15, 20, 30, vmax]
    elif vmax <= 200:
        levels = [0, 10, 20, 40, 60, 80, 100, 150, vmax]
    elif vmax <= 500:
        levels = [0, 25, 50, 100, 150, 200, 300, 400, vmax]
    elif vmax <= 1500:
        levels = [0, 100, 200, 400, 600, 800, 1000, 1200, vmax]
    else:
        levels = [0, 200, 400, 600, 800, 1000, 1500, 2000, vmax]
    if levels[-1] != vmax:
        levels[-1] = vmax
    # Guaranteed to be strictly incremental
    cleaned = [levels[0]]
    for v in levels[1:]:
        if v > cleaned[-1]:
            cleaned.append(v)
    return cleaned


def _remap_bn_to_norm(state_dict):
    """Remap old checkpoint keys: bn1->norm1, bn2->norm2."""
    new_sd = {}
    for k, v in state_dict.items():
        new_k = k.replace(".bn1.", ".norm1.").replace(".bn2.", ".norm2.")
        new_sd[new_k] = v
    if any(k != nk for k, nk in zip(state_dict.keys(), new_sd.keys())):
        print("  (remapped bn1/bn2 -> norm1/norm2 for UNet++ compatibility)")
    return new_sd


def load_unetpp_model(checkpoint_path: str, device: str, args) -> LightweightCorrDiff:
    model = LightweightCorrDiff(
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        base_channels=args.base_channels,
        depth=args.depth,
        img_resolution=args.img_resolution,
        lr_resolution=args.lr_resolution,
        hr_mean_conditioning=args.hr_mean_conditioning,
    ).to(device)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        sd = _remap_bn_to_norm(ckpt["model_state_dict"])
    elif "regression_net" in ckpt:
        sd = _remap_bn_to_norm(ckpt["regression_net"])
    else:
        sd = _remap_bn_to_norm(ckpt)
    model.regression_net.load_state_dict(sd)
    print(f"  ✓ UNet++ loaded: {checkpoint_path}")
    model.eval()
    return model


def extract_hw(out_tensor: torch.Tensor) -> np.ndarray:
    out_np = out_tensor.detach().cpu().numpy()
    if out_np.ndim == 4:
        out_np = out_np[0, 0]
    elif out_np.ndim == 3:
        out_np = out_np[0]
    return out_np


def save_resume_checkpoint(
    ckpt_path: Path,
    sample_idx: int,
    accumulators: Dict[str, Dict],
    ok_counts: Dict[str, int],
    fail_counts: Dict[str, int],
) -> None:
    data = {
        "sample_idx": np.array([sample_idx]),
        "ok_counts": np.array([ok_counts[k] for k in MODEL_KEYS]),
        "fail_counts": np.array([fail_counts.get("ukv_t0", 0), fail_counts.get("ukv_t6", 0)]),
    }
    for key in MODEL_KEYS:
        acc = accumulators[key]
        if acc["sum"] is not None:
            data[f"{key}_sum"] = acc["sum"]
            data[f"{key}_count"] = acc["count"]
            data[f"{key}_n_samples"] = np.array([acc["n_samples"]])
    np.savez_compressed(ckpt_path, **data)
    print(f"\n  ✓ Resume checkpoint saved: {ckpt_path} (sample {sample_idx})")


def load_resume_checkpoint(ckpt_path: Path, accumulators: Dict[str, Dict]) -> Tuple[int, Dict[str, int], Dict[str, int]]:
    ckpt = np.load(ckpt_path)
    start_idx = int(ckpt["sample_idx"][0]) + 1
    ok_counts = {k: int(v) for k, v in zip(MODEL_KEYS, ckpt["ok_counts"])}
    fail_counts = {
        "ukv_t0": int(ckpt["fail_counts"][0]),
        "ukv_t6": int(ckpt["fail_counts"][1]),
    }
    for key in MODEL_KEYS:
        sum_key = f"{key}_sum"
        if sum_key in ckpt:
            accumulators[key]["sum"] = ckpt[sum_key]
            accumulators[key]["count"] = ckpt[f"{key}_count"]
            accumulators[key]["n_samples"] = int(ckpt[f"{key}_n_samples"][0])
    print(f"  ✓ Resumed from sample {start_idx - 1}")
    return start_idx, ok_counts, fail_counts


# ============================================================================
# Visualization
# ============================================================================

def visualize_composite_plot(
    prediction_avg: np.ndarray,
    target_avg: np.ndarray,
    year: int,
    output_path: str,
    model_type: str = "model",
    num_samples: int = 0,
    figsize: tuple = (28, 12),
    dpi: int = 200,
    vmax: float = 5.0,
    stat: str = "mean",
) -> None:
    """Plot the time composite plot of predictions vs. observations (mean: mm/h; sum: mm)."""
    units = stat_units(stat)
    title_kind = stat_title(stat)
    levels = suggest_plot_levels(vmax)
    # The cumulative field magnitude is large. Use a higher "no rain" threshold to avoid noise staining.
    tmps_value = 1.0 if stat == "sum" else 0.005

    colors_rgb = [
        [15 / 255, 31 / 255, 151 / 255],
        [2 / 255, 77 / 255, 178 / 255],
        [58 / 255, 108 / 255, 255 / 255],
        [5 / 255, 182 / 255, 5 / 255],
        [220 / 255, 205 / 255, 7 / 255],
        [255 / 255, 154 / 255, 0 / 255],
        [202 / 255, 49 / 255, 51 / 255],
        [255 / 255, 2 / 255, 255 / 255],
    ]
    cmap = colors.ListedColormap(colors_rgb)
    norm = colors.BoundaryNorm(levels, cmap.N)

    x_edges, y_edges = create_coordinate_grids(prediction_avg.shape)
    extent = (-10.0, 4.0, 49.6, 62.0)
    xlocs = np.arange(-10, 5, 2)
    ylocs = np.arange(50, 63, 2)

    fig = plt.figure(figsize=figsize, dpi=dpi)

    ax1 = plt.subplot(1, 2, 1, projection=ccrs.PlateCarree())
    ax1.add_feature(cfeature.COASTLINE, linewidth=1.2, color="black")
    ax1.add_feature(cfeature.BORDERS, linewidth=1.0, color="gray")
    ax1.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
    ax1.add_feature(cfeature.OCEAN, facecolor="lightblue", alpha=0.2)

    prediction_plot = np.clip(prediction_avg.copy(), 0, vmax)
    prediction_plot[prediction_plot <= tmps_value] = np.nan
    im1 = ax1.pcolormesh(
        x_edges, y_edges, prediction_plot,
        cmap=cmap, norm=norm, shading="auto", alpha=0.8,
        transform=ccrs.OSGB(),
    )
    ax1.set_extent(extent, crs=ccrs.PlateCarree())
    gl1 = ax1.gridlines(
        crs=ccrs.PlateCarree(), draw_labels=True,
        linewidth=0.8, alpha=0.6, color="darkgray", linestyle="-",
        xlocs=xlocs, ylocs=ylocs,
    )
    gl1.xlabel_style = {"size": 13, "color": "black", "weight": "bold"}
    gl1.ylabel_style = {"size": 13, "color": "black", "weight": "bold"}
    gl1.top_labels = False
    gl1.right_labels = False
    ax1.set_title(
        f"{model_type} Prediction - {year} {title_kind}\n"
        f"(Based on {num_samples} samples)",
        fontsize=18, fontweight="bold", pad=15,
    )

    ax2 = plt.subplot(1, 2, 2, projection=ccrs.PlateCarree())
    ax2.add_feature(cfeature.COASTLINE, linewidth=1.2, color="black")
    ax2.add_feature(cfeature.BORDERS, linewidth=1.0, color="gray")
    ax2.add_feature(cfeature.LAND, facecolor="lightgray", alpha=0.3)
    ax2.add_feature(cfeature.OCEAN, facecolor="lightblue", alpha=0.2)

    target_plot = np.clip(target_avg.copy(), 0, vmax)
    target_plot[target_plot <= tmps_value] = np.nan
    im2 = ax2.pcolormesh(
        x_edges, y_edges, target_plot,
        cmap=cmap, norm=norm, shading="auto", alpha=0.8,
        transform=ccrs.OSGB(),
    )
    ax2.set_extent(extent, crs=ccrs.PlateCarree())
    gl2 = ax2.gridlines(
        crs=ccrs.PlateCarree(), draw_labels=True,
        linewidth=0.8, alpha=0.6, color="darkgray", linestyle="-",
        xlocs=xlocs, ylocs=ylocs,
    )
    gl2.xlabel_style = {"size": 13, "color": "black", "weight": "bold"}
    gl2.ylabel_style = {"size": 13, "color": "black", "weight": "bold"}
    gl2.top_labels = False
    gl2.right_labels = False

    valid_mask = np.isfinite(prediction_avg) & np.isfinite(target_avg)
    if np.sum(valid_mask) > 0:
        pred_valid = prediction_avg[valid_mask]
        targ_valid = target_avg[valid_mask]
        diff = pred_valid - targ_valid
        bias = np.mean(diff)
        rmse = np.sqrt(np.mean(diff ** 2))
        if np.std(pred_valid) > 1e-6 and np.std(targ_valid) > 1e-6:
            corr = np.corrcoef(pred_valid, targ_valid)[0, 1]
        else:
            corr = np.nan
        fmt = ".1f" if stat == "sum" else ".4f"
        metrics_str = (
            f"RMSE: {rmse:{fmt}} {units} | Bias: {bias:{fmt}} {units} | "
            f"Spatial Corr: {corr:.4f}\n"
            f"Pred Mean: {np.mean(pred_valid):{fmt}} {units} | "
            f"Obs Mean: {np.mean(targ_valid):{fmt}} {units}"
        )
        ax2.set_title(
            f"Observation (NIMROD) - {year} {title_kind}\n{metrics_str}",
            fontsize=18, fontweight="bold", pad=15,
        )
    else:
        ax2.set_title(
            f"Observation (NIMROD) - {year} {title_kind}",
            fontsize=18, fontweight="bold", pad=15,
        )

    fig.subplots_adjust(right=0.90, wspace=0.15)
    cbar_ax = fig.add_axes([0.92, 0.25, 0.015, 0.5])
    has_overflow = np.any(prediction_avg > vmax) or np.any(target_avg > vmax)
    cbar = fig.colorbar(im1, cax=cbar_ax, extend="max" if has_overflow else "neither")
    cbar_label = (
        f"Accumulated Rainfall ({units})" if stat == "sum"
        else f"Rainfall Rate ({units})"
    )
    cbar.set_label(cbar_label, fontsize=16, fontweight="bold", labelpad=12)
    cbar.ax.tick_params(labelsize=14, length=6, width=2)
    cbar.set_ticks(levels)
    cbar.set_ticklabels(
        [f"{level:.2g}" if level < 1 else f"{level:.0f}" if level >= 10 else f"{level:.1f}"
         for level in levels]
    )

    plt.savefig(output_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  ✓ Plot saved: {output_path}")


# ============================================================================
# Main calculation process
# ============================================================================

def compute_composite(
    regression_checkpoint: str,
    diffusion_checkpoint: str,
    test_data_dir: str,
    ukv_data_dir: str,
    mask_file: str,
    output_dir: str,
    year: int = 2024,
    device: str = "cuda",
    max_samples: Optional[int] = None,
    resume: bool = False,
    save_npy: bool = True,
    vmax: float = 5.0,
    in_channels: int = 54,
    out_channels: int = 1,
    base_channels: int = 48,
    depth: int = 3,
    img_resolution=(1372, 1012),
    lr_resolution=(50, 57),
    hr_mean_conditioning: bool = True,
    P_mean: float = -1.2,
    P_std: float = 1.2,
    sigma_min: float = 0.002,
    num_steps: int = 32,
    inference_seed: int = 42,
    student_t_nu: Optional[float] = None,
    models: Optional[list] = None,
    stat: str = "mean",
    hours_per_sample: float = 1.0,
) -> Dict[str, np.ndarray]:
    if stat not in ("mean", "sum"):
        raise ValueError(f"Unknown stat={stat!r}; expected 'mean' or 'sum'")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    enabled_models = set(models) if models else set(MODEL_KEYS)
    for m in enabled_models:
        if m not in MODEL_KEYS:
            raise ValueError(f"Unknown model key: {m}. Valid: {MODEL_KEYS}")

    if student_t_nu is None:
        student_t_nu = peek_student_t_nu_from_checkpoint(diffusion_checkpoint)

    units = stat_units(stat)
    print("=" * 70)
    print("Composite Plot calculation (lightweight_corrdiff)")
    print("=" * 70)
    print(f"Regression checkpoint: {regression_checkpoint}")
    print(f"Diffusion checkpoint:  {diffusion_checkpoint}")
    print(f"Test data dir:         {test_data_dir}")
    print(f"UKV data dir:          {ukv_data_dir}")
    print(f"Mask file:             {mask_file}")
    print(f"Output dir:            {output_dir}")
    print(f"Year:                  {year}")
    print(f"Device:                {device}")
    print(f"Stat:                  {stat} ({units})")
    if stat == "sum":
        print(f"Hours per sample:      {hours_per_sample}")
    print(f"Diffusion: P_mean={P_mean}, P_std={P_std}, student_t_nu={student_t_nu}")
    print(f"Models:                {', '.join(sorted(enabled_models))}")
    print("=" * 70)

    evaluation_mask = load_evaluation_mask(mask_file)

    test_dir = Path(test_data_dir)
    test_files = sorted(test_dir.glob("qpe_test_part*.h5"))
    if not test_files:
        raise FileNotFoundError(f"test file not found:{test_data_dir}")

    file_indices = []
    total_samples = 0
    for f in test_files:
        with h5py.File(f, "r") as hf:
            n = hf["targets"].shape[0]
            file_indices.append((total_samples, total_samples + n, f))
            total_samples += n
    if max_samples:
        total_samples = min(total_samples, max_samples)
    print(f"\nTotal number of samples:{total_samples}")

    accumulators = {k: init_spatial_accumulator() for k in MODEL_KEYS}
    ok_counts = {k: 0 for k in MODEL_KEYS}
    fail_counts = {"ukv_t0": 0, "ukv_t6": 0}

    resume_ckpt = output_dir / f"composite_resume_{year}.npz"
    start_idx = 0
    if resume and resume_ckpt.exists():
        print(f"\nResume from breakpoint:{resume_ckpt}")
        start_idx, ok_counts, fail_counts = load_resume_checkpoint(resume_ckpt, accumulators)

    model_args = argparse.Namespace(
        in_channels=in_channels,
        out_channels=out_channels,
        base_channels=base_channels,
        depth=depth,
        img_resolution=img_resolution,
        lr_resolution=lr_resolution,
        hr_mean_conditioning=hr_mean_conditioning,
        regression_checkpoint=regression_checkpoint,
    )

    unetpp_model = None
    diffusion_model = None
    if "unetpp" in enabled_models:
        print("\nLoad UNet++ model...")
        unetpp_model = load_unetpp_model(regression_checkpoint, device, model_args)
    if "diffusion_nu5" in enabled_models:
        print("\nLoad Diffusion (t-EDM ν=5) model...")
        diffusion_model = load_diffusion_model(diffusion_checkpoint, device, model_args)

    ukv_cache = {}
    ukv_dir = Path(ukv_data_dir)
    PRINT_N = 5

    print(f"\nStart processing (before{PRINT_N}Sample print diagnostic)...")
    pbar = tqdm(total=total_samples, initial=start_idx, desc="Composite", unit="sample")

    for file_start, file_end, file_path in file_indices:
        if file_start >= total_samples:
            break
        actual_end = min(file_end, total_samples)

        with h5py.File(file_path, "r") as f:
            if "timestamps" not in f:
                pbar.update(actual_end - file_start)
                continue

            for local_idx in range(actual_end - file_start):
                idx = file_start + local_idx
                if idx < start_idx:
                    continue
                verbose = idx < PRINT_N

                try:
                    nimrod_norm = np.array(f["targets"][local_idx])
                    inputs_norm = np.array(f["inputs"][local_idx])
                    ts_bytes = f["timestamps"][local_idx]
                    timestamp_str = (
                        ts_bytes.decode("utf-8") if isinstance(ts_bytes, bytes) else str(ts_bytes)
                    )
                except Exception as e:
                    if verbose:
                        print(f"\n[Sample{idx}] Read failed:{e}")
                    pbar.update(1)
                    continue

                if verbose:
                    print(f"\n[Sample{idx}] timestamp={timestamp_str}")

                try:
                    # --- NIMROD ---
                    # Always accumulate NIMROD as a comparison target (minimal overhead),
                    # Generate prediction vs. observation plots even if only a single model is requested
                    nimrod_mmh = denormalize_nimrod(nimrod_norm)
                    sample_mask = np.isfinite(nimrod_mmh) & evaluation_mask
                    min_h = sample_mask.shape[0]
                    min_w = sample_mask.shape[1]

                    accumulate_spatial(
                        accumulators["nimrod"],
                        nimrod_mmh[:min_h, :min_w],
                        sample_mask[:min_h, :min_w],
                    )
                    ok_counts["nimrod"] += 1

                    img_lr = None
                    if "unetpp" in enabled_models or "diffusion_nu5" in enabled_models:
                        img_lr = torch.from_numpy(inputs_norm).float().unsqueeze(0).to(device)

                    # --- UNet++ ---
                    if "unetpp" in enabled_models:
                        with torch.inference_mode():
                            out_unetpp = unetpp_model(img_lr, mode="regression")
                            if isinstance(out_unetpp, (tuple, list)):
                                out_unetpp = out_unetpp[0]
                        pred_unetpp = denormalize_nimrod(extract_hw(out_unetpp))
                        mh = min(pred_unetpp.shape[0], min_h)
                        mw = min(pred_unetpp.shape[1], min_w)
                        accumulate_spatial(
                            accumulators["unetpp"],
                            pred_unetpp[:mh, :mw],
                            sample_mask[:mh, :mw],
                        )
                        ok_counts["unetpp"] += 1
                        del out_unetpp, pred_unetpp

                    # --- Diffusion nu5 ---
                    if "diffusion_nu5" in enabled_models:
                        with torch.inference_mode():
                            out_diff = predict_diffusion_single_sigma(
                                diffusion_model,
                                img_lr,
                                device,
                                sigma_val=None,
                                P_mean=P_mean,
                                P_std=P_std,
                                seed=inference_seed + idx,
                                num_steps=num_steps,
                                student_t_nu=student_t_nu,
                            )
                        pred_diff = denormalize_nimrod(extract_hw(out_diff))
                        mh = min(pred_diff.shape[0], min_h)
                        mw = min(pred_diff.shape[1], min_w)
                        accumulate_spatial(
                            accumulators["diffusion_nu5"],
                            pred_diff[:mh, :mw],
                            sample_mask[:mh, :mw],
                        )
                        ok_counts["diffusion_nu5"] += 1
                        del out_diff, pred_diff

                    if img_lr is not None:
                        del img_lr

                    # --- UKV T+0 / T+6 ---
                    if "ukv_t0" in enabled_models or "ukv_t6" in enabled_models:
                        try:
                            ym, d, h = parse_timestamp(timestamp_str)
                        except ValueError:
                            fail_counts["ukv_t0"] += int("ukv_t0" in enabled_models)
                            fail_counts["ukv_t6"] += int("ukv_t6" in enabled_models)
                        else:
                            for tplus, key in [("Tplus00", "ukv_t0"), ("Tplus06", "ukv_t6")]:
                                if key not in enabled_models:
                                    continue
                                try:
                                    nc = find_ukv_file(ukv_dir, tplus, ym, d, h)
                                    ukv = load_ukv_mmh(nc, ukv_cache)
                                    mh = min(ukv.shape[0], min_h)
                                    mw = min(ukv.shape[1], min_w)
                                    accumulate_spatial(
                                        accumulators[key],
                                        ukv[:mh, :mw],
                                        sample_mask[:mh, :mw],
                                    )
                                    ok_counts[key] += 1
                                except FileNotFoundError:
                                    fail_counts[key] += 1

                    del nimrod_mmh, nimrod_norm, inputs_norm, sample_mask

                except Exception as e:
                    if verbose:
                        print(f"\n[Sample{idx}] Processing failed:{e}")
                        traceback.print_exc()
                    pbar.update(1)
                    gc.collect()
                    continue

                if (idx + 1) % CHECKPOINT_INTERVAL == 0:
                    save_resume_checkpoint(
                        resume_ckpt, idx, accumulators, ok_counts, fail_counts
                    )

                pbar.update(1)
                if idx % 50 == 0:
                    gc.collect()
                    if device == "cuda":
                        torch.cuda.empty_cache()

    pbar.close()

    # Calculate final field (average mm/h or cumulative mm)
    results = {}
    target_field = None
    fmt = ".1f" if stat == "sum" else ".4f"
    for key in MODEL_KEYS:
        field, n = finalize_spatial_field(
            accumulators[key], stat=stat, hours_per_sample=hours_per_sample
        )
        results[key] = field
        if key == "nimrod":
            target_field = field
        if field is not None:
            print(
                f"\n{MODEL_TITLES[key]}: n={n}, "
                f"domain_mean={np.nanmean(field):{fmt}} {units}, ok={ok_counts[key]}"
            )

    # File name: Add the _sum suffix to the cumulative results to avoid overwriting the existing average results.
    name_suffix = "_sum" if stat == "sum" else ""

    if target_field is None:
        print("\n⚠ NIMROD accumulation is empty and comparison chart cannot be generated.")
    else:
        # Save npy + plot (NIMROD is always the target)
        for key in sorted(enabled_models):
            if key == "nimrod":
                continue
            pred_field = results.get(key)
            if pred_field is None:
                continue

            model_title = MODEL_TITLES[key]
            stem = f"composite_{key}_{year}{name_suffix}"

            if save_npy:
                npy_path = output_dir / f"{stem}.npz"
                np.savez(
                    npy_path,
                    prediction_avg=pred_field.astype(np.float32),
                    target_avg=target_field.astype(np.float32),
                    year=year,
                    num_samples=ok_counts[key],
                    model_type=model_title,
                    stat=stat,
                    units=units,
                    hours_per_sample=np.float32(hours_per_sample),
                )
                print(f"  ✓ Data saved: {npy_path}")

            png_path = output_dir / f"{stem}.png"
            visualize_composite_plot(
                pred_field,
                target_field,
                year,
                str(png_path),
                model_type=model_title,
                num_samples=ok_counts[key],
                vmax=vmax,
                stat=stat,
            )

        if save_npy:
            npy_path = output_dir / f"composite_nimrod_{year}{name_suffix}.npz"
            np.savez(
                npy_path,
                target_avg=target_field.astype(np.float32),
                year=year,
                num_samples=ok_counts["nimrod"],
                model_type="NIMROD",
                stat=stat,
                units=units,
                hours_per_sample=np.float32(hours_per_sample),
            )
            print(f"  ✓ NIMROD data saved: {npy_path}")

    if resume_ckpt.exists() and ok_counts["nimrod"] >= total_samples - fail_counts["ukv_t0"] - fail_counts["ukv_t6"]:
        resume_ckpt.unlink()
        print(f"\nTemporary breakpoint file deleted:{resume_ckpt}")

    print("\n" + "=" * 70)
    print("Composite calculation completed")
    print("=" * 70)
    print(f"Output directory:{output_dir}")
    return results


def main():
    parser = argparse.ArgumentParser(description="lightweight_corrdiff Composite Plot calculation")
    parser.add_argument(
        "--regression_checkpoint",
        type=str,
        default=DEFAULT_REGRESSION_CHECKPOINT,
    )
    parser.add_argument(
        "--diffusion_checkpoint",
        type=str,
        default=DEFAULT_DIFFUSION_CHECKPOINT,
    )
    parser.add_argument("--test_data_dir", type=str, default=DEFAULT_TEST_DATA_DIR)
    parser.add_argument("--ukv_data_dir", type=str, default=DEFAULT_UKV_DATA_DIR)
    parser.add_argument("--mask_file", type=str, default=DEFAULT_MASK_FILE)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(SCRIPT_DIR / "results"),
    )
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save_npy", action="store_true", default=True)
    parser.add_argument("--no_save_npy", action="store_false", dest="save_npy")
    parser.add_argument(
        "--vmax",
        type=float,
        default=None,
        help="Upper limit of color scale; mean defaults to 5.0 mm/h, sum defaults to 1500 mm",
    )
    parser.add_argument(
        "--stat",
        type=str,
        choices=["mean", "sum"],
        default="mean",
        help="mean = time average precipitation rate (mm/h); sum = time accumulated precipitation (mm)",
    )
    parser.add_argument(
        "--hours_per_sample",
        type=float,
        default=1.0,
        help="Number of hours represented by each sample (only used with --stat sum mm/h → mm)",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_KEYS,
        default=None,
        help="Specify the models to calculate (default all)",
    )
    parser.add_argument("--P_mean", type=float, default=-1.2)
    parser.add_argument("--P_std", type=float, default=1.2)
    parser.add_argument("--sigma_min", type=float, default=0.002)
    parser.add_argument("--num_steps", type=int, default=32)
    parser.add_argument("--inference_seed", type=int, default=42)
    parser.add_argument(
        "--student_t_nu",
        type=float,
        default=None,
        help="t-EDM degrees of freedom; default is read from diffusion checkpoint",
    )
    parser.add_argument("--in_channels", type=int, default=54)
    parser.add_argument("--out_channels", type=int, default=1)
    parser.add_argument("--base_channels", type=int, default=48)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--img_resolution", type=int, nargs=2, default=[1372, 1012])
    parser.add_argument("--lr_resolution", type=int, nargs=2, default=[50, 57])
    parser.add_argument("--hr_mean_conditioning", action="store_true", default=True)

    args = parser.parse_args()
    args.img_resolution = tuple(args.img_resolution)
    args.lr_resolution = tuple(args.lr_resolution)

    if args.device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA is not available, use CPU instead")
        args.device = "cpu"

    if args.vmax is None:
        args.vmax = 1500.0 if args.stat == "sum" else 5.0

    compute_composite(
        regression_checkpoint=args.regression_checkpoint,
        diffusion_checkpoint=args.diffusion_checkpoint,
        test_data_dir=args.test_data_dir,
        ukv_data_dir=args.ukv_data_dir,
        mask_file=args.mask_file,
        output_dir=args.output_dir,
        year=args.year,
        device=args.device,
        max_samples=args.max_samples,
        resume=args.resume,
        save_npy=args.save_npy,
        vmax=args.vmax,
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        base_channels=args.base_channels,
        depth=args.depth,
        img_resolution=args.img_resolution,
        lr_resolution=args.lr_resolution,
        hr_mean_conditioning=args.hr_mean_conditioning,
        P_mean=args.P_mean,
        P_std=args.P_std,
        sigma_min=args.sigma_min,
        num_steps=args.num_steps,
        inference_seed=args.inference_seed,
        student_t_nu=args.student_t_nu,
        models=args.models,
        stat=args.stat,
        hours_per_sample=args.hours_per_sample,
    )


if __name__ == "__main__":
    main()
