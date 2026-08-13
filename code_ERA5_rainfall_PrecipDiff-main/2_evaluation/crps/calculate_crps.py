"""Calculate the Neighborhood CRPS (Neighborhood CRPS) of the Diffusion model on the test set

Before calculating CRPS, first use sliding window mean (box filtering) for each ensemble member and radar ground truth field respectively.
Do neighborhood averaging, consistent with the 25 px and 201 px scales used by FSS.
A window size of 1 degrades to the original per-pixel ensemble CRPS.

CRPS formula (ensemble estimate, applied to the field after averaging in the neighborhood):
  CRPS(y) = (1/M) * sum_i |x_i - y| - 1/(2*M^2) * sum_i sum_j |x_i - x_j|
  Among them, x_i is the set member after neighborhood average, y is the radar true value after neighborhood average, and M is the number of members.

Output:
  crps_results/crps_per_sample_w{W}.npy — shape (N,) Average CRPS per sample domain
  crps_results/crps_spatial_mean_w{W}.npy — shape (H, W) pixel-by-pixel time average CRPS map"""

import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, "calculate-FSS"))
sys.path.insert(1, BASE_DIR)

import gc
import argparse
from pathlib import Path
# Ensure 1_model and shared evaluation helpers are importable
_ROOT = Path(__file__).resolve().parents[2]
_EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "1_model"))
sys.path.insert(0, str(_EVAL / "common"))
sys.path.insert(0, str(_EVAL / "fss"))
sys.path.insert(0, str(_EVAL / "sal"))
sys.path.insert(0, str(_EVAL / "crps"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from collections import defaultdict

import numpy as np
import torch
from scipy.ndimage import uniform_filter
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CorrDiffDataset
from calculate_fss import load_diffusion_model
from lightweight_corrdiff import edm_sampler


def load_missing_mask(mask_path):
    """Load nimrod missing mask (called only once). Return numpy bool (H, W)."""
    mask_np = np.load(mask_path).astype(bool)
    print(f"Missing mask loaded: shape={mask_np.shape}, missing ratio={mask_np.mean():.2%}")
    return mask_np


def neighbourhood_mean_masked_2d(field, valid_mask_f, window_size):
    """Mask-aware box sliding window mean (2D): average only in valid pixels."""
    if window_size == 1:
        return field
    num = uniform_filter(field * valid_mask_f, size=window_size, mode='constant', cval=0.0)
    den = uniform_filter(valid_mask_f,         size=window_size, mode='constant', cval=0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = np.where(den > 0, num / den, 0.0)
    return out


def neighbourhood_mean_masked_3d(stack, valid_mask_f, window_size):
    """Mask-aware box sliding window mean (3D, last two dimensions only): (M, H, W) done in one go.

    The denominator is only counted once (members share the same valid_mask), and the numerator is size=(1, w, w)."""
    if window_size == 1:
        return stack
    den_2d = uniform_filter(valid_mask_f, size=window_size, mode='constant', cval=0.0)
    masked = stack * valid_mask_f[None, :, :]
    num_3d = uniform_filter(masked, size=(1, window_size, window_size), mode='constant', cval=0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = np.where(den_2d[None, :, :] > 0, num_3d / den_2d[None, :, :], 0.0)
    return out


def generate_ensemble_members(model, img_lr, device, ensemble_size, num_steps,
                              sigma_min, sigma_max, base_seed):
    """Generate M independent set members for a batch (B=1).

    regression_step and _build_condition are called only once (all members share the same condition).
    Each member uses a different random seed.

    Returns:
        members: list of Tensor, each shape (1, 1, H, W)"""
    y_mean = model.regression_step(img_lr)
    cond = model._build_condition(img_lr, y_mean)

    B = img_lr.shape[0]
    h_hr, w_hr = model.img_resolution
    out_ch = model.regression_net.out_channels
    shape = (B, out_ch, h_hr, w_hr)

    members = []
    for i in range(ensemble_size):
        seed_i = (base_seed + i) if base_seed is not None else None
        residual = edm_sampler(
            diffusion_net=model.diffusion_net,
            condition=cond,
            shape=shape,
            num_steps=num_steps,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            device=device,
            seed=seed_i,
        )
        members.append((y_mean + residual).cpu())
        del residual

    del y_mean, cond
    return members


def compute_crps_ensemble(members_np, truth_np):
    """Compute ensemble CRPS (field averaged over the neighborhood) pixel by pixel.

    Args:
        members_np: (M, H, W) float64 — M (neighborhood averaged) set members
        truth_np: (H, W) float64 — truth value (neighborhood average)
    Returns:
        crps_map: (H, W) float64 — Pixel-by-pixel CRPS"""
    M = members_np.shape[0]

    abs_diff_obs = np.abs(members_np - truth_np[None, :, :]).mean(axis=0)

    spread_sum = np.zeros_like(truth_np)
    for i in range(M):
        for j in range(i + 1, M):
            spread_sum += np.abs(members_np[i] - members_np[j])
    spread_term = spread_sum / (M * M)

    crps_map = abs_diff_obs - spread_term
    return crps_map


class _Args:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def main():
    parser = argparse.ArgumentParser(description="Compute Neighborhood CRPS for Diffusion Model")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--regression_checkpoint", type=str, required=True)
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Recommended =1 since each sample requires multiple samplings")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda")

    parser.add_argument("--in_channels", type=int, default=54)
    parser.add_argument("--out_channels", type=int, default=1)
    parser.add_argument("--base_channels", type=int, default=48)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--img_resolution", type=int, nargs=2, default=[1372, 1012])
    parser.add_argument("--lr_resolution", type=int, nargs=2, default=[50, 57])
    parser.add_argument("--hr_mean_conditioning", action="store_true")
    parser.add_argument("--sigma_data", type=float, default=0.5)

    parser.add_argument("--num_steps", type=int, default=32)
    parser.add_argument("--sigma_min", type=float, default=0.002)
    parser.add_argument("--sigma_max", type=float, default=80.0)
    parser.add_argument("--base_seed", type=int, default=42)
    parser.add_argument("--ensemble_size", type=int, default=4,
                        help="Number of collection members (default 4)")

    parser.add_argument("--mask_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument(
        "--window_sizes", type=int, nargs="+", default=[25, 201],
        help="List of neighborhood window sizes (default 25/201 aligned with FSS; add an additional 1 if per-pixel ensemble CRPS is required)",
    )

    args = parser.parse_args()
    args.img_resolution = tuple(args.img_resolution)
    args.lr_resolution = tuple(args.lr_resolution)
    window_sizes = sorted(set(args.window_sizes))

    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = "cpu"
    device = torch.device(args.device)

    output_dir = Path(args.output_dir) if args.output_dir else Path(SCRIPT_DIR) / "crps_results"
    output_dir.mkdir(parents=True, exist_ok=True)

    mask_path = args.mask_path or os.path.join(BASE_DIR, "evaluation_mask", "nimrod_missing_mask.npy")

    print("=" * 70)
    print("Diffusion model neighborhood CRPS calculation")
    print(f"Window size:{window_sizes}")
    print("=" * 70)
    print(f"Diffusion ckpt  : {args.checkpoint}")
    print(f"Regression ckpt : {args.regression_checkpoint}")
    print(f"Data dir        : {args.data_dir}")
    print(f"Split           : {args.split}")
    print(f"Device          : {device}")
    print(f"Ensemble size   : {args.ensemble_size}")
    print(f"Mask path       : {mask_path}")
    print(f"Output dir      : {output_dir}")
    print(f"Sampling        : num_steps={args.num_steps}, sigma_max={args.sigma_max}")
    print("=" * 70)

    missing_mask = load_missing_mask(mask_path)
    valid_mask = ~missing_mask
    valid_mask_f = valid_mask.astype(np.float64)
    valid_count = int(valid_mask.sum())
    if valid_count == 0:
        raise ValueError("valid_mask is all False, there are no valid pixels to evaluate")

    dataset = CorrDiffDataset(args.data_dir, split=args.split)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    print(f"Dataset size:{len(dataset)}samples\n")

    model_args = _Args(
        regression_checkpoint=args.regression_checkpoint,
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        base_channels=args.base_channels,
        depth=args.depth,
        img_resolution=args.img_resolution,
        lr_resolution=args.lr_resolution,
        hr_mean_conditioning=args.hr_mean_conditioning,
        sigma_data=args.sigma_data,
    )
    model = load_diffusion_model(args.checkpoint, device, model_args)
    model.eval()

    H, W = args.img_resolution
    crps_scores = defaultdict(list)
    crps_spatial_sum = {ws: np.zeros((H, W), dtype=np.float64) for ws in window_sizes}
    sample_count = 0

    with torch.no_grad():
        for img_clean, img_lr in tqdm(loader, desc="Compute Neighborhood CRPS"):
            img_clean = img_clean.to(device)
            img_lr = img_lr.to(device)

            members = generate_ensemble_members(
                model, img_lr, device,
                ensemble_size=args.ensemble_size,
                num_steps=args.num_steps,
                sigma_min=args.sigma_min,
                sigma_max=args.sigma_max,
                base_seed=args.base_seed,
            )

            truth_cpu = img_clean.cpu()

            del img_clean, img_lr
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            B = truth_cpu.shape[0]
            for b in range(B):
                members_np = np.stack(
                    [m[b, 0].numpy().astype(np.float64) for m in members], axis=0
                )  # (M, H, W)
                truth_np = truth_cpu[b, 0].numpy().astype(np.float64)

                for ws in window_sizes:
                    smooth_members = neighbourhood_mean_masked_3d(members_np, valid_mask_f, ws)
                    smooth_truth = neighbourhood_mean_masked_2d(truth_np, valid_mask_f, ws)

                    crps_map = compute_crps_ensemble(smooth_members, smooth_truth)
                    crps_valid = float(crps_map[valid_mask].sum() / valid_count)
                    crps_scores[ws].append(crps_valid)
                    crps_spatial_sum[ws] += crps_map

                sample_count += 1

            del members, truth_cpu

            if sample_count % 100 == 0:
                gc.collect()

    print("\n" + "=" * 70)
    print("Neighborhood CRPS result statistics")
    print("=" * 70)
    print(f"Number of samples:{sample_count}")
    print(f"Ensemble size : {args.ensemble_size}")

    for ws in window_sizes:
        arr = np.array(crps_scores[ws], dtype=np.float64)
        spatial = crps_spatial_sum[ws] / max(sample_count, 1)
        spatial = np.where(valid_mask, spatial, np.nan)

        tag = f"w{ws}"
        np.save(output_dir / f"crps_per_sample_{tag}.npy", arr)
        np.save(output_dir / f"crps_spatial_mean_{tag}.npy", spatial)

        print(f"\n window{ws:>4d} px :")
        print(f"    Mean CRPS : {arr.mean():.6f}")
        print(f"    Std  CRPS : {arr.std():.6f}")
        print(f"    Min  CRPS : {arr.min():.6f}")
        print(f"    Max  CRPS : {arr.max():.6f}")
        print(f"    Median    : {np.median(arr):.6f}")
        print(f"Saved: crps_per_sample_{tag}.npy / crps_spatial_mean_{tag}.npy")

    print("=" * 70)


if __name__ == "__main__":
    main()
