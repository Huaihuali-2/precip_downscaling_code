"""Calculate WD / LPIPS / LSD indicators of the Diffusion model (EDM v2 + EMA) on the test set

Key settings:
  - Predicted value = mean of N=4 ensemble members (mean in mm/h space to avoid Jensen's inequality bias)
  - Filter drought frames: skip when the observed mean of valid pixels is < 0.1 mm/h
  - Apply nimrod_missing_mask to filter out invalid areas (mask is only loaded once)
  - per-sample calculates the indicator and takes the average on the entire test set
  - Supports resume running from breakpoints: regularly save progress to .npz and automatically resume after restart"""

import sys
import gc
import time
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

import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# ── Path setup ────────────────────────────────────────────────────────────────
_script_dir = Path(__file__).parent.resolve()
_base_dir   = _script_dir.parent
_rmse_dir   = _base_dir / "calculate_RMSE_MAE_CC"
_fss_dir    = _base_dir / "calculate-FSS"

sys.path.insert(0, str(_base_dir))
sys.path.insert(0, str(_rmse_dir))
sys.path.insert(0, str(_fss_dir))
sys.path.insert(0, str(_script_dir))

# ── Reuse existing modules ──────────────────────────────────────────────────────────
from calculate_fss import load_diffusion_model
from dataset import CorrDiffDataset
from lightweight_corrdiff import edm_sampler

# ──Indicator tools in this package──────────────────────────────────────────────────────────
from metrics_utils import (
    PerceptualLoss,
    compute_wd,
    compute_lpips,
    compute_lsd,
    empty_metric_stats,
    accumulate_metrics,
    compute_final_metrics,
    print_metrics,
)

# ──Constant ────────────────────────────────────────────────────────────────
SQRT_MIN            = 0.0
SQRT_MAX            = 181.01657104492188
DRY_FRAME_THRESHOLD = 0.1   # mm/h
SAVE_INTERVAL       = 50    # Save breakpoints every N frames
CHECKPOINT_FILENAME = "diffusion_wld_progress.npz"


# ──Denormalization ───────────────────────────────────────────────────────────

def denormalize_np(x: np.ndarray) -> np.ndarray:
    """normalization [-1,1] → mm/h (numpy)"""
    sqrt_data = (x + 1.0) / 2.0 * (SQRT_MAX - SQRT_MIN) + SQRT_MIN
    return np.maximum(sqrt_data ** 2 / 32.0, 0.0)


def denormalize_torch(x: torch.Tensor) -> torch.Tensor:
    """Normalization [-1,1] → mm/h (tensor)"""
    sqrt_data = (x + 1.0) / 2.0 * (SQRT_MAX - SQRT_MIN) + SQRT_MIN
    return torch.clamp(sqrt_data ** 2 / 32.0, min=0.0)


# =============================================================================
# Resume running from breakpoint: save/load progress
# =============================================================================

def save_progress(path: Path, stats: dict, n_total: int,
                  n_dry: int, n_used: int, next_idx: int) -> None:
    tmp_stem = path.with_suffix('.tmp')
    np.savez(
        str(tmp_stem),
        wd_sum       = stats['wd_sum'],
        wd_count     = stats['wd_count'],
        lpips_sum    = stats['lpips_sum'],
        lpips_count  = stats['lpips_count'],
        lsd_sum      = stats['lsd_sum'],
        lsd_count    = stats['lsd_count'],
        count        = stats['count'],
        n_total      = n_total,
        n_dry        = n_dry,
        n_used       = n_used,
        next_idx     = next_idx,
    )
    actual_tmp = tmp_stem.with_suffix('.tmp.npz')
    actual_tmp.rename(path)


def load_progress(path: Path):
    d = np.load(path)
    stats = {
        'wd_sum':       float(d['wd_sum']),
        'wd_count':     int(d['wd_count']),
        'lpips_sum':    float(d['lpips_sum']),
        'lpips_count':  int(d['lpips_count']),
        'lsd_sum':      float(d['lsd_sum']),
        'lsd_count':    int(d['lsd_count']),
        'count':        int(d['count']),
    }
    return stats, int(d['n_total']), int(d['n_dry']), int(d['n_used']), int(d['next_idx'])


# =============================================================================
# Ensemble sampling (average in mm/h space)
# =============================================================================

def generate_ensemble_mean_mmh(model, img_lr: torch.Tensor,
                                device: torch.device,
                                ensemble_size: int,
                                num_steps: int,
                                sigma_min: float,
                                sigma_max: float,
                                base_seed: int) -> np.ndarray:
    """Generate ensemble_size members, averaging in mm/h space.

    Denormalization is a nonlinear transformation (square), which must be denormalized first and then averaged.
    Otherwise Jensen's inequality leads to systematic underestimation of precipitation.

    Return
    ----
    (H, W) float64，mm/h"""
    y_mean = model.regression_step(img_lr)           # (1,1,H,W)
    cond   = model._build_condition(img_lr, y_mean)  # (1,C,H,W)

    h, w  = model.img_resolution
    shape = (1, model.regression_net.out_channels, h, w)

    mmh_sum = np.zeros((h, w), dtype=np.float64)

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
        member_norm = (y_mean + residual).cpu()
        member_mmh  = denormalize_np(member_norm[0, 0].numpy().astype(np.float64))
        mmh_sum    += member_mmh
        del residual, member_norm, member_mmh

    del y_mean, cond
    return mmh_sum / ensemble_size   # (H, W)


# =============================================================================
# Main calculation logic
# =============================================================================

def compute_diffusion_metrics(args, device: torch.device):
    print("\n" + "=" * 80)
    print("Diffusion Model WD / LPIPS / LSD Indicators")
    print("=" * 80)
    print(f"  Diffusion ckpt  : {args.checkpoint}")
    print(f"  Regression ckpt : {args.regression_checkpoint}")
    print(f"Data directory:{args.data_dir}")
    print(f"  Mask            : {args.mask_path}")
    print(f"  Ensemble size   : {args.ensemble_size}")
    print(f"  Num steps       : {args.num_steps}")
    print(f"Drought frame threshold:{DRY_FRAME_THRESHOLD} mm/h")
    print("=" * 80)

    # ──Load Mask (only once)──────────────────────────────────────────────
    expected_shape = tuple(args.img_resolution)
    missing_mask = np.load(args.mask_path).astype(bool)
    if missing_mask.shape != expected_shape:
        if missing_mask.shape == (expected_shape[1], expected_shape[0]):
            missing_mask = missing_mask.T
            print(f"Note: Mask has been transposed to{missing_mask.shape}")
        else:
            raise ValueError(f"Mask shape{missing_mask.shape}with expectations{expected_shape}no match")
    valid_mask = ~missing_mask
    print(f"✓ Mask loading:{missing_mask.shape}, Missing ratio:{missing_mask.mean():.2%}")
    del missing_mask

    # ──Initialize LPIPS model (load only once)───────────────────────────────────────
    lpips_model = PerceptualLoss(device=device)
    lpips_model.eval()
    print(f"✓ LPIPS (AlexNet) model loading completed (device={device})")

    # ── Dataset ───────────────────────────────────────────────────────────
    dataset = CorrDiffDataset(args.data_dir, split='test')
    loader  = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == 'cuda'),
    )
    total_dataset = len(dataset)
    print(f"Test set size:{total_dataset}samples")

    # ── Load the Diffusion model ───────────────────────────────────────────────
    class _Args:
        pass
    model_args = _Args()
    model_args.regression_checkpoint = args.regression_checkpoint
    model_args.in_channels            = args.in_channels
    model_args.out_channels           = args.out_channels
    model_args.base_channels          = args.base_channels
    model_args.depth                  = args.depth
    model_args.img_resolution         = args.img_resolution
    model_args.lr_resolution          = args.lr_resolution
    model_args.hr_mean_conditioning   = args.hr_mean_conditioning
    model_args.sigma_data             = args.sigma_data

    model = load_diffusion_model(args.checkpoint, device, model_args)
    model.eval()
    print("✓ Diffusion model loading completed\n")

    # ──Resume running from break point─────────────────────────────────────────────────────────
    resume_dir = Path(args.resume_dir) if args.resume_dir else _script_dir
    resume_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = resume_dir / CHECKPOINT_FILENAME

    start_idx = 0
    stats   = empty_metric_stats()
    n_total = n_dry = n_used = 0

    if ckpt_path.exists():
        try:
            stats, n_total, n_dry, n_used, start_idx = load_progress(ckpt_path)
            print(f"✓ Found breakpoint file:{ckpt_path}")
            print(f"Completed{start_idx}/{total_dataset}frame"
                  f"(Frames used{n_used}, drought frame{n_dry}, statistical frame{stats['count']:,})")
            if start_idx >= total_dataset:
                print("All frames have been processed and the final indicators are calculated directly")
                del lpips_model, model
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                return compute_final_metrics(stats)
            print(f"From the first{start_idx}Frame continues\n")
        except Exception as e:
            print(f"⚠ Breakpoint file loading failed ({e}), start from scratch")
            start_idx = 0
            stats   = empty_metric_stats()
            n_total = n_dry = n_used = 0
    else:
        print(f"No breakpoint file, starting from scratch (progress will be saved to{ckpt_path}）\n")

    # ──Main loop──────────────────────────────────────────────────────────
    t_start = time.time()
    frames_since_save = 0

    with torch.no_grad():
        for batch_idx, (img_clean, img_lr) in enumerate(tqdm(
            loader, desc="Diffusion reasoning", initial=start_idx, total=total_dataset,
        )):
            if batch_idx < start_idx:
                continue

            n_total += 1
            img_clean = img_clean.to(device)
            img_lr    = img_lr.to(device)

            # denormalized observations
            obs_mmh = denormalize_torch(img_clean)
            obs_np  = obs_mmh[0, 0].cpu().numpy()   # (H, W)

            if not np.isfinite(obs_np).all():
                del img_clean, img_lr, obs_mmh, obs_np
                frames_since_save += 1
                continue

            # Drought frame filtering
            obs_valid_mean = float(obs_np[valid_mask].mean())
            if obs_valid_mean < DRY_FRAME_THRESHOLD:
                n_dry += 1
                del img_clean, img_lr, obs_mmh, obs_np
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                frames_since_save += 1
                continue

            # Ensemble mean (mm/h)
            pred_np = generate_ensemble_mean_mmh(
                model, img_lr, device,
                ensemble_size=args.ensemble_size,
                num_steps=args.num_steps,
                sigma_min=args.sigma_min,
                sigma_max=args.sigma_max,
                base_seed=args.base_seed,
            )  # (H, W)

            if not np.isfinite(pred_np).all():
                del img_clean, img_lr, obs_mmh, obs_np, pred_np
                frames_since_save += 1
                continue

            pred_np = np.maximum(pred_np, 0.0)

            # Three indicators (per-sample)
            wd_val    = compute_wd(pred_np, obs_np, valid_mask)
            lpips_val = compute_lpips(pred_np, obs_np, valid_mask, lpips_model, device)
            lsd_val   = compute_lsd(pred_np, obs_np, valid_mask)

            accumulate_metrics(stats, wd_val, lpips_val, lsd_val)
            n_used += 1

            del img_clean, img_lr, obs_mmh, obs_np, pred_np

            frames_since_save += 1

            if device.type == 'cuda' and (batch_idx + 1) % 10 == 0:
                torch.cuda.empty_cache()

            # Save progress periodically
            if frames_since_save >= SAVE_INTERVAL:
                save_progress(ckpt_path, stats, n_total, n_dry, n_used,
                              next_idx=batch_idx + 1)
                elapsed = time.time() - t_start
                speed   = n_total / max(elapsed, 1)
                remain  = total_dataset - (batch_idx + 1)
                eta_h   = remain / speed / 3600
                print(f"\n [Save Progress] Frames{batch_idx+1}/{total_dataset}"
                      f"Used frames ={n_used}drought ={n_dry}"
                      f"speed ={speed:.1f}Frame/s ETA={eta_h:.1f}h")
                frames_since_save = 0

            if (batch_idx + 1) % 200 == 0:
                gc.collect()

    # ── Final save & cleanup ──────────────────────────────────────────────────
    save_progress(ckpt_path, stats, n_total, n_dry, n_used,
                  next_idx=total_dataset)

    del lpips_model, model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    gc.collect()

    elapsed_total = time.time() - t_start
    print(f"\nProcessing completed (time consuming{elapsed_total/3600:.1f}Hour):")
    print(f"Total frames:{n_total}")
    print(f"Skip Drought Frames:{n_dry}  ({n_dry/max(n_total,1):.1%})")
    print(f"Frames participating in statistics:{n_used}  ({n_used/max(n_total,1):.1%})")
    print(f"Progress file:{ckpt_path}")

    return compute_final_metrics(stats)


# =============================================================================
# main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Calculate WD / LPIPS / LSD indicators for Diffusion model'
    )
    # path
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Diffusion checkpoint (.pth)')
    parser.add_argument('--regression_checkpoint', type=str, required=True,
                        help='Regression（UNet++）checkpoint (.pth)')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Test data directory (contains qpe_test_part*.h5)')
    parser.add_argument('--mask_path', type=str,
                        default=str(_base_dir / 'evaluation_mask' / 'nimrod_missing_mask.npy'),
                        help='NIMROD missing mask path')
    # Model hyperparameters
    parser.add_argument('--in_channels',          type=int,   default=54)
    parser.add_argument('--out_channels',         type=int,   default=1)
    parser.add_argument('--base_channels',        type=int,   default=48)
    parser.add_argument('--depth',                type=int,   default=3)
    parser.add_argument('--img_resolution',       type=int,   nargs=2, default=[1372, 1012])
    parser.add_argument('--lr_resolution',        type=int,   nargs=2, default=[50, 57])
    parser.add_argument('--hr_mean_conditioning', action='store_true', default=True)
    parser.add_argument('--sigma_data',           type=float, default=0.5)
    # Sampling parameters
    parser.add_argument('--ensemble_size', type=int,   default=4)
    parser.add_argument('--num_steps',     type=int,   default=32)
    parser.add_argument('--sigma_min',     type=float, default=0.002)
    parser.add_argument('--sigma_max',     type=float, default=80.0)
    parser.add_argument('--base_seed',     type=int,   default=42)
    # Resume running from breakpoint
    parser.add_argument('--resume_dir', type=str, default=None,
                        help='Breakpoint file saving/reading directory (default is the same directory as the script)')
    # other
    parser.add_argument('--device',      type=str, default='cuda')
    parser.add_argument('--num_workers', type=int, default=4)

    args = parser.parse_args()
    args.img_resolution = tuple(args.img_resolution)
    args.lr_resolution  = tuple(args.lr_resolution)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Equipment used:{device}")

    metrics = compute_diffusion_metrics(args, device)

    print("\n\n" + "=" * 60)
    print_metrics("Diffusion（WD / LPIPS / LSD）", metrics)
    print("=" * 60)
    print("\nCalculation completed!")


if __name__ == "__main__":
    main()
