"""Calculate the SAL value of the Diffusion model (Structure, Amplitude, Location)

Load the Diffusion model (including regression_net) from checkpoint, calculate the SAL value on the test set, and visualize it

Reference:
- traditional_SAL_metrics.py: SAL calculation implementation
- traditional_SAL_visualization.py: SAL visualization implementation
- calculate_fss.py: Diffusion model loading and inference"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gc
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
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
from tqdm import tqdm
import numpy as np
from scipy import stats

from dataset import CorrDiffDataset
from lightweight_corrdiff import LightweightCorrDiff, edm_sampler
from traditional_SAL_metrics import calculate_sal_batch
from traditional_SAL_visualization import plot_sal_single_model


# ============================================================================
# constant definition
# ============================================================================

SQRT_MIN = 0.0
SQRT_MAX = 181.01657104492188


# ============================================================================
# Helper function
# ============================================================================

def denormalize_nimrod(normalized_data):
    """Denormalize NIMROD / model output to mm/h

    Normalization process:
      1. x (mm/h) → x*32 (Nimrod internal unit)
      2. sqrt(x*32) = sqrt_val
      3. (sqrt_val - SQRT_MIN) / (SQRT_MAX - SQRT_MIN) * 2 - 1 → [-1, 1]

    Denormalization (this function):
      1. (norm+1)/2 * (SQRT_MAX - SQRT_MIN) + SQRT_MIN → sqrt_val = sqrt(x*32)
      2. sqrt_val^2 = x * 32
      3. / 32 → x (mm/h) ← /32 Only do it once, don’t repeat it"""
    if torch.is_tensor(normalized_data):
        sqrt_data = (normalized_data + 1.0) / 2.0 * (SQRT_MAX - SQRT_MIN) + SQRT_MIN
        rainfall = sqrt_data ** 2 / 32.0   # /32 Only this one
        rainfall = torch.clamp(rainfall, min=0.0)
    else:
        normalized_data_np = np.asarray(normalized_data)
        sqrt_data = (normalized_data_np + 1.0) / 2.0 * (SQRT_MAX - SQRT_MIN) + SQRT_MIN
        rainfall = sqrt_data ** 2 / 32.0   # /32 Only this one
        rainfall = np.maximum(rainfall, 0.0)
    return rainfall


def _remap_bn_to_norm(state_dict):
    """Map the bn1/bn2 keys of the old checkpoint to norm1/norm2 (compatible with the BatchNorm version of regression)"""
    new_sd = {}
    for k, v in state_dict.items():
        new_k = k.replace('.bn1.', '.norm1.').replace('.bn2.', '.norm2.')
        new_sd[new_k] = v
    if any(k != nk for k, nk in zip(state_dict.keys(), new_sd.keys())):
        print("  (remapped bn1/bn2 -> norm1/norm2 for regression_net compatibility)")
    return new_sd


def load_diffusion_model(checkpoint_path, regression_checkpoint_path, device, args):
    """Load the complete Diffusion model (including regression_net and diffusion_net) from checkpoint
    Supports v1 (model_state_dict/diffusion_net) and v2 (diffusion_backbone_state_dict) formats

    Returns:
        (model, student_t_nu): loaded model and Student-t degree of freedom parameters"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # v2 format: includes diffusion_backbone_state_dict, sigma_data, P_mean, P_std
    sigma_data = 0.5
    if 'sigma_data' in checkpoint:
        sigma_data = float(checkpoint['sigma_data'])
    if hasattr(args, 'sigma_data') and args.sigma_data is not None:
        sigma_data = args.sigma_data

    # Read student_t_nu (t-EDM heavy tail noise parameter)
    student_t_nu = 0.0
    if hasattr(args, 'student_t_nu') and args.student_t_nu is not None:
        student_t_nu = args.student_t_nu
    elif 'student_t_nu' in checkpoint:
        student_t_nu = float(checkpoint['student_t_nu'])
    if student_t_nu > 0:
        print(f"   student_t_nu = {student_t_nu:.1f}(t-EDM heavy tail sampling)")

    model = LightweightCorrDiff(
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        base_channels=args.base_channels,
        depth=args.depth,
        img_resolution=args.img_resolution,
        lr_resolution=args.lr_resolution,
        hr_mean_conditioning=args.hr_mean_conditioning,
        sigma_data=sigma_data,
    ).to(device)

    # Load diffusion section
    if 'diffusion_backbone_state_dict' in checkpoint:
        model.diffusion_net.backbone.load_state_dict(checkpoint['diffusion_backbone_state_dict'])
        print(f"✓ Load diffusion backbone from v2 checkpoint:{checkpoint_path}")
        if 'sigma_data' in checkpoint:
            model.diffusion_net.sigma_data = checkpoint['sigma_data']
            print(f"   sigma_data = {checkpoint['sigma_data']:.6f}")
    elif 'ema_state_dict' in checkpoint:
        model.diffusion_net.backbone.load_state_dict(checkpoint['ema_state_dict'])
        print(f"✓ Load diffusion backbone from v2 EMA checkpoint:{checkpoint_path}")
    elif 'model_state_dict' in checkpoint:
        model.diffusion_net.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Load diffusion_net from v1 checkpoint:{checkpoint_path}")
    elif 'diffusion_net' in checkpoint:
        model.diffusion_net.load_state_dict(checkpoint['diffusion_net'])
        print(f"✓ Load diffusion_net from v1 checkpoint:{checkpoint_path}")
    else:
        try:
            model.diffusion_net.load_state_dict(checkpoint)
            print(f"✓ Load diffusion_net from checkpoint:{checkpoint_path}")
        except Exception as e:
            print(f"Warning: Unable to load diffusion_net:{e}")

    # Load regression_net (use bn->norm mapping to be compatible with old BatchNorm version checkpoint)
    if 'regression_net' in checkpoint:
        model.regression_net.load_state_dict(_remap_bn_to_norm(checkpoint['regression_net']))
        print(f"✓ Load regression_net from checkpoint")
    elif regression_checkpoint_path:
        reg_ckpt = torch.load(regression_checkpoint_path, map_location=device, weights_only=False)
        if 'model_state_dict' in reg_ckpt:
            reg_sd = reg_ckpt['model_state_dict']
        elif 'regression_net' in reg_ckpt:
            reg_sd = reg_ckpt['regression_net']
        else:
            reg_sd = reg_ckpt
        model.regression_net.load_state_dict(_remap_bn_to_norm(reg_sd))
        print(f"✓ Load regression_net from a separate checkpoint:{regression_checkpoint_path}")
    else:
        print("⚠️ WARNING: regression_checkpoint not provided, regression_net uses random initialization")

    model.eval()
    return model, student_t_nu


def _is_edm_precond(model):
    """Detect if it is v2 format (EDMPrecond wrapper of diffusion_net)"""
    return hasattr(model.diffusion_net, 'backbone')


def predict_diffusion_edm(model, img_lr, device, num_steps=32, sigma_min=0.002,
                          sigma_max=80.0, seed=None, student_t_nu=0.0):
    """v2 model: Use EDM multi-step sampling, support t-EDM (student_t_nu > 0) heavy-tail sampling"""
    y_mean = model.regression_step(img_lr)
    cond = model._build_condition(img_lr, y_mean)
    B = img_lr.shape[0]
    h_hr, w_hr = model.img_resolution
    out_ch = model.regression_net.out_channels
    shape = (B, out_ch, h_hr, w_hr)

    residual_hat = edm_sampler(
        diffusion_net=model.diffusion_net,
        condition=cond,
        shape=shape,
        num_steps=num_steps,
        sigma_min=sigma_min,
        sigma_max=sigma_max,
        device=device,
        seed=seed,
        student_t_nu=student_t_nu,
    )
    return y_mean + residual_hat


def predict_diffusion_single_sigma(model, img_lr, device, sigma_val, P_mean=-2.0, P_std=1.0,
                                   use_v_prediction=True, seed=None, student_t_nu=0.0):
    """Diffusion inference: v2 uses EDM multi-step sampling, v1 uses single sigma inference"""
    if _is_edm_precond(model):
        return predict_diffusion_edm(
            model, img_lr, device,
            num_steps=32, sigma_min=0.002, sigma_max=80.0, seed=seed,
            student_t_nu=student_t_nu,
        )

    # v1 single sigma inference
    batch_size = img_lr.shape[0]
    h_hr, w_hr = model.img_resolution

    y_mean = model(img_lr, mode="regression")

    if seed is not None:
        torch.manual_seed(seed)
    epsilon = torch.randn_like(y_mean)

    if not isinstance(sigma_val, torch.Tensor):
        sigma_val = torch.tensor(float(sigma_val), device=device, dtype=img_lr.dtype)
    else:
        sigma_val = sigma_val.to(device=device, dtype=img_lr.dtype)
    sigma_val = sigma_val.view(1, 1, 1, 1).expand(batch_size, -1, -1, -1)

    x_t = sigma_val * epsilon

    if model.hr_mean_conditioning:
        img_lr_upsampled = F.interpolate(img_lr, size=(h_hr, w_hr), mode='bilinear', align_corners=False)
        condition = torch.cat([y_mean, img_lr_upsampled], dim=1)
    else:
        img_lr_upsampled = F.interpolate(img_lr, size=(h_hr, w_hr), mode='bilinear', align_corners=False)
        condition = img_lr_upsampled

    net_input = torch.cat([x_t, condition], dim=1)
    sigma_for_time = sigma_val[:, 0, 0, 0]
    time_val = 500 + 250 * (torch.log(sigma_for_time) - P_mean) / P_std
    time_val = time_val.clamp(0, 999).view(-1)
    model_output = model.diffusion_net(net_input, time_val)

    if use_v_prediction:
        residual_hat = (x_t - sigma_val * model_output) / (1 + sigma_val ** 2)
    else:
        residual_hat = x_t - sigma_val * model_output

    y_pred = y_mean + residual_hat
    return y_pred


def calculate_sal_on_dataset(model, dataloader, device, P_mean=-2.0, P_std=1.0, sigma_min=0.02,
                             use_v_prediction=True, inference_sigma=None, inference_seed=42,
                             use_missing_mask=True, mask_path=None, thr_factor=1/15, thr_quantile=0.95,
                             min_threshold=0.1, verbose=True, print_sample_info=5,
                             n_workers=4, checkpoint_every=3000, checkpoint_path=None,
                             student_t_nu=0.0):
    """Calculate Diffusion model SAL values on a data set

    Denormalization instructions:
      y_pred = y_mean + residual_hat (both in normalized [-1,1] space)
      denormalize_nimrod: sqrt_val=sqrt(x*32) → x*32 → /32 → mm/h
      /32 is only done once, UKV data does not use this function."""
    model.eval()

    # ---- Mask: Load only once ----
    missing_mask_cache = None
    if use_missing_mask:
        if mask_path is None:
            mask_path = Path(__file__).parent.parent / "evaluation_mask" / "nimrod_missing_mask.npy"
        else:
            mask_path = Path(mask_path)
        if Path(mask_path).exists():
            raw = np.load(mask_path)
            if raw.ndim != 2:
                raise ValueError(f"Mask should be 2D, but is{raw.shape}")
            missing_mask_cache = raw.astype(bool)
            if verbose:
                print(f"✓ Missing mask loaded successfully (only loaded once): shape={missing_mask_cache.shape}, "
                      f"missing ratio ={missing_mask_cache.mean():.2%}")
        else:
            if verbose:
                print(f"Warning: mask file not found{mask_path}, do not use mask")
            use_missing_mask = False

    # ---- Deterministic reasoning sigma ----
    sigma_val = inference_sigma if inference_sigma is not None else max(
        np.exp(P_mean + P_std * stats.norm.ppf(0.5)), sigma_min
    )
    if verbose:
        print(f"Diffusion reasoning sigma:{sigma_val:.4f} "
              f"({'specified' if inference_sigma is not None else 'training-distribution median'})")

    all_sal_results = []
    sample_count = 0
    batch_count = 0

    print(f"\nStart calculating SAL (batch)... print_sample_info={print_sample_info}")
    try:
        with torch.no_grad():
            for img_clean, img_lr in tqdm(dataloader, desc="process batch",
                                          disable=not verbose, unit='batch'):
                img_clean = img_clean.to(device)   # (B, 1, H, W) normalized [-1,1]
                img_lr = img_lr.to(device)

                # Diffusion reasoning (normalized space)
                y_pred = predict_diffusion_single_sigma(
                    model, img_lr, device, sigma_val, P_mean, P_std,
                    use_v_prediction, inference_seed,
                    student_t_nu=student_t_nu,
                )

                # Denormalized to mm/h
                # y_pred in normalized space: sqrt_val^2/32 = x mm/h, /32 is done only once
                y_pred_denorm = denormalize_nimrod(y_pred)           # (B,1,H,W) mm/h
                img_clean_denorm = denormalize_nimrod(img_clean)     # (B,1,H,W) mm/h

                # The first batch: verify the numerical range
                if batch_count == 0 and verbose:
                    for tag, t in [("Diffusion forecast", y_pred_denorm), ("true value", img_clean_denorm)]:
                        print(f"  [{tag}] min={t.min().item():.4f}  max={t.max().item():.4f}  "
                              f"mean={t.mean().item():.4f} mm/h")
                        if torch.isnan(t).any() or torch.isinf(t).any():
                            print(f"  ⚠️  {tag}Contains NaN/Inf!")
                        if (t < 0).any():
                            print(f"  ⚠️  {tag}Including negative values ​​(quantity:{(t < 0).sum().item()}）")

                y_pred_np = y_pred_denorm.cpu().numpy()[:, 0, :, :]      # (B, H, W)
                img_clean_np = img_clean_denorm.cpu().numpy()[:, 0, :, :]  # (B, H, W)

                # First batch: verify mask shape
                if batch_count == 0 and use_missing_mask and missing_mask_cache is not None:
                    if y_pred_np.shape[1:] != missing_mask_cache.shape:
                        raise ValueError(
                            f"Mask shape{missing_mask_cache.shape}with data shape"
                            f"{y_pred_np.shape[1:]}No match!"
                        )
                    if verbose:
                        print(f"✓ Mask shape verification passed:{missing_mask_cache.shape}")

                # Calculate SAL for this batch (multi-process parallel)
                batch_sal = calculate_sal_batch(
                    obs_batch=img_clean_np,
                    pred_batch=y_pred_np,
                    thr_factor=thr_factor,
                    thr_quantile=thr_quantile,
                    min_threshold=min_threshold,
                    denormalize=None,
                    mask=missing_mask_cache,
                    verbose=False,
                    n_workers=n_workers,
                )

                # Print first N sample details (catch numerical problems early)
                if print_sample_info > 0:
                    for i in range(y_pred_np.shape[0]):
                        global_idx = sample_count + i
                        if global_idx >= print_sample_info:
                            break
                        obs_s = img_clean_np[i]
                        pred_s = y_pred_np[i]
                        S, A, L = batch_sal[i]
                        vm = (~missing_mask_cache if use_missing_mask and missing_mask_cache is not None
                              else np.ones(obs_s.shape, dtype=bool))
                        print(f"\n[Sample #{global_idx+1}] shape={obs_s.shape}, "
                              f"Effective pixels ={vm.sum()} / {vm.size}")
                        print(f"True value: min={obs_s[vm].min():.4f}  max={obs_s[vm].max():.4f}  "
                              f"mean={obs_s[vm].mean():.4f}  "
                              f"non-zero(>{min_threshold})={np.sum(obs_s[vm]>min_threshold)}")
                        print(f"Predicted value: min={pred_s[vm].min():.4f}  max={pred_s[vm].max():.4f}  "
                              f"mean={pred_s[vm].mean():.4f}  "
                              f"non-zero(>{min_threshold})={np.sum(pred_s[vm]>min_threshold)}")
                        flags = []
                        if np.isnan(obs_s).any() or np.isnan(pred_s).any():
                            flags.append("NaN")
                        if np.isinf(obs_s).any() or np.isinf(pred_s).any():
                            flags.append("Inf")
                        if (obs_s < 0).any() or (pred_s < 0).any():
                            flags.append("negative value")
                        print(f"Exception checking:{'⚠️  ' + ', '.join(flags) if flags else '✓ OK'}")
                        print(f"  SAL:  S={S:.4f}  A={A:.4f}  L={L:.4f}"
                              + ("  ⚠️ NaN" if np.isnan([S, A, L]).any() else ""))

                all_sal_results.append(batch_sal)
                batch_count += 1
                sample_count += batch_sal.shape[0]

                # Release memory immediately
                del y_pred, y_pred_denorm, img_clean_denorm, img_clean, img_lr
                del y_pred_np, img_clean_np, batch_sal
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if batch_count % 20 == 0:
                    gc.collect()

                # Save intermediate results every checkpoint_every sample
                if checkpoint_every > 0 and checkpoint_path and sample_count % checkpoint_every < dataloader.batch_size:
                    ckpt_arr = np.concatenate(all_sal_results, axis=0)
                    np.save(checkpoint_path, ckpt_arr)
                    if verbose:
                        print(f"[checkpoint] saved{sample_count}samples ->{checkpoint_path}")

    except Exception as e:
        print(f"\nError: At page{batch_count + 1}An error occurred during batches:{e}")
        import traceback
        traceback.print_exc()
        raise

    if len(all_sal_results) == 0:
        raise ValueError("No SAL values ​​were successfully calculated, please check the data and model")

    sal_array = np.concatenate(all_sal_results, axis=0)
    if verbose:
        print(f"✓ Data processing is completed, a total of{len(sal_array)}samples")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return sal_array


def main():
    parser = argparse.ArgumentParser(description='Calculate the SAL value of the Diffusion model')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Diffusion model checkpoint path')
    parser.add_argument('--regression_checkpoint', type=str, default=None,
                        help='Regression model checkpoint path (if not found in diffusion)')
    parser.add_argument('--data_dir', type=str, required=True,
                        help='data directory')

    parser.add_argument('--in_channels', type=int, default=54)
    parser.add_argument('--out_channels', type=int, default=1)
    parser.add_argument('--base_channels', type=int, default=48)
    parser.add_argument('--depth', type=int, default=3)
    parser.add_argument('--img_resolution', type=int, nargs=2, default=[1372, 1012])
    parser.add_argument('--lr_resolution', type=int, nargs=2, default=[50, 57])
    parser.add_argument('--hr_mean_conditioning', action='store_true')

    parser.add_argument('--split', type=str, default='test', choices=['train', 'valid', 'test'])
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)

    parser.add_argument('--thr_factor', type=float, default=1/15)
    parser.add_argument('--thr_quantile', type=float, default=0.95)
    parser.add_argument('--min_threshold', type=float, default=0.1)

    parser.add_argument('--use_missing_mask', action='store_true', default=True)
    parser.add_argument('--no_use_missing_mask', action='store_false', dest='use_missing_mask')
    parser.add_argument('--mask_path', type=str, default=None)

    parser.add_argument('--P_mean', type=float, default=-2.0)
    parser.add_argument('--P_std', type=float, default=1.0)
    parser.add_argument('--sigma_min', type=float, default=0.02)
    parser.add_argument('--use_v_prediction', action='store_true', default=True)
    parser.add_argument('--inference_sigma', type=float, default=None)
    parser.add_argument('--inference_seed', type=int, default=42)
    parser.add_argument('--student_t_nu', type=float, default=None,
                        help='Student-t degrees of freedom (t-EDM); automatically read from checkpoint by default, 0=Gaussian')

    parser.add_argument('--save_visualization', action='store_true')
    parser.add_argument('--vis_save_path', type=str, default=None)
    parser.add_argument('--model_name', type=str, default='Diffusion')
    parser.add_argument('--save_results', action='store_true', default=True)
    parser.add_argument('--no_save_results', action='store_false', dest='save_results')
    parser.add_argument('--results_save_path', type=str, default=None)
    parser.add_argument('--print_sample_info', type=int, default=5)
    parser.add_argument('--n_workers', type=int, default=4,
                        help='Number of SAL parallel calculation processes (default: 4)')
    parser.add_argument('--checkpoint_every', type=int, default=3000,
                        help='Save intermediate results every N samples (default: 3000)')
    parser.add_argument('--checkpoint_path', type=str, default=None,
                        help='Intermediate result path (automatically generated by default)')
    parser.add_argument('--device', type=str, default='cuda', choices=['cuda', 'cpu'])

    args = parser.parse_args()
    args.img_resolution = tuple(args.img_resolution)
    args.lr_resolution = tuple(args.lr_resolution)

    if args.device == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA is not available, using CPU")
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)

    print("="*80)
    print("Diffusion model SAL calculation script")
    print("="*80)
    print(f"Diffusion Checkpoint: {args.checkpoint}")
    print(f"Regression Checkpoint: {args.regression_checkpoint}")
    print(f"Data directory:{args.data_dir}")
    print(f"equipment:{device}")
    print("="*80)

    dataset = CorrDiffDataset(args.data_dir, split=args.split)
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=(device.type == 'cuda')
    )
    print(f"Dataset size:{len(dataset)}samples\n")

    model, student_t_nu = load_diffusion_model(
        args.checkpoint, args.regression_checkpoint, device, args
    )
    print()

    mask_path = Path(args.mask_path) if args.mask_path else None

    sal_results_dir = Path(__file__).parent / "sal_results"
    sal_results_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path_arg = args.checkpoint_path
    if not checkpoint_path_arg and args.checkpoint_every > 0:
        checkpoint_name = Path(args.checkpoint).stem
        checkpoint_path_arg = str(sal_results_dir / f"{checkpoint_name}_checkpoint.npy")
        print(f"Intermediate results will be{args.checkpoint_every}Save samples to:{checkpoint_path_arg}")

    sal_array = calculate_sal_on_dataset(
        model, dataloader, device,
        P_mean=args.P_mean, P_std=args.P_std, sigma_min=args.sigma_min,
        use_v_prediction=args.use_v_prediction,
        inference_sigma=args.inference_sigma, inference_seed=args.inference_seed,
        use_missing_mask=args.use_missing_mask, mask_path=mask_path,
        thr_factor=args.thr_factor, thr_quantile=args.thr_quantile,
        min_threshold=args.min_threshold,
        verbose=True, print_sample_info=args.print_sample_info,
        n_workers=args.n_workers,
        checkpoint_every=args.checkpoint_every,
        checkpoint_path=checkpoint_path_arg,
        student_t_nu=student_t_nu,
    )

    S, A, L = sal_array[:, 0], sal_array[:, 1], sal_array[:, 2]
    valid_mask = ~(np.isnan(S) | np.isnan(A) | np.isnan(L))
    n_valid = np.sum(valid_mask)
    n_total = len(sal_array)

    print("\n" + "="*80)
    print("SAL result statistics")
    print("="*80)
    print(f"Total number of samples:{n_total}, effective number of samples:{n_valid} ({100*n_valid/n_total:.1f}%)")
    if n_valid > 0:
        S_v, A_v, L_v = S[valid_mask], A[valid_mask], L[valid_mask]
        print(f"Structure: {np.nanmean(S_v):.4f} ± {np.nanstd(S_v):.4f}")
        print(f"Amplitude: {np.nanmean(A_v):.4f} ± {np.nanstd(A_v):.4f}")
        print(f"Location:  {np.nanmean(L_v):.4f} ± {np.nanstd(L_v):.4f}")
    print("="*80)

    if args.save_results:
        results_dir = Path(__file__).parent / "sal_results"
        results_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_name = Path(args.checkpoint).stem
        results_save_path = results_dir / f"{checkpoint_name}_sal_{args.split}.npy"
        if args.results_save_path:
            results_save_path = Path(args.results_save_path)
        np.save(results_save_path, sal_array)
        print(f"✓ SAL results saved to:{results_save_path}\n")

    if args.save_visualization:
        vis_dir = Path(__file__).parent / "sal_visualizations"
        vis_dir.mkdir(parents=True, exist_ok=True)
        vis_save_path = vis_dir / f"diffusion_sal_{args.split}.png"
        if args.vis_save_path:
            vis_save_path = Path(args.vis_save_path)
        plot_sal_single_model(
            sal_array=sal_array, model_name=args.model_name,
            save_path=str(vis_save_path), figsize=(12, 8), dpi=300
        )
        print(f"✓ SAL visualization saved to:{vis_save_path}\n")

    print("="*80)
    print("SAL calculation completed!")
    print("="*80)


if __name__ == "__main__":
    main()
