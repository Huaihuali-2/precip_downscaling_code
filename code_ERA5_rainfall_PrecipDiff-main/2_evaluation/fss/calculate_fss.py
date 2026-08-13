"""Standalone Diffusion model FSS calculation script (correctly implemented)
Implemented strictly according to the formula of Roberts & Lean (2008) paper

Load the complete diffusion model (including regression_net and diffusion_net) from checkpoint,
Calculate the FSS value on the test set.

Key features:
1. Support v-prediction and epsilon-prediction
2. Support single sigma reasoning and multi-sigma average reasoning
3. Use inference methods consistent with training

Usage example:
    #Basic usage (using training distribution median sigma, v-prediction)
    python calculate_fss.py \
        --checkpoint /path/to/best_diffusion_model.pth \
        --regression_checkpoint /path/to/best_regression_model.pth \
        --data_dir /path/to/data \
        --split test \
        --hr_mean_conditioning
    
    # Use multiple sigmas to average (more accurate but slower)
    python calculate_fss.py \
        --checkpoint /path/to/best_diffusion_model.pth \
        --regression_checkpoint /path/to/best_regression_model.pth \
        --data_dir /path/to/data \
        --split test \
        --use_multi_sigma \
        --num_sigma_samples 5 \
        --hr_mean_conditioning
    
    # Use fixed sigma and random seeds (deterministic inference)
    python calculate_fss.py \
        --checkpoint /path/to/best_diffusion_model.pth \
        --regression_checkpoint /path/to/best_regression_model.pth \
        --data_dir /path/to/data \
        --split test \
        --inference_sigma 0.135 \
        --inference_seed 42 \
        --hr_mean_conditioning"""

import sys
import os
# Add the current script directory to the front of the path (make sure to import the local fss_metrics_correct first)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# Parent path bootstrap is handled above (1_model + evaluation helpers).
sys.path.insert(1, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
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

# NIMROD denormalization constant (consistent with calculate_ukv_fss.py)
SQRT_MIN = 0.0
SQRT_MAX = 181.01657104492188


def denormalize_to_mmh(x: torch.Tensor) -> torch.Tensor:
    """Denormalize precipitation data in normalized space [-1, 1] to mm/h.
    Inverse of the NIMROD sqrt normalization used in the HDF5 targets.

    Normalization process: x_mmh -> *32 -> sqrt -> scale to [-1,1]
    Denormalization: [-1,1] -> [0, SQRT_MAX] -> square -> /32 -> mm/h

    Note: The diffusion model may output values slightly outside [-1,1] (e.g. -1.05),
    You must clamp sqrt_data >= 0 before squaring, otherwise negative values will produce false positive precipitation after squaring."""
    sqrt_data = (x + 1.0) / 2.0 * (SQRT_MAX - SQRT_MIN) + SQRT_MIN
    sqrt_data = torch.clamp(sqrt_data, min=0.0)
    rainfall = sqrt_data ** 2 / 32.0
    return rainfall


from fss_metrics_correct import (
    calculate_fss_correct,
    calculate_fss_multiple_thresholds_correct,
    calculate_fss_multiple_scales_correct,
    calculate_fss_batch_accumulated_correct,
    calculate_fss_batch_accumulated_multiple_correct,
    calculate_fss_batch_accumulated_efss_correct,
    compute_fss_from_accumulated_stats_correct,
    calculate_percentile_thresholds
)


def _remap_bn_to_norm(state_dict):
    """Remap old checkpoint keys: bn1->norm1, bn2->norm2."""
    new_sd = {}
    for k, v in state_dict.items():
        new_k = k.replace('.bn1.', '.norm1.').replace('.bn2.', '.norm2.')
        new_sd[new_k] = v
    if any(k != nk for k, nk in zip(state_dict.keys(), new_sd.keys())):
        print("  (remapped bn1/bn2 -> norm1/norm2 for compatibility)")
    return new_sd


def load_diffusion_model_v2(checkpoint_path, device, args):
    """Load v2 diffusion model (EDM preconditioning + GroupNorm)."""
    sigma_data = getattr(args, 'sigma_data', 0.5)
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

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # v2 checkpoint saves backbone inside EDMPrecond
    if 'diffusion_backbone_state_dict' in ckpt:
        model.diffusion_net.backbone.load_state_dict(ckpt['diffusion_backbone_state_dict'])
        print(f"✅ Loaded v2 diffusion backbone: {checkpoint_path}")
        if 'sigma_data' in ckpt:
            model.diffusion_net.sigma_data = ckpt['sigma_data']
            print(f"   sigma_data = {ckpt['sigma_data']:.4f}")
    elif 'ema_state_dict' in ckpt:
        model.diffusion_net.backbone.load_state_dict(ckpt['ema_state_dict'])
        print(f"✅ Loaded v2 EMA weights: {checkpoint_path}")
    else:
        raise ValueError(f"Cannot parse v2 checkpoint: {list(ckpt.keys())}")

    # Load regression_net
    if args.regression_checkpoint:
        print(f"Loading regression_net: {args.regression_checkpoint}")
        reg_ckpt = torch.load(args.regression_checkpoint, map_location=device, weights_only=False)
        if 'model_state_dict' in reg_ckpt:
            reg_sd = reg_ckpt['model_state_dict']
        elif 'regression_net' in reg_ckpt:
            reg_sd = reg_ckpt['regression_net']
        else:
            reg_sd = reg_ckpt
        model.regression_net.load_state_dict(_remap_bn_to_norm(reg_sd))
        print("  ✅ regression_net loaded")

    model.eval()
    return model


def load_diffusion_model(checkpoint_path, device, args):
    """Load diffusion model — automatically detects v1/v2 formats."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # v2 format has 'diffusion_backbone_state_dict'
    if 'diffusion_backbone_state_dict' in ckpt or 'ema_state_dict' in ckpt:
        del ckpt
        return load_diffusion_model_v2(checkpoint_path, device, args)

    # --- Legacy v1 loading ---
    sigma_data = getattr(args, 'sigma_data', 0.5)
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

    if 'model_state_dict' in ckpt:
        model.diffusion_net.backbone.load_state_dict(_remap_bn_to_norm(ckpt['model_state_dict']))
        print(f"✅ Loaded v1 diffusion_net -> backbone: {checkpoint_path}")
    elif 'diffusion_net' in ckpt:
        model.diffusion_net.backbone.load_state_dict(_remap_bn_to_norm(ckpt['diffusion_net']))
    else:
        try:
            model.diffusion_net.backbone.load_state_dict(_remap_bn_to_norm(ckpt))
        except Exception:
            print("⚠️  Cannot load diffusion weights — using random init")

    if args.regression_checkpoint:
        reg_ckpt = torch.load(args.regression_checkpoint, map_location=device, weights_only=False)
        if 'model_state_dict' in reg_ckpt:
            reg_sd = reg_ckpt['model_state_dict']
        elif 'regression_net' in reg_ckpt:
            reg_sd = reg_ckpt['regression_net']
        else:
            reg_sd = reg_ckpt
        model.regression_net.load_state_dict(_remap_bn_to_norm(reg_sd))
        print(f"  ✅ regression_net loaded")

    model.eval()
    return model


def predict_diffusion_edm(
    model,
    img_lr,
    device,
    num_steps=32,
    sigma_min=0.002,
    sigma_max=80.0,
    rho=7.0,
    S_churn=0.0,
    seed=None,
    ensemble_size=1,
    cfg_scale=1.0,
    student_t_nu=0.0,
):
    """
    Multi-step EDM sampling with optional ensemble averaging.

    When ensemble_size > 1, runs the sampler multiple times with different
    random seeds and averages the predictions.  This removes stochastic
    noise and significantly improves deterministic metrics like FSS.

    Args:
        model:         LightweightCorrDiff (v2, with EDMPrecond diffusion_net)
        img_lr:        (B, C_in, H_lr, W_lr)
        device:        torch device
        num_steps:     number of Euler steps (32 is a good default)
        sigma_min/max: noise range for the schedule
        rho:           schedule curvature (EDM default: 7)
        S_churn:       stochasticity (0 = deterministic)
        seed:          base RNG seed (each member uses seed+i)
        ensemble_size: number of ensemble members to average (1 = single sample)

    Returns:
        y_pred: (B, C_out, H_hr, W_hr) — (ensemble-mean) prediction
    """
    with torch.no_grad():
        y_mean = model.regression_step(img_lr)
        cond = model._build_condition(img_lr, y_mean)

        B = img_lr.shape[0]
        h_hr, w_hr = model.img_resolution
        out_ch = model.regression_net.out_channels
        shape = (B, out_ch, h_hr, w_hr)

        if ensemble_size <= 1:
            residual_hat = edm_sampler(
                diffusion_net=model.diffusion_net,
                condition=cond,
                shape=shape,
                num_steps=num_steps,
                sigma_min=sigma_min,
                sigma_max=sigma_max,
                rho=rho,
                S_churn=S_churn,
                device=device,
                seed=seed,
                cfg_scale=cfg_scale,
                student_t_nu=student_t_nu,
            )
        else:
            residual_sum = torch.zeros(shape, device=device)
            for i in range(ensemble_size):
                member_seed = (seed + i) if seed is not None else None
                r = edm_sampler(
                    diffusion_net=model.diffusion_net,
                    condition=cond,
                    shape=shape,
                    num_steps=num_steps,
                    sigma_min=sigma_min,
                    sigma_max=sigma_max,
                    rho=rho,
                    S_churn=S_churn,
                    device=device,
                    seed=member_seed,
                    cfg_scale=cfg_scale,
                    student_t_nu=student_t_nu,
                )
                residual_sum.add_(r)
                del r
            residual_hat = residual_sum / ensemble_size

        y_pred = y_mean + residual_hat

    return y_pred


def predict_diffusion_edm_members(
    model,
    img_lr,
    device,
    num_steps=32,
    sigma_min=0.002,
    sigma_max=80.0,
    rho=7.0,
    S_churn=0.0,
    seed=None,
    ensemble_size=1,
    cfg_scale=1.0,
    student_t_nu=0.0,
):
    """Similar to predict_diffusion_edm, but does not average ensemble members,
    Instead, the predictions for each member are stacked and returned as (N, B, C, H, W) for use by eFSS/probabilistic indicators.

    Args and return:
        All args are the same as predict_diffusion_edm.
        Returns: y_pred_members, shape (ensemble_size, B, C_out, H_hr, W_hr)"""
    with torch.no_grad():
        y_mean = model.regression_step(img_lr)
        cond = model._build_condition(img_lr, y_mean)

        B = img_lr.shape[0]
        h_hr, w_hr = model.img_resolution
        out_ch = model.regression_net.out_channels
        shape = (B, out_ch, h_hr, w_hr)

        members = []
        for i in range(ensemble_size):
            member_seed = (seed + i) if seed is not None else None
            r = edm_sampler(
                diffusion_net=model.diffusion_net,
                condition=cond,
                shape=shape,
                num_steps=num_steps,
                sigma_min=sigma_min,
                sigma_max=sigma_max,
                rho=rho,
                S_churn=S_churn,
                device=device,
                seed=member_seed,
                cfg_scale=cfg_scale,
                student_t_nu=student_t_nu,
            )
            members.append(y_mean + r)
            del r
        # (N, B, C, H, W)
        return torch.stack(members, dim=0)


# --- Legacy wrappers (redirect to EDM sampler for backward compat) ---

def predict_diffusion_single_sigma(
    model, img_lr, device, sigma_val=None,
    P_mean=-2.0, P_std=1.0, use_v_prediction=True, seed=None,
    ensemble_size=1, sigma_max=80.0, num_steps=32, cfg_scale=1.0,
    student_t_nu=0.0,
):
    """Legacy wrapper — now uses proper multi-step EDM sampling."""
    return predict_diffusion_edm(
        model, img_lr, device,
        num_steps=num_steps, seed=seed,
        ensemble_size=ensemble_size, sigma_max=sigma_max,
        cfg_scale=cfg_scale,
        student_t_nu=student_t_nu,
    )


def predict_diffusion_multi_sigma(
    model, img_lr, device, sigma_list=None,
    P_mean=-2.0, P_std=1.0, use_v_prediction=True, seed=None,
    ensemble_size=1, sigma_max=80.0, num_steps=32, cfg_scale=1.0,
    student_t_nu=0.0,
):
    """Legacy wrapper — now uses proper multi-step EDM sampling."""
    return predict_diffusion_edm(
        model, img_lr, device,
        num_steps=num_steps, seed=seed,
        ensemble_size=ensemble_size, sigma_max=sigma_max,
        cfg_scale=cfg_scale,
        student_t_nu=student_t_nu,
    )


def calculate_fss_on_dataset_diffusion(
    model,
    dataloader,
    device,
    thresholds=[-0.982883, -0.961726, -0.923452, -0.891745],
    neighborhood_sizes=[21, 41, 61, 81, 101, 121],
    comprehensive=False,
    use_percentiles=False,
    percentiles=[75, 90, 95, 99],
    exclude_zeros_for_percentiles=True,
    zero_threshold=-0.99,
    use_missing_mask=False,
    valid_ratio_threshold=0.5,
    missing_mask_cache=None,
    # Diffusion specific parameters
    P_mean=-2.0,
    P_std=1.0,
    sigma_min=0.02,
    use_v_prediction=True,
    inference_sigma=None,
    use_multi_sigma=False,
    num_sigma_samples=5,
    inference_seed=None,
    # New: Ensemble average + sigma_max control
    ensemble_size=1,
    sigma_max=80.0,
    num_steps=32,
    cfg_scale=1.0,
    student_t_nu=0.0,
    # Soft threshold FSS parameters
    soft_fss=False,
    temperature=20.0,
    # Denormalization parameters
    denormalize=False,
    # eFSS (probabilistic ensemble FSS) parameters
    efss=False,
    # Breakpoint resume transmission parameters
    resume_checkpoint=None,
    checkpoint_interval=50,
):
    """Calculate the FSS of a Diffusion model on a dataset (correct implementation)
    
    ⚠️Important: When inferring, start from pure noise (x_t = sigma * epsilon), do not use real values to construct x_t, and avoid evaluation leakage
    
    Args:
        model: Diffusion model
        dataloader: data loader
        device: device
        thresholds: threshold list (mm/h threshold should be passed in when denormalize=True)
        neighborhood_sizes: list of neighborhood sizes
        comprehensive: whether to calculate comprehensive FSS (all thresholds × all neighborhood sizes)
        use_percentiles: whether to use percentile thresholds
        percentiles: list of percentiles
        exclude_zeros_for_percentiles: Whether to exclude "no precipitation" pixels when calculating percentiles
        zero_threshold: Below this value is considered "no precipitation"
        use_missing_mask: whether to use missing mask
        valid_ratio_threshold: valid window threshold
        missing_mask_cache: preloaded mask cache (only needs to be loaded once)
        P_mean: P_mean parameter during training (default -2.0)
        P_std: P_std parameter during training (default 1.0)
        sigma_min: sigma minimum value, consistent with training (default 0.02)
        use_v_prediction: whether to use v-prediction (default True)
        inference_sigma: sigma value used during inference (None means using the median of the training distribution)
        use_multi_sigma: Whether to use multiple sigma to average (note: calculate FSS after averaging, rather than calculating each sigma separately)
        num_sigma_samples: If use_multi_sigma=True, the number of sigma used (default 5)
        inference_seed: random seed (None means random each time)
        soft_fss: Whether to use soft threshold (sigmoid) instead of hard threshold binarization (default False)
        temperature: sigmoid temperature parameter of the soft threshold. The larger the value, the closer it is to the hard threshold (default 20.0)
        denormalize: Whether to denormalize predictions and true values to mm/h before calculating FSS (default False).
                     It is strongly recommended to enable it when soft_fss=True to ensure that the T parameter is valid in mm/h space.
        efss: Enables probabilistic ensemble FSS (Schwartz et al. 2010). Each member is first hard thresholded individually,
              Then average the member dimensions to get the [0,1] probability field, and then compare avg_pool with the hard binarized true value.
              Works best with ensemble_size > 1; degrades to standard hard FSS with ensemble_size=1.
              Mutually exclusive with soft_fss.
        resume_checkpoint: breakpoint file path. If the file exists, resume from the breakpoint and save automatically during calculation.
        checkpoint_interval: How many batches to save breakpoints (default 50)."""
    model.eval()

    # eFSS and soft_fss mutually exclusive verification
    if efss and soft_fss:
        raise ValueError("--efss and --soft_fss are mutually exclusive and cannot be enabled at the same time.")

    # Determine the sigma value used for inference
    if inference_sigma is None:
        # Use the median of the training distribution (P50)
        z_median = stats.norm.ppf(0.5)  # 0.0
        sigma_median = np.exp(P_mean + P_std * z_median)
        inference_sigma = max(sigma_median, sigma_min)  # Make sure >= sigma_min
        print(f"Use the training distribution median sigma:{inference_sigma:.4f}")
    
    if use_multi_sigma:
        # Use multiple key quantiles
        quantiles = np.linspace(0.25, 0.95, num_sigma_samples)
        z_quantiles = np.array([stats.norm.ppf(q) for q in quantiles])
        sigma_list = np.exp(P_mean + P_std * z_quantiles)
        sigma_list = np.maximum(sigma_list, sigma_min)  # Make sure >= sigma_min
        print(f"Use multiple sigmas to average:{sigma_list}(common{len(sigma_list)}indivual)")
        print(f"Note: The predictions of multiple sigma will be averaged first, and then the FSS (the FSS of the integrated prediction) will be calculated.")
    else:
        sigma_list = [inference_sigma]
        print(f"Use a single sigma:{inference_sigma:.4f}")

    # Print ensemble and sigma_max configuration
    if ensemble_size > 1:
        print(f"Ensemble average:{ensemble_size}members (each sample runs{ensemble_size}EDM samples are averaged)")
    else:
        print(f"Ensemble Averaging: Not enabled (single sampling)")
    print(f"Inference sigma_max:{sigma_max:.4f}, num_steps: {num_steps}")
    if cfg_scale != 1.0:
        print(f"CFG guidance scale: {cfg_scale}")
    
    # Use batched calculations to avoid memory overflows
    print("Use batch calculation of FSS (to avoid memory overflow)...")
    print(f"Dataset size:{len(dataloader.dataset)}samples")
    
    # Print initial GPU memory usage (if using CUDA)
    if torch.cuda.is_available() and device.type == 'cuda':
        print(f"Initial GPU memory usage:{torch.cuda.memory_allocated(device) / 1024**3:.2f} GB / "
              f"{torch.cuda.max_memory_allocated(device) / 1024**3:.2f}GB (peak)")
        torch.cuda.reset_peak_memory_stats(device)  # Reset peak statistics for subsequent monitoring
    
    # Print details of the first 5 samples to detect problems in advance
    print("\n" + "="*80)
    print("Check the details of the first 5 test set samples...")
    print("="*80)
    sample_count = 0
    with torch.no_grad():
        for img_clean, img_lr in dataloader:
            if sample_count >= 5:
                break
            
            img_clean = img_clean.to(device)
            img_lr = img_lr.to(device)
            
            # Check input data
            print(f"\nSample{sample_count + 1}:")
            print(f"  img_lr: shape={img_lr.shape}, dtype={img_lr.dtype}")
            print(f"    min={img_lr.min().item():.6f}, max={img_lr.max().item():.6f}, "
                  f"mean={img_lr.mean().item():.6f}, std={img_lr.std().item():.6f}")
            print(f"Number of NaNs:{torch.isnan(img_lr).sum().item()}, "
                  f"Inf quantity:{torch.isinf(img_lr).sum().item()}")
            
            print(f"  img_clean: shape={img_clean.shape}, dtype={img_clean.dtype}")
            print(f"    min={img_clean.min().item():.6f}, max={img_clean.max().item():.6f}, "
                  f"mean={img_clean.mean().item():.6f}, std={img_clean.std().item():.6f}")
            print(f"Number of NaNs:{torch.isnan(img_clean).sum().item()}, "
                  f"Inf quantity:{torch.isinf(img_clean).sum().item()}")
            
            # Test inference (pure inference mode, do not use img_clean)
            try:
                if use_multi_sigma:
                    y_pred = predict_diffusion_multi_sigma(
                        model, img_lr, device, sigma_list, P_mean, P_std,
                        use_v_prediction, inference_seed,
                        ensemble_size=ensemble_size, sigma_max=sigma_max, num_steps=num_steps,
                        cfg_scale=cfg_scale, student_t_nu=student_t_nu,
                    )
                else:
                    y_pred = predict_diffusion_single_sigma(
                        model, img_lr, device, inference_sigma, P_mean, P_std,
                        use_v_prediction, inference_seed,
                        ensemble_size=ensemble_size, sigma_max=sigma_max, num_steps=num_steps,
                        cfg_scale=cfg_scale, student_t_nu=student_t_nu,
                    )
                
                print(f"  y_pred: shape={y_pred.shape}, dtype={y_pred.dtype}")
                print(f"    min={y_pred.min().item():.6f}, max={y_pred.max().item():.6f}, "
                      f"mean={y_pred.mean().item():.6f}, std={y_pred.std().item():.6f}")
                print(f"Number of NaNs:{torch.isnan(y_pred).sum().item()}, "
                      f"Inf quantity:{torch.isinf(y_pred).sum().item()}")
                
                # Calculate basic indicators
                mae = F.l1_loss(y_pred, img_clean).item()
                mse = F.mse_loss(y_pred, img_clean).item()
                rmse = mse ** 0.5
                print(f"  MAE: {mae:.6f}, RMSE: {rmse:.6f}")
                
                # free memory
                del y_pred, img_clean, img_lr
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                print(f"✅ Sample{sample_count + 1}Reasoning successful")
                
            except Exception as e:
                print(f"❌ Sample{sample_count + 1}Reasoning failed:{e}")
                import traceback
                traceback.print_exc()
                del img_clean, img_lr
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                break
            
            sample_count += 1
    
    print("="*80)
    print(f"The first 5 samples have been inspected, and a total of 5 samples have been inspected{sample_count}samples\n")
    
    # If using a percentile threshold, you need to collect data first to calculate the percentile
    if use_percentiles:
        print("Collect real values ​​to calculate percentile thresholds...")
        all_targets_for_percentile = []
        with torch.no_grad():
            for img_clean, img_lr in tqdm(dataloader, desc="collect true values"):
                all_targets_for_percentile.append(img_clean.cpu())
                del img_clean, img_lr
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        all_targets_tensor = torch.cat(all_targets_for_percentile, dim=0)
        del all_targets_for_percentile
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"Data collection completed, image size:{all_targets_tensor.shape[2]} x {all_targets_tensor.shape[3]}")
    
    # If using percentile threshold
    if use_percentiles:
        print(f"\nCalculate FSS using percentile threshold (percentile:{percentiles}）...")
        fss_percentile_results = {}
        
        # Calculate percentile threshold
        percentile_thresholds = calculate_percentile_thresholds(
            all_targets_tensor, 
            percentiles,
            exclude_zeros=exclude_zeros_for_percentiles,
            zero_threshold=zero_threshold
        )
        print(f"Calculated percentile threshold:{dict(zip(percentiles, percentile_thresholds))}")
        del all_targets_tensor
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        # Calculate FSS in batches
        for neighborhood_size in neighborhood_sizes:
            print(f"\nCalculate FSS (neighbor size ={neighborhood_size}）...")
            fss_dict = {}
            
            for percentile, threshold in zip(percentiles, percentile_thresholds):
                # Initialize cumulative statistics
                accumulated_stats = None
                
                # batch processing
                with torch.no_grad():
                    for img_clean, img_lr in tqdm(dataloader, desc=f"Working with percentiles{percentile}"):
                        img_clean = img_clean.to(device)
                        img_lr = img_lr.to(device)
                        
                        # Get diffusion prediction value (pure inference mode, do not use img_clean)
                        if use_multi_sigma:
                            y_pred = predict_diffusion_multi_sigma(
                                model, img_lr, device, sigma_list, P_mean, P_std,
                                use_v_prediction, inference_seed,
                                ensemble_size=ensemble_size, sigma_max=sigma_max, num_steps=num_steps,
                                cfg_scale=cfg_scale, student_t_nu=student_t_nu,
                            )
                        else:
                            y_pred = predict_diffusion_single_sigma(
                                model, img_lr, device, inference_sigma, P_mean, P_std,
                                use_v_prediction, inference_seed,
                                ensemble_size=ensemble_size, sigma_max=sigma_max, num_steps=num_steps,
                                cfg_scale=cfg_scale, student_t_nu=student_t_nu,
                            )
                        
                        # Cumulative FSS statistics (correct implementation) - computes on GPU, more efficiently
                        accumulated_stats = calculate_fss_batch_accumulated_correct(
                            y_pred,  # Keep on GPU
                            img_clean,  # Keep on GPU
                            threshold,
                            neighborhood_size,
                            accumulated_stats,
                            missing_mask=missing_mask_cache,
                            valid_ratio_threshold=valid_ratio_threshold if use_missing_mask else 0.0
                        )
                        
                        # Release GPU memory immediately (make sure it is fully released)
                        del y_pred, img_clean, img_lr
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                            # Force synchronization to ensure memory release
                            torch.cuda.synchronize()
                
                # Calculate FSS (correct implementation)
                fss = compute_fss_from_accumulated_stats_correct(accumulated_stats)
                fss_dict[percentile] = {
                    'threshold': threshold,
                    'fss': fss
                }
                
                # Release cumulative statistics
                del accumulated_stats
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            
            fss_percentile_results[neighborhood_size] = fss_dict
            
            # Release the intermediate variable of the window size
            del fss_dict
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        
        # Output results
        print("\n" + "="*80)
        if len(neighborhood_sizes) == 1:
            print(f"FSS results (percentile threshold, fixed window size ={neighborhood_sizes[0]}）:")
            print("="*80)
            print(f"{'Percentile':<12} {'Threshold (norm.)':<20} {'FSS':<10}")
            print("-"*80)
            for percentile in percentiles:
                threshold = fss_percentile_results[neighborhood_sizes[0]][percentile]['threshold']
                fss_val = fss_percentile_results[neighborhood_sizes[0]][percentile]['fss']
                print(f"{percentile:<12} {threshold:<20.6f} {fss_val:<10.4f}")
        else:
            print("FSS results (percentile threshold × neighborhood size):")
            print("="*80)
            print(f"{'Percentile':<12} {'Threshold (norm.)':<20}", end="")
            for size in neighborhood_sizes:
                print(f"{'Size '+str(size):<12}", end="")
            print()
            print("-"*80)
            
            for percentile in percentiles:
                print(f"{percentile:<12}", end="")
                threshold = fss_percentile_results[neighborhood_sizes[0]][percentile]['threshold']
                print(f"{threshold:<20.6f}", end="")
                for size in neighborhood_sizes:
                    if size in fss_percentile_results:
                        fss_val = fss_percentile_results[size][percentile]['fss']
                        print(f"{fss_val:<12.4f}", end="")
                    else:
                        print(f"{'N/A':<12}", end="")
                print()
        
        return fss_percentile_results
    
    # Calculate FSS (using fixed threshold)
    if denormalize:
        threshold_unit = "mm/h"
        print(f"\n⚠️ Denormalization enabled: predictions and ground truth will be converted from normalized space to mm/h before calculating FSS")
        print(f"Threshold unit: mm/h, Threshold value:{thresholds}")
    else:
        threshold_unit = "normalization"
    if soft_fss:
        print(f"\nCalculate Soft-FSS (sigmoid, T={temperature:.0f}，{threshold_unit}Space, calculated window size by window size, output immediately after completion)...")
    elif efss:
        print(f"\nCalculate eFSS (probabilistic ensemble FSS, N={ensemble_size}member,{threshold_unit}space)...")
        print(f"Method: Each member is first hard-thresholded, then averaged across members to obtain the [0,1] probability field, and then avg_pool")
        if ensemble_size <= 1:
            print(f"  ⚠️  ensemble_size={ensemble_size}eFSS degrades to standard hard FSS when")
    else:
        print(f"\nCalculate FSS (hard threshold,{threshold_unit}Space, calculated window size by window size, output immediately after completion)...")
    
    fss_results = {}
    
    # ========== Breakpoint resume: load existing breakpoint ==========
    completed_sizes = set()
    resume_batch_idx = 0
    resume_accumulated = None
    resume_size = None
    
    def _save_checkpoint(ckpt_path, fss_res, done_sizes, cur_size=None, cur_batch=0, cur_stats=None):
        """Save breakpoints to file"""
        ckpt_data = {
            'fss_results': fss_res,
            'completed_sizes': list(done_sizes),
            'current_size': cur_size,
            'current_batch_idx': cur_batch,
            'accumulated_stats': cur_stats,
        }
        tmp_path = str(ckpt_path) + '.tmp'
        torch.save(ckpt_data, tmp_path)
        os.replace(tmp_path, str(ckpt_path))
    
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        print(f"\n{'='*80}")
        print(f"🔄 Found breakpoint file:{resume_checkpoint}")
        ckpt = torch.load(resume_checkpoint, map_location='cpu', weights_only=False)
        fss_results = ckpt.get('fss_results', {})
        completed_sizes = set(ckpt.get('completed_sizes', []))
        resume_size = ckpt.get('current_size', None)
        resume_batch_idx = ckpt.get('current_batch_idx', 0)
        resume_accumulated = ckpt.get('accumulated_stats', None)
        
        print(f"Completed window size:{sorted(completed_sizes)}")
        if resume_size is not None:
            print(f"Restoring window size{resume_size}, from batch{resume_batch_idx}continue")
        print(f"{'='*80}\n")
        del ckpt
    elif resume_checkpoint:
        print(f"\nThe breakpoint file does not exist and will be calculated from the beginning. Breakpoints will be saved to:{resume_checkpoint}\n")
    
    # ========== Main calculation loop ==========
    # Calculated separately for each window size
    for neighborhood_size in neighborhood_sizes:
        # Skip completed window size
        if neighborhood_size in completed_sizes:
            print(f"\n{'='*80}")
            print(f"⏩ window size ={neighborhood_size}Completed in breakpoint, skipped")
            print(f"{'='*80}")
            continue
        
        print(f"\n{'='*80}")
        print(f"Calculate window size ={neighborhood_size}")
        print(f"{'='*80}")
        
        # Resume cumulative statistics for this window from breakpoint, or initialize from scratch
        if neighborhood_size == resume_size and resume_accumulated is not None:
            accumulated_stats_dict = resume_accumulated
            start_batch = resume_batch_idx
            print(f"Resume from breakpoint: skip before{start_batch}batch")
        else:
            accumulated_stats_dict = None
            start_batch = 0
        
        # Loop through the data set and calculate the FSS for all thresholds under this window size
        with torch.no_grad():
            for batch_idx, (img_clean, img_lr) in enumerate(
                tqdm(dataloader, desc=f"Handle window size{neighborhood_size}")
            ):
                # Skip processed batches
                if batch_idx < start_batch:
                    continue
                
                img_clean = img_clean.to(device)
                img_lr = img_lr.to(device)

                if efss:
                    # eFSS path: Return each member, first binarize and then average across members (no integrated mean at the pixel value level)
                    y_pred_members = predict_diffusion_edm_members(
                        model, img_lr, device,
                        num_steps=num_steps,
                        sigma_min=sigma_min,
                        sigma_max=sigma_max,
                        seed=inference_seed,
                        ensemble_size=ensemble_size,
                        cfg_scale=cfg_scale,
                        student_t_nu=student_t_nu,
                    )

                    if denormalize:
                        y_pred_members = denormalize_to_mmh(y_pred_members)
                        img_clean = denormalize_to_mmh(img_clean)

                    accumulated_stats_dict = calculate_fss_batch_accumulated_efss_correct(
                        y_pred_members,
                        img_clean,
                        thresholds,
                        [neighborhood_size],
                        accumulated_stats_dict,
                        missing_mask=missing_mask_cache,
                        valid_ratio_threshold=valid_ratio_threshold if use_missing_mask else 0.0,
                    )

                    del y_pred_members, img_clean, img_lr
                else:
                    # Original path: first integrate averaging at the pixel value level, and then binarize (hard/soft FSS)
                    if use_multi_sigma:
                        y_pred = predict_diffusion_multi_sigma(
                            model, img_lr, device, sigma_list, P_mean, P_std,
                            use_v_prediction, inference_seed,
                            ensemble_size=ensemble_size, sigma_max=sigma_max, num_steps=num_steps,
                            cfg_scale=cfg_scale, student_t_nu=student_t_nu,
                        )
                    else:
                        y_pred = predict_diffusion_single_sigma(
                            model, img_lr, device, inference_sigma, P_mean, P_std,
                            use_v_prediction, inference_seed,
                            ensemble_size=ensemble_size, sigma_max=sigma_max, num_steps=num_steps,
                            cfg_scale=cfg_scale, student_t_nu=student_t_nu,
                        )

                    if denormalize:
                        y_pred = denormalize_to_mmh(y_pred)
                        img_clean = denormalize_to_mmh(img_clean)

                    accumulated_stats_dict = calculate_fss_batch_accumulated_multiple_correct(
                        y_pred,
                        img_clean,
                        thresholds,
                        [neighborhood_size],
                        accumulated_stats_dict,
                        missing_mask=missing_mask_cache,
                        valid_ratio_threshold=valid_ratio_threshold if use_missing_mask else 0.0,
                        soft_fss=soft_fss,
                        temperature=temperature,
                    )

                    del y_pred, img_clean, img_lr
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                
                # Save breakpoints periodically
                if resume_checkpoint and (batch_idx + 1) % checkpoint_interval == 0:
                    _save_checkpoint(
                        resume_checkpoint, fss_results, completed_sizes,
                        cur_size=neighborhood_size,
                        cur_batch=batch_idx + 1,
                        cur_stats=accumulated_stats_dict,
                    )
                    tqdm.write(f"💾 Breakpoint saved (batch{batch_idx + 1})")
        
        # Calculate FSS for all thresholds under this window size
        fss_dict_for_size = {}
        for threshold in thresholds:
            key = (threshold, neighborhood_size)
            fss = compute_fss_from_accumulated_stats_correct(accumulated_stats_dict[key])
            fss_dict_for_size[threshold] = fss
            
            # Save to total results
            if threshold not in fss_results:
                fss_results[threshold] = {}
            fss_results[threshold][neighborhood_size] = fss
        
        # Mark this window size as completed
        completed_sizes.add(neighborhood_size)
        
        # Save breakpoints (window completion is an important checkpoint)
        if resume_checkpoint:
            _save_checkpoint(resume_checkpoint, fss_results, completed_sizes)
            print(f"💾 Window size{neighborhood_size}Done, breakpoint saved")
        
        # Immediately output results for that window size
        thresh_label = "Threshold (mm/h)" if denormalize else "Threshold (normalized)"
        fss_label = f"eFSS(N={ensemble_size})" if efss else "FSS"
        print(f"\nWindow size ={neighborhood_size}of{fss_label}result:")
        print("-"*80)
        print(f"{thresh_label:<25} {fss_label:<14}")
        print("-"*80)
        for threshold in thresholds:
            fss_val = fss_dict_for_size[threshold]
            if denormalize:
                print(f"{threshold:<25.3f} {fss_val:<10.4f}")
            else:
                print(f"{threshold:<25.6f} {fss_val:<10.4f}")
        print(f"{'='*80}\n")
        
        # Print GPU memory usage (if using CUDA)
        if torch.cuda.is_available() and device.type == 'cuda':
            current_memory = torch.cuda.memory_allocated(device) / 1024**3
            peak_memory = torch.cuda.max_memory_allocated(device) / 1024**3
            print(f"GPU memory usage:{current_memory:.2f}GB (peak:{peak_memory:.2f} GB)")
        
        # Releases cumulative statistics for this window size
        del accumulated_stats_dict, fss_dict_for_size
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    
    # All done, delete the breakpoint file
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        os.remove(resume_checkpoint)
        print(f"\n✅ All window size calculations completed and breakpoint files deleted:{resume_checkpoint}")
    
    # Final output summary table
    if efss:
        method_tag = f"Probabilistic ensemble eFSS (N={ensemble_size}）"
    elif soft_fss:
        method_tag = f"Soft threshold sigmoid(T={temperature:.0f})"
    else:
        method_tag = "hard threshold"
    space_tag = "mm/h" if denormalize else "normalized value"
    print("\n" + "="*100)
    print(f"Summary of FSS results ({method_tag}, threshold × neighborhood size, the threshold is{space_tag}）:")
    print("="*100)
    
    # Header
    thresh_header = f"{'Threshold (mm/h)':<20}" if denormalize else f"{'Threshold (norm.)':<20}"
    print(thresh_header, end="")
    for size in neighborhood_sizes:
        print(f"{'Size '+str(size):<12}", end="")
    print()
    print("-"*100)
    
    # Table content
    for threshold in thresholds:
        if denormalize:
            print(f"{threshold:<20.3f}", end="")
        else:
            print(f"{threshold:<20.6f}", end="")
        for size in neighborhood_sizes:
            if size in fss_results[threshold]:
                fss_val = fss_results[threshold][size]
                print(f"{fss_val:<12.4f}", end="")
            else:
                print(f"{'N/A':<12}", end="")
        print()
    
    return fss_results


def save_fss_results_npz(
    out_path: Path,
    fss_results: dict,
    thresholds: list,
    neighborhood_sizes: list,
    checkpoint: str = "",
) -> None:
    """Save the FSS results as .npz to facilitate subsequent drawing by matplotlib and others (matrix behavior thresholds, column neighborhood scales)."""
    nt, ns = len(thresholds), len(neighborhood_sizes)
    mat = np.full((nt, ns), np.nan, dtype=np.float64)
    for i, t in enumerate(thresholds):
        for j, s in enumerate(neighborhood_sizes):
            if t in fss_results and s in fss_results[t] and fss_results[t][s] is not None:
                mat[i, j] = float(fss_results[t][s])
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        str(out_path),
        thresholds=np.asarray(thresholds, dtype=np.float64),
        neighborhood_sizes=np.asarray(neighborhood_sizes, dtype=np.int32),
        fss=mat,
        checkpoint=np.array(checkpoint or ""),
    )
    print(f"\n✓ FSS matrix saved (.npz):{out_path}")


def main():
    parser = argparse.ArgumentParser(description='Calculate FSS value of Diffusion model (correct implementation - Roberts & Lean 2008)')
    
    # Required parameters
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Diffusion model checkpoint path (.pth file)')
    parser.add_argument('--data_dir', type=str, required=True,
                       help='data directory')
    parser.add_argument('--regression_checkpoint', type=str, default=None,
                       help='Regression network checkpoint path (if there is no regression_net in diffusion checkpoint)')
    
    # Model parameters (need to be consistent with training)
    parser.add_argument('--in_channels', type=int, default=54,
                       help='Enter the number of channels (default: 54)')
    parser.add_argument('--out_channels', type=int, default=1,
                       help='Number of output channels (default: 1)')
    parser.add_argument('--base_channels', type=int, default=48,
                       help='Number of base channels (default: 48)')
    parser.add_argument('--depth', type=int, default=3,
                       help='Network depth (default: 3)')
    parser.add_argument('--img_resolution', type=int, nargs=2, default=[1372, 1012],
                       help='High resolution image resolution [H, W] (default: [1372, 1012])')
    parser.add_argument('--lr_resolution', type=int, nargs=2, default=[50, 57],
                       help='Low-resolution image resolution [H, W] (default: [50, 57])')
    parser.add_argument('--hr_mean_conditioning', action='store_true',
                       help='Use high-resolution mean as condition')
    
    # Data parameters
    parser.add_argument('--split', type=str, default='valid',
                       choices=['train', 'valid', 'test'],
                       help='Which dataset to use for splitting (default: valid)')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='batch size (default: 4)')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loader worker processes (default: 4)')
    
    # FSS calculation parameters
    parser.add_argument('--thresholds', type=float, nargs='+',
                       default=[-0.982883, -0.961726, -0.923452, -0.891745],
                       help='List of thresholds (normalized values) calculated by FSS. Default: [-0.982883, -0.961726, -0.923452, -0.891745]')
    parser.add_argument('--neighborhood_sizes', type=int, nargs='+',
                       default=[21, 41, 61, 81, 101, 121],
                       help='List of neighborhood sizes calculated by FSS (must be odd). Default: [21, 41, 61, 81, 101, 121]')
    parser.add_argument('--comprehensive', action='store_true',
                       help='Calculate the full FSS (combinations of all thresholds × all neighborhood sizes)')
    parser.add_argument('--use_percentiles', action='store_true',
                       help='Use percentiles as thresholds (instead of fixed thresholds)')
    parser.add_argument('--percentiles', type=float, nargs='+',
                       default=[75, 90, 95, 99],
                       help='List of percentiles. Default: [75, 90, 95, 99]')
    parser.add_argument('--exclude_zeros_for_percentiles', action='store_true',
                       default=True,
                       help='Exclude "no precipitation" pixels when calculating percentile thresholds (default: True)')
    parser.add_argument('--no_exclude_zeros_for_percentiles', action='store_false',
                       dest='exclude_zeros_for_percentiles',
                       help='"No precipitation" pixels are not excluded when calculating percentile thresholds')
    parser.add_argument('--zero_threshold', type=float, default=-0.99,
                       help='Values ​​below this are considered "no precipitation" (default: -0.99)')
    
    # Soft threshold FSS parameters
    parser.add_argument('--soft_fss', action='store_true', default=False,
                       help='Use soft threshold (sigmoid) instead of hard threshold binarization (default off)')
    parser.add_argument('--temperature', type=float, default=20.0,
                       help='The sigmoid temperature parameter of the soft threshold. The larger the value, the closer it is to the hard threshold (default 20.0)')
    parser.add_argument('--denormalize', action='store_true', default=False,
                       help='The predicted and true values ​​were denormalized to mm/h before calculating FSS.'
                            'When enabled, the threshold should be passed in mm/h value (such as 0.375 1.5 3.0) instead of normalized value.'
                            'It is strongly recommended to enable it when soft_fss=True to ensure that the sigmoid temperature parameter is valid at mm/h scale.')
    parser.add_argument('--efss', action='store_true', default=False,
                       help='Enable probabilistic ensemble FSS (Schwartz et al. 2010).'
                            'Each ensemble member is first hard-thresholded individually, and then averaged across the member dimensions to obtain [0,1]'
                            'Probability field, then do avg_pool. It is recommended to cooperate with --ensemble_size>=8, which can significantly'
                            'Raise high threshold FSS. Mutually exclusive with --soft_fss.')
    parser.add_argument('--resume_checkpoint', type=str, default=None,
                       help='Breakpoint file path. It is automatically restored when it exists and automatically saved during calculation.'
                            'All windows are automatically deleted when completed. Supports resubmission for continued calculation after job timeout.')
    parser.add_argument('--checkpoint_interval', type=int, default=50,
                       help='How many batches to save breakpoints (default 50)')
    parser.add_argument('--output_npy', type=str, default=None,
                       help='If the path is specified, the FSS results will be saved as .npz (including thresholds, neighborhood_sizes, fss matrix) for easy drawing.')
    
    # Mask related parameters
    parser.add_argument('--use_missing_mask', action='store_true',
                       default=False,
                       help='Whether to use missing mask for missing-aware FSS calculations (default off)')
    parser.add_argument('--valid_ratio_threshold', type=float, default=0.5,
                       help='Effective window threshold: The proportion of effective pixels in the window must be >= this value to participate in the calculation (default 0.5)')
    
    # Diffusion inference parameters
    parser.add_argument('--P_mean', type=float, default=-2.0,
                       help='P_mean parameter during training (default: -2.0)')
    parser.add_argument('--P_std', type=float, default=1.0,
                       help='P_std parameter during training (default: 1.0)')
    parser.add_argument('--sigma_min', type=float, default=0.02,
                       help='sigma minimum value, consistent with training (default: 0.02)')
    parser.add_argument('--use_v_prediction', action='store_true', default=True,
                       help='Use v-prediction (default: True)')
    parser.add_argument('--use_epsilon_prediction', action='store_false',
                       dest='use_v_prediction',
                       help='Use epsilon-prediction (instead of v-prediction)')
    parser.add_argument('--inference_sigma', type=float, default=None,
                       help='The sigma value used during inference (None means using the median of the training distribution, default: None)')
    parser.add_argument('--use_multi_sigma', action='store_true',
                       help='Use multiple sigmas to average (more accurate but slower). Note: The predictions of multiple sigma will be averaged first, and then the FSS will be calculated.')
    parser.add_argument('--num_sigma_samples', type=int, default=5,
                       help='If use_multi_sigma=True, the number of sigma used (default: 5)')
    parser.add_argument('--inference_seed', type=int, default=None,
                       help='Random seed (None means random every time, default: None)')
    parser.add_argument('--ensemble_size', type=int, default=1,
                       help='Average number of members to integrate (default: 1=no integration).'
                            'Running multiple EDM samples for each sample and averaging them can significantly improve FSS. Recommended: 8~16')
    parser.add_argument('--sigma_max', type=float, default=80.0,
                       help='sigma_max during inference (default: 80.0).'
                            'Lower this value to reduce sampling randomness. Recommended: 1.0~5.0')
    parser.add_argument('--num_steps', type=int, default=32,
                       help='Number of EDM sampling steps (default: 32)')
    parser.add_argument('--cfg_scale', type=float, default=1.0,
                       help='CFG guidance scale (1.0=no guidance, >1 amplifies condition)')
    parser.add_argument('--student_t_nu', type=float, default=None,
                       help='Student-t degrees of freedom for t-EDM sampling. '
                            'If not set, auto-read from checkpoint (fallback: 0=Gaussian)')
    
    # equipment
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Use device (default: cuda)')
    
    args = parser.parse_args()

    # eFSS and soft_fss are mutually exclusive
    if args.efss and args.soft_fss:
        parser.error("--efss and --soft_fss are mutually exclusive and cannot be enabled at the same time.")

    # Convert resolution parameters
    args.img_resolution = tuple(args.img_resolution)
    args.lr_resolution = tuple(args.lr_resolution)
    
    # Set up device
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("Warning: CUDA is not available, using CPU")
        device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    
    # Auto-detect student_t_nu from checkpoint if not specified on CLI
    if args.student_t_nu is None:
        ckpt_tmp = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
        args.student_t_nu = float(ckpt_tmp.get('student_t_nu', 0.0))
        del ckpt_tmp
    
    print("="*80)
    print("Diffusion model FSS calculation script (correct implementation - Roberts & Lean 2008)")
    print("="*80)
    print("Key fixes:")
    print("1. MSE_ref = E[M²] + E[O²] (excluding cross terms -2E[M]E[O])")
    print("2. Use padding=n//2 (consistent with the paper, maintain the output size H×W, fill the outer part of the boundary window with 0)")
    print("="*80)
    print(f"Checkpoint: {args.checkpoint}")
    if args.regression_checkpoint:
        print(f"Return network Checkpoint:{args.regression_checkpoint}")
    print(f"Data directory:{args.data_dir}")
    print(f"Dataset split:{args.split}")
    if args.use_percentiles:
        print(f"Use percentile threshold:{args.percentiles}")
        print(f"Exclude pixels without precipitation:{args.exclude_zeros_for_percentiles}")
        if args.exclude_zeros_for_percentiles:
            print(f"No precipitation threshold: <={args.zero_threshold}")
    else:
        print(f"Fixed threshold:{args.thresholds}")
    print(f"Neighborhood size:{args.neighborhood_sizes}")
    print(f"equipment:{device}")
    print(f"Missing-aware FSS: {'enabled' if args.use_missing_mask else 'disabled'}")
    if args.use_missing_mask:
        print(f"Valid window threshold:{args.valid_ratio_threshold}")
    print(f"Soft threshold FSS:{'enabled（temperature={:.1f})'.format(args.temperature) if args.soft_fss else 'disable (hard threshold)'}")
    if args.efss:
        print(f"eFSS (Probabilistic Ensemble FSS): Enabled (N={args.ensemble_size}）")
    else:
        print(f"eFSS (Probabilistic Ensemble FSS): Disabled")
    if args.denormalize:
        print(f"Denormalization: enabled (predictions and ground truth values ​​will be converted to mm/h space before FSS is calculated)")
        print(f"Threshold unit: mm/h")
    else:
        print(f"Denormalization: disabled (calculates FSS in normalized space)")
    print(f"Diffusion inference parameters:")
    print(f"  P_mean: {args.P_mean}, P_std: {args.P_std}")
    print(f"use{'v-prediction' if args.use_v_prediction else 'epsilon-prediction'}")
    if args.use_multi_sigma:
        print(f"Use multiple sigmas to average ({args.num_sigma_samples}indivual)")
    else:
        print(f"Use a single sigma:{args.inference_sigma if args.inference_sigma is not None else 'training-distribution median'}")
    if args.inference_seed is not None:
        print(f"Random seed:{args.inference_seed}")
    print(f"  sigma_max: {args.sigma_max}")
    print(f"  num_steps: {args.num_steps}")
    if args.ensemble_size > 1:
        print(f"Ensemble average:{args.ensemble_size}members")
    else:
        print(f"Ensemble Averaging: Not enabled (single sampling)")
    if args.cfg_scale != 1.0:
        print(f"  CFG guidance scale: {args.cfg_scale}")
    if args.student_t_nu > 0:
        print(f"  t-EDM sampling: ν={args.student_t_nu}")
    else:
        print(f"  Standard Gaussian sampling")
    print("="*80)
    print()
    
    # Load Missing Mask (if enabled) - only loads it once and caches it to avoid repeated loading
    missing_mask_cache = None
    if args.use_missing_mask:
        script_dir = Path(__file__).parent
        mask_path = script_dir.parent / "evaluation_mask" / "nimrod_missing_mask.npy"
        if mask_path.exists():
            missing_mask_loaded = np.load(mask_path)
            print(f"Nimrod Missing Mask loaded successfully, shape:{missing_mask_loaded.shape}")
            print(f"Missing area ratio:{missing_mask_loaded.mean():.2%}")
            missing_mask_cache = torch.from_numpy(missing_mask_loaded).unsqueeze(0).to(device)
            print(f"Missing mask has been pre-converted to tensor and cached to{device}(shape:{missing_mask_cache.shape}）")
            print(f"✅ Mask is only loaded once, all subsequent FSS calculations will reuse this cache")
            # Release raw data on CPU
            del missing_mask_loaded
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print(f"Error: missing-aware FSS enabled but mask file not found:{mask_path}")
            print("Please run evaluation_mask/create_nimrod_mask.py first to generate the mask file")
            return
    else:
        print("Skip Missing Mask loading (missing-aware FSS is not enabled)")
    
    # Load dataset
    print("Loading dataset...")
    dataset = CorrDiffDataset(args.data_dir, split=args.split)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    print(f"Dataset size:{len(dataset)}samples")
    print()
    
    # Load model
    print("Load model...")
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file does not exist:{checkpoint_path}")
    
    model = load_diffusion_model(checkpoint_path, device, args)
    print()
    
    # Calculate FSS (correct implementation)
    fss_results = calculate_fss_on_dataset_diffusion(
        model,
        dataloader,
        device,
        thresholds=args.thresholds,
        neighborhood_sizes=args.neighborhood_sizes,
        comprehensive=args.comprehensive,
        use_percentiles=args.use_percentiles,
        percentiles=args.percentiles,
        exclude_zeros_for_percentiles=args.exclude_zeros_for_percentiles,
        zero_threshold=args.zero_threshold,
        use_missing_mask=args.use_missing_mask,
        valid_ratio_threshold=args.valid_ratio_threshold if args.use_missing_mask else 0.0,
        missing_mask_cache=missing_mask_cache,
        P_mean=args.P_mean,
        P_std=args.P_std,
        sigma_min=args.sigma_min,
        use_v_prediction=args.use_v_prediction,
        inference_sigma=args.inference_sigma,
        use_multi_sigma=args.use_multi_sigma,
        num_sigma_samples=args.num_sigma_samples,
        inference_seed=args.inference_seed,
        ensemble_size=args.ensemble_size,
        sigma_max=args.sigma_max,
        num_steps=args.num_steps,
        cfg_scale=args.cfg_scale,
        student_t_nu=args.student_t_nu,
        soft_fss=args.soft_fss,
        temperature=args.temperature,
        denormalize=args.denormalize,
        efss=args.efss,
        resume_checkpoint=args.resume_checkpoint,
        checkpoint_interval=args.checkpoint_interval,
    )
    
    if args.output_npy:
        outp = Path(args.output_npy)
        if outp.suffix.lower() not in ('.npz', '.np'):
            outp = outp.with_suffix('.npz')
        save_fss_results_npz(
            outp, fss_results, list(args.thresholds), list(args.neighborhood_sizes), str(args.checkpoint)
        )
    
    print("\n" + "="*80)
    print("FSS calculation completed!")
    print("="*80)


if __name__ == "__main__":
    main()

