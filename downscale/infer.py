"""Load checkpoints and run EDM sampling."""
from __future__ import annotations

import torch

from downscale.models import ResidualEDM, sample_edm

SQRT_MIN = 0.0
SQRT_MAX = 181.01657104492188


def to_mmh(x: torch.Tensor) -> torch.Tensor:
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
    model = ResidualEDM(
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
    model = ResidualEDM(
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
        model:         ResidualEDM (v2, with EDMPrecond diffusion_net)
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
            residual_hat = sample_edm(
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
                r = sample_edm(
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
            r = sample_edm(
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


