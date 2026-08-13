"""Shared model checkpoint loaders for evaluation scripts."""
from __future__ import annotations

import torch

from lightweight_corrdiff import LightweightCorrDiff


def _remap_bn_to_norm(state_dict):
    new_sd = {}
    for k, v in state_dict.items():
        new_sd[k.replace(".bn1.", ".norm1.").replace(".bn2.", ".norm2.")] = v
    return new_sd


def load_regression_model(checkpoint_path, device, args):
    """Load RainUNet++ / regression stage of LightweightCorrDiff."""
    model = LightweightCorrDiff(
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        base_channels=args.base_channels,
        depth=args.depth,
        img_resolution=args.img_resolution,
        lr_resolution=args.lr_resolution,
        hr_mean_conditioning=getattr(args, "hr_mean_conditioning", False),
    ).to(device)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
    elif "regression_net" in ckpt:
        sd = ckpt["regression_net"]
    else:
        sd = ckpt
    model.regression_net.load_state_dict(_remap_bn_to_norm(sd))
    print(f"Regression model loaded: {checkpoint_path}")
    model.eval()
    return model
