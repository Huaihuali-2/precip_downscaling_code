"""FSS (Fraction Skill Score) correctly implemented
Implemented strictly according to the formula of Roberts & Lean (2008) paper

Paper: "Scale-Selective Verification of Rainfall Accumulations from
       High-Resolution Forecasts of Convective Events"
       Monthly Weather Review, Volume 136, January 2008

Key formulas (formulas 5, 6, 7 in the paper):
    FSS = 1 - FBS / FBS_ref
    
    FBS = (1/N) * Σ(M_j - O_j)²
    
    FBS_ref = (1/N) * [Σ(M_j²) + Σ(O_j²)]
            = E[M²] + E[O²]
    
    Among them:
    - M_j: Predicted fraction of the j-th grid point (the proportion exceeding the threshold in the neighborhood)
    - O_j: Observation fraction of the jth grid point
    - N: Total number of grid points

Things to note:
    1. MSE_ref = E[M²] + E[O²], excluding cross terms -2E[M]E[O]
    2. Use padding=n//2, keep the output size as H×W, and fill the outer part of the boundary window with 0 ("Outside points are assigned values of 0" in the paper)
    3. Neighborhood size must be odd (assertion check added)
    4. Threshold comparison uses >= (conforms to the semantics of "exceeding the threshold")
    5. Numerical stability: use eps=1e-12 to avoid division by zero"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional, Union


def calculate_fss_correct(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
    neighborhood_size: int = 1,
) -> float:
    """Calculate FSS (Fraction Skill Score) - implemented strictly according to Roberts & Lean (2008) paper
    
    Args:
        pred: predicted value (B, C, H, W) or (B, H, W)
        target: true value (B, C, H, W) or (B, H, W)
        threshold: binarization threshold
        neighborhood_size: neighborhood size (must be an odd number, such as 1, 3, 5, 9, 15, etc.)
    
    Returns:
        fss: FSS value (between 0 and 1)
    
    Formula:
        FSS = 1 - MSE/MSE_ref
        MSE = E[(M - O)²]
        MSE_ref = E[M²] + E[O²] (note: cross terms are not included)
    
    Note:
        - Use padding=n//2 to keep output size H×W
        - The out-of-domain part of the boundary window is automatically filled with 0 to participate in the calculation"""
    # Make sure the input is a 4D tensor (B, C, H, W)
    if pred.dim() not in [3, 4]:
        raise ValueError(f"pred must be 3D or 4D, got {pred.dim()}D")
    if target.dim() not in [3, 4]:
        raise ValueError(f"target must be 3D or 4D, got {target.dim()}D")
    
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
    if target.dim() == 3:
        target = target.unsqueeze(1)
    
    # Force kernel_size to be an odd number (to ensure the correctness of padding=n//2)
    assert neighborhood_size % 2 == 1, f"neighborhood_size must be odd (1, 3, 5, ...), got {neighborhood_size}"
    
    # Binarization: 1 if the threshold is exceeded, 0 otherwise (use >= to comply with the semantics of "exceeding the threshold")
    pred_binary = (pred >= threshold).float()
    target_binary = (target >= threshold).float()
    
    # Calculate neighborhood fraction (fraction)
    # Use average pooling to quickly calculate scores within a neighborhood
    kernel_size = neighborhood_size
    
    # Key correction 1: Use padding=n//2, consistent with the paper
    # In the paper: "Points outside the domain are assigned a value of 0". When the boundary window extends outside the domain, the part outside the domain is calculated as 0.
    # Use padding=n//2 to keep the output size as H×W, while the outside part is automatically filled with 0
    padding = kernel_size // 2
    
    # Calculate the score within each pixel's neighborhood (the proportion exceeding a threshold)
    pred_fraction = F.avg_pool2d(
        pred_binary, 
        kernel_size=kernel_size, 
        stride=1, 
        padding=padding
    )
    target_fraction = F.avg_pool2d(
        target_binary, 
        kernel_size=kernel_size, 
        stride=1, 
        padding=padding
    )
    
    # flatten all pixels
    pred_flat = pred_fraction.flatten()
    target_flat = target_fraction.flatten()
    
    # Calculate MSE (Equation 6)
    # MSE = (1/N) * Σ(M_j - O_j)²
    mse = torch.mean((pred_flat - target_flat) ** 2)
    
    # Key Correction 2: Calculate MSE_ref (Equation 7)
    # MSE_ref = E[M²] + E[O²]
    # Note: Cross terms are not included -2E[M]E[O]
    mean_pred_sq = torch.mean(pred_flat ** 2)
    mean_target_sq = torch.mean(target_flat ** 2)
    
    # Correct formula (without cross terms)
    mse_ref = mean_pred_sq + mean_target_sq
    
    # Numerical stability: add small epsilon to avoid division by zero (avoid NaN)
    eps = 1e-12
    fss = 1.0 - mse / (mse_ref + eps)
    
    # Ensure FSS is within reasonable limits
    fss = torch.clamp(fss, 0.0, 1.0)
    
    return fss.item()


def calculate_fss_multiple_thresholds_correct(
    pred: torch.Tensor,
    target: torch.Tensor,
    thresholds: List[float],
    neighborhood_size: int = 1,
) -> dict:
    """Calculate FSS at multiple thresholds (correct implementation)
    
    Args:
        pred: predicted value (B, C, H, W) or (B, H, W)
        target: true value (B, C, H, W) or (B, H, W)
        thresholds: threshold list
        neighborhood_size: neighborhood size
    
    Returns:
        fss_dict: dictionary, the key is the threshold, the value is FSS"""
    fss_dict = {}
    for threshold in thresholds:
        fss = calculate_fss_correct(pred, target, threshold, neighborhood_size)
        fss_dict[threshold] = fss
    return fss_dict


def calculate_fss_multiple_scales_correct(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
    neighborhood_sizes: List[int],
) -> dict:
    """Calculate FSS at multiple neighborhood sizes (correct implementation)
    
    Args:
        pred: predicted value (B, C, H, W) or (B, H, W)
        target: true value (B, C, H, W) or (B, H, W)
        threshold: binarization threshold
        neighborhood_sizes: list of neighborhood sizes (must be an odd number)
    
    Returns:
        fss_dict: dictionary, the key is the neighborhood size, the value is FSS"""
    fss_dict = {}
    for size in neighborhood_sizes:
        # Check whether it is an odd number, and report an error if not (no automatic correction to avoid hidden errors)
        assert size % 2 == 1, f"neighborhood_size must be odd (1, 3, 5, ...), got {size}"
        fss = calculate_fss_correct(pred, target, threshold, size)
        fss_dict[size] = fss
    return fss_dict


def calculate_fss_batch_accumulated_correct(
    pred: torch.Tensor,
    target: torch.Tensor,
    threshold: float,
    neighborhood_size: int = 1,
    accumulated_stats: Optional[dict] = None,
    missing_mask: Optional[torch.Tensor] = None,
    valid_ratio_threshold: float = 0.0,
) -> dict:
    """Compute FSS in batches, cumulative statistics (used to avoid memory overflow) - correct implementation
    
    Args:
        pred: predicted value (B, C, H, W) or (B, H, W)
        target: true value (B, C, H, W) or (B, H, W)
        threshold: binarization threshold
        neighborhood_size: neighborhood size
        accumulated_stats: Dictionary of accumulated statistics, initialized if None
        missing_mask: Missing mask (B, H, W) or (H, W), True indicates the missing area, False indicates the valid area
        valid_ratio_threshold: valid window threshold, the proportion of valid pixels in the window must be >= this value to participate in the calculation (default 0.0, that is, no mask is used)
    
    Returns:
        stats: dictionary containing cumulative statistics"""
    # Make sure the input is a 4D tensor
    if pred.dim() not in [3, 4]:
        raise ValueError(f"pred must be 3D or 4D, got {pred.dim()}D")
    if target.dim() not in [3, 4]:
        raise ValueError(f"target must be 3D or 4D, got {target.dim()}D")
    
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
    if target.dim() == 3:
        target = target.unsqueeze(1)
    
    # Force kernel_size to be an odd number
    assert neighborhood_size % 2 == 1, f"neighborhood_size must be odd (1, 3, 5, ...), got {neighborhood_size}"
    
    # Handling missing_mask
    use_mask = missing_mask is not None and valid_ratio_threshold > 0.0
    if use_mask:
        # Make sure the mask is a 3D tensor (B, H, W)
        if missing_mask.dim() == 2:
            missing_mask = missing_mask.unsqueeze(0)
        # Make sure the mask is on the correct device (only convert if the device is different)
        if missing_mask.device != pred.device:
            missing_mask = missing_mask.to(pred.device)
        
        # Ensure that the mask shape matches the pred/target space dimensions
        target_H, target_W = pred.shape[2], pred.shape[3]
        mask_H, mask_W = missing_mask.shape[1], missing_mask.shape[2]
        if mask_H != target_H or mask_W != target_W:
            # Shapes do not match, crop to smallest common size
            min_H = min(mask_H, target_H)
            min_W = min(mask_W, target_W)
            missing_mask = missing_mask[:, :min_H, :min_W]
            # Need to crop pred and target at the same time
            pred = pred[:, :, :min_H, :min_W]
            target = target[:, :, :min_H, :min_W]
        
        # Make sure the mask matches the batch size of pred/target (via broadcast)
        # Instead of using repeat, use PyTorch’s broadcast mechanism in subsequent calculations.
        # Convert to bool type: True=missing, False=valid
        valid_mask = ~missing_mask.bool()  # valid_mask: True=valid, False=missing
    
    # Hard threshold binarization (use >= to comply with "over threshold" semantics)
    pred_binary = (pred >= threshold).float()
    target_binary = (target >= threshold).float()
    
    # Calculate neighborhood score
    kernel_size = neighborhood_size
    padding = kernel_size // 2  # Key fix: use padding=n//2, keep the output size and pad with 0 outside the area
    
    pred_fraction = F.avg_pool2d(
        pred_binary, 
        kernel_size=kernel_size, 
        stride=1, 
        padding=padding
    )
    target_fraction = F.avg_pool2d(
        target_binary, 
        kernel_size=kernel_size, 
        stride=1, 
        padding=padding
    )
    
    # If you use mask, you need to calculate the effective pixel ratio of each window and filter out windows with insufficient effective pixel ratio.
    if use_mask:
        # Calculate the effective pixel ratio of each window
        # The valid_mask shape may be (1, H, W) and needs to be broadcast to (B, H, W)
        valid_mask_float = valid_mask.float()  # (1, H, W) or (B, H, W)
        valid_ratio = F.avg_pool2d(
            valid_mask_float.unsqueeze(1),  # (1, 1, H, W) or (B, 1, H, W)
            kernel_size=kernel_size,
            stride=1,
            padding=padding
        ).squeeze(1)  # (1, H, W) or (B, H, W)
        
        # Create a valid window mask: valid pixel ratio >= valid_ratio_threshold
        valid_window_mask = (valid_ratio >= valid_ratio_threshold)  # (1, H, W) or (B, H, W)
        
        # Broadcast to batch dimension (if needed)
        if valid_window_mask.shape[0] == 1 and pred_fraction.shape[0] > 1:
            valid_window_mask = valid_window_mask.expand(pred_fraction.shape[0], -1, -1)
        
        # Apply mask: keep only pixels of the valid window
        pred_fraction = pred_fraction * valid_window_mask.unsqueeze(1).float()
        target_fraction = target_fraction * valid_window_mask.unsqueeze(1).float()
    
    # flatten
    pred_flat = pred_fraction.flatten()
    target_flat = target_fraction.flatten()
    
    # If mask is used, only the pixels of the valid window are counted.
    valid_window_flat = None
    if use_mask:
        valid_window_flat = valid_window_mask.flatten()
        pred_flat = pred_flat[valid_window_flat]
        target_flat = target_flat[valid_window_flat]
    
    # Calculate statistics
    diff = None
    if len(pred_flat) > 0:
        diff = pred_flat - target_flat
        sum_squared_diff = (diff ** 2).sum().item()
        sum_pred_squared = (pred_flat ** 2).sum().item()
        sum_target_squared = (target_flat ** 2).sum().item()
        count = pred_flat.numel()
    else:
        sum_squared_diff = 0.0
        sum_pred_squared = 0.0
        sum_target_squared = 0.0
        count = 0
    
    # Release all intermediate variables (unified at the end to avoid memory accumulation)
    del pred_flat, target_flat, pred_fraction, target_fraction, pred_binary, target_binary
    if diff is not None:
        del diff
    if use_mask:
        del valid_window_mask, valid_ratio, valid_mask_float, valid_mask
        if valid_window_flat is not None:
            del valid_window_flat
    
    # accumulation or initialization
    if accumulated_stats is None:
        accumulated_stats = {
            'sum_squared_diff': 0.0,
            'sum_pred_squared': 0.0,
            'sum_target_squared': 0.0,
            'count': 0
        }
    
    accumulated_stats['sum_squared_diff'] += sum_squared_diff
    accumulated_stats['sum_pred_squared'] += sum_pred_squared
    accumulated_stats['sum_target_squared'] += sum_target_squared
    accumulated_stats['count'] += count
    
    return accumulated_stats


def calculate_fss_batch_accumulated_multiple_correct(
    pred: torch.Tensor,
    target: torch.Tensor,
    thresholds: List[float],
    neighborhood_sizes: List[int],
    accumulated_stats_dict: Optional[dict] = None,
    missing_mask: Optional[torch.Tensor] = None,
    valid_ratio_threshold: float = 0.0,
    soft_fss: bool = False,
    temperature: float = 20.0,
) -> dict:
    """Compute FSS for multiple thresholds and multiple window sizes in batches (compute all combinations in one pass) - correctly implemented
    
    Args:
        pred: predicted value (B, C, H, W) or (B, H, W)
        target: true value (B, C, H, W) or (B, H, W)
        thresholds: threshold list
        neighborhood_sizes: list of neighborhood sizes
        accumulated_stats_dict: Dictionary of accumulated statistics, the key is (threshold, size) tuple
        missing_mask: Missing mask (B, H, W) or (H, W), True indicates the missing area, False indicates the valid area
        valid_ratio_threshold: valid window threshold, the proportion of valid pixels in the window must be >= this value to participate in the calculation (default 0.0, that is, no mask is used)
        soft_fss: Whether to use soft threshold (sigmoid) instead of hard threshold binarization (default False)
        temperature: sigmoid temperature parameter of the soft threshold. The larger the value, the closer it is to the hard threshold (default 20.0)
    
    Returns:
        accumulated_stats_dict: Contains the accumulated statistics of all (threshold, size) combinations"""
    # Make sure the input is a 4D tensor
    if pred.dim() not in [3, 4]:
        raise ValueError(f"pred must be 3D or 4D, got {pred.dim()}D")
    if target.dim() not in [3, 4]:
        raise ValueError(f"target must be 3D or 4D, got {target.dim()}D")
    
    if pred.dim() == 3:
        pred = pred.unsqueeze(1)
    if target.dim() == 3:
        target = target.unsqueeze(1)
    
    # Check that all neighborhood_sizes are odd
    for size in neighborhood_sizes:
        assert size % 2 == 1, f"neighborhood_size must be odd (1, 3, 5, ...), got {size}"
    
    # Handling missing_mask
    use_mask = missing_mask is not None and valid_ratio_threshold > 0.0
    if use_mask:
        # Make sure the mask is a 3D tensor (B, H, W)
        if missing_mask.dim() == 2:
            missing_mask = missing_mask.unsqueeze(0)
        # Make sure the mask is on the correct device (only convert if the device is different)
        if missing_mask.device != pred.device:
            missing_mask = missing_mask.to(pred.device)
        
        # Ensure that the mask shape matches the pred/target space dimensions
        target_H, target_W = pred.shape[2], pred.shape[3]
        mask_H, mask_W = missing_mask.shape[1], missing_mask.shape[2]
        if mask_H != target_H or mask_W != target_W:
            # Shapes do not match, crop to smallest common size
            min_H = min(mask_H, target_H)
            min_W = min(mask_W, target_W)
            missing_mask = missing_mask[:, :min_H, :min_W]
            # Need to crop pred and target at the same time
            pred = pred[:, :, :min_H, :min_W]
            target = target[:, :, :min_H, :min_W]
        
        # Convert to bool type: True=missing, False=valid
        # Do not repeat here, but use broadcasting in subsequent calculations
        valid_mask = ~missing_mask.bool()  # valid_mask: True=valid, False=missing
    
    # Initialize cumulative statistics dictionary
    if accumulated_stats_dict is None:
        accumulated_stats_dict = {}
        for threshold in thresholds:
            for size in neighborhood_sizes:
                key = (threshold, size)
                accumulated_stats_dict[key] = {
                    'sum_squared_diff': 0.0,
                    'sum_pred_squared': 0.0,
                    'sum_target_squared': 0.0,
                    'count': 0
                }
    
    # [Performance Optimization] Precalculate valid_window_mask corresponding to each window size
    # valid_ratio only depends on neighborhood_size (independent of threshold),
    # Calculate ahead of time to avoid repeated calculations within the threshold loop
    valid_window_masks = {}
    if use_mask:
        valid_mask_float = valid_mask.float()  # (1, H, W) or (B, H, W)
        for neighborhood_size in neighborhood_sizes:
            kernel_size = neighborhood_size
            padding = kernel_size // 2
            valid_ratio = F.avg_pool2d(
                valid_mask_float.unsqueeze(1),  # (1, 1, H, W) or (B, 1, H, W)
                kernel_size=kernel_size,
                stride=1,
                padding=padding
            ).squeeze(1)  # (1, H, W) or (B, H, W)
            vw_mask = (valid_ratio >= valid_ratio_threshold)  # (1, H, W) or (B, H, W)
            # Broadcast to batch dimension (if needed)
            if vw_mask.shape[0] == 1 and pred.shape[0] > 1:
                vw_mask = vw_mask.expand(pred.shape[0], -1, -1)
            valid_window_masks[neighborhood_size] = vw_mask
            del valid_ratio
        del valid_mask_float
    
    # Compute statistics for each threshold and window size combination
    for threshold in thresholds:
        if soft_fss:
            pred_binary = torch.sigmoid(temperature * (pred - threshold))
            target_binary = torch.sigmoid(temperature * (target - threshold))
        else:
            pred_binary = (pred >= threshold).float()
            target_binary = (target >= threshold).float()
        
        for neighborhood_size in neighborhood_sizes:
            key = (threshold, neighborhood_size)
            accumulated_stats = accumulated_stats_dict[key]
            
            # Calculate neighborhood score
            kernel_size = neighborhood_size
            padding = kernel_size // 2  # Key fix: use padding=n//2, keep the output size and pad with 0 outside the area
            
            pred_fraction = F.avg_pool2d(
                pred_binary, 
                kernel_size=kernel_size, 
                stride=1, 
                padding=padding
            )
            target_fraction = F.avg_pool2d(
                target_binary, 
                kernel_size=kernel_size, 
                stride=1, 
                padding=padding
            )
            
            # flatten
            pred_flat = pred_fraction.flatten()
            target_flat = target_fraction.flatten()
            
            # If mask is used, only the pixels of the valid window are counted (using the precomputed mask)
            valid_window_flat = None
            if use_mask:
                valid_window_flat = valid_window_masks[neighborhood_size].flatten()
                pred_flat = pred_flat[valid_window_flat]
                target_flat = target_flat[valid_window_flat]
            
            # Calculate statistics
            if len(pred_flat) > 0:
                diff = pred_flat - target_flat
                accumulated_stats['sum_squared_diff'] += (diff ** 2).sum().item()
                accumulated_stats['sum_pred_squared'] += (pred_flat ** 2).sum().item()
                accumulated_stats['sum_target_squared'] += (target_flat ** 2).sum().item()
                accumulated_stats['count'] += pred_flat.numel()
                # Release intermediate variables (in a loop, to avoid accumulation)
                del diff
            # Release the flattened tensor and fraction (in a loop to avoid accumulation)
            del pred_flat, target_flat, pred_fraction, target_fraction
            if valid_window_flat is not None:
                del valid_window_flat
        
        # After completing all window sizes, release the binarized tensor of the current threshold
        del pred_binary, target_binary
    
    # Release mask related variables (if used)
    if use_mask:
        del valid_mask, valid_window_masks
    
    return accumulated_stats_dict


def calculate_fss_batch_accumulated_efss_correct(
    pred_members: torch.Tensor,
    target: torch.Tensor,
    thresholds: List[float],
    neighborhood_sizes: List[int],
    accumulated_stats_dict: Optional[dict] = None,
    missing_mask: Optional[torch.Tensor] = None,
    valid_ratio_threshold: float = 0.0,
) -> dict:
    """Probabilistic/Ensemble FSS (eFSS) — Schwartz et al. (2010, 2014).

    Difference from calculate_fss_batch_accumulated_multiple_correct:
        - Accepts ensemble member tensors (N, B, C, H, W) instead of single deterministic forecasts.
        - Perform hard threshold binarization on each member first, and then average the member dimensions to obtain the [0,1] of each pixel.
          "Probability of precipitation exceeding threshold" field, then do avg_pool on this probability field to get fraction, and then press
          Ground-truth comparison of standard Roberts & Lean (2008) FSS formulations and hard binarizations.
        - When N=1, this function strictly degenerates into standard hard FSS (similar to
          calculate_fss_batch_accumulated_multiple_correct equivalent).

    Mathematics:
        prob_pred(x) = (1/N) * Σ_i 1{X_i(x) ≥ T} (B, C, H, W)
        target_bin(x) = 1{Y(x) ≥ T} (B, C, H, W)
        pred_fraction = avg_pool(prob_pred, n)
        target_fraction = avg_pool(target_bin, n)
        FSS = 1 - E[(pred_fraction - target_fraction)²] / (E[pred²] + E[tgt²])

    Args:
        pred_members: ensemble member prediction, (N, B, C, H, W) or (N, B, H, W)
        target: true value, (B, C, H, W) or (B, H, W)
        thresholds: threshold list (in the same physical space as pred_members/target, such as mm/h
                       Or normalized space, guaranteed to be consistent by the caller)
        neighborhood_sizes: list of neighborhood sizes (must be an odd number)
        accumulated_stats_dict: Optional accumulation dictionary with keys (threshold, size); automatically initialized when None
        missing_mask: Missing mask, (H, W) or (B, H, W), True=missing
        valid_ratio_threshold: Valid pixel ratio threshold in the window (mask is enabled only when >0)

    Returns:
        accumulated_stats_dict: Same as before"""
    # Shape normalization
    if pred_members.dim() == 4:
        pred_members = pred_members.unsqueeze(2)  # (N, B, 1, H, W)
    elif pred_members.dim() != 5:
        raise ValueError(f"pred_members must be 4D or 5D, got {pred_members.dim()}D")

    if target.dim() == 3:
        target = target.unsqueeze(1)
    elif target.dim() != 4:
        raise ValueError(f"target must be 3D or 4D, got {target.dim()}D")

    N, B, C, H, W = pred_members.shape

    for size in neighborhood_sizes:
        assert size % 2 == 1, f"neighborhood_size must be odd (1, 3, 5, ...), got {size}"

    # Handle missing_mask
    use_mask = missing_mask is not None and valid_ratio_threshold > 0.0
    if use_mask:
        if missing_mask.dim() == 2:
            missing_mask = missing_mask.unsqueeze(0)
        if missing_mask.device != pred_members.device:
            missing_mask = missing_mask.to(pred_members.device)

        mask_H, mask_W = missing_mask.shape[1], missing_mask.shape[2]
        if mask_H != H or mask_W != W:
            min_H = min(mask_H, H)
            min_W = min(mask_W, W)
            missing_mask = missing_mask[:, :min_H, :min_W]
            pred_members = pred_members[:, :, :, :min_H, :min_W]
            target = target[:, :, :min_H, :min_W]
            H, W = min_H, min_W

        valid_mask = ~missing_mask.bool()  # True = valid

    # Initialize cumulative dictionary
    if accumulated_stats_dict is None:
        accumulated_stats_dict = {}
        for t in thresholds:
            for s in neighborhood_sizes:
                accumulated_stats_dict[(t, s)] = {
                    'sum_squared_diff': 0.0,
                    'sum_pred_squared': 0.0,
                    'sum_target_squared': 0.0,
                    'count': 0,
                }

    # Precalculate valid_window_mask corresponding to each window size (independent of threshold, calculated in advance)
    valid_window_masks = {}
    if use_mask:
        valid_mask_float = valid_mask.float()
        for n in neighborhood_sizes:
            pad = n // 2
            valid_ratio = F.avg_pool2d(
                valid_mask_float.unsqueeze(1),
                kernel_size=n, stride=1, padding=pad,
            ).squeeze(1)
            vw_mask = (valid_ratio >= valid_ratio_threshold)
            if vw_mask.shape[0] == 1 and B > 1:
                vw_mask = vw_mask.expand(B, -1, -1)
            valid_window_masks[n] = vw_mask
            del valid_ratio
        del valid_mask_float

    # main calculation loop
    for threshold in thresholds:
        # Key: Hard binarize each member first, and then average across member dimensions → probability field [0, 1]
        # (N, B, C, H, W) -> (B, C, H, W)
        prob_pred = (pred_members >= threshold).float().mean(dim=0)
        target_binary = (target >= threshold).float()

        for n in neighborhood_sizes:
            key = (threshold, n)
            stats = accumulated_stats_dict[key]
            pad = n // 2

            pred_fraction = F.avg_pool2d(prob_pred, kernel_size=n, stride=1, padding=pad)
            target_fraction = F.avg_pool2d(target_binary, kernel_size=n, stride=1, padding=pad)

            pred_flat = pred_fraction.flatten()
            target_flat = target_fraction.flatten()

            valid_window_flat = None
            if use_mask:
                valid_window_flat = valid_window_masks[n].flatten()
                pred_flat = pred_flat[valid_window_flat]
                target_flat = target_flat[valid_window_flat]

            if len(pred_flat) > 0:
                diff = pred_flat - target_flat
                stats['sum_squared_diff']  += (diff ** 2).sum().item()
                stats['sum_pred_squared']  += (pred_flat ** 2).sum().item()
                stats['sum_target_squared']+= (target_flat ** 2).sum().item()
                stats['count']             += pred_flat.numel()
                del diff

            del pred_flat, target_flat, pred_fraction, target_fraction
            if valid_window_flat is not None:
                del valid_window_flat

        del prob_pred, target_binary

    if use_mask:
        del valid_mask, valid_window_masks

    return accumulated_stats_dict


def compute_fss_from_accumulated_stats_correct(accumulated_stats: dict) -> float:
    """Compute FSS from cumulative statistics (correct implementation)
    
    Args:
        accumulated_stats: Dictionary of accumulated statistics
    
    Returns:
        fss: FSS value
    
    Formula:
        MSE = sum_squared_diff/count
        MSE_ref = sum_pred_squared/count + sum_target_squared/count
               = E[M²] + E[O²]
        FSS = 1 - MSE/MSE_ref"""
    count = accumulated_stats['count']
    if count == 0:
        return 1.0
    
    # Calculate MSE
    mse = accumulated_stats['sum_squared_diff'] / count
    
    # Critical fix: Calculate MSE_ref (correct formula, without cross terms)
    # MSE_ref = E[M²] + E[O²]
    mean_pred_sq = accumulated_stats['sum_pred_squared'] / count
    mean_target_sq = accumulated_stats['sum_target_squared'] / count
    
    mse_ref = mean_pred_sq + mean_target_sq
    
    # Numerical stability: add small epsilon to avoid division by zero (avoid NaN)
    eps = 1e-12
    fss = 1.0 - mse / (mse_ref + eps)
    fss = max(0.0, min(1.0, fss))  # Make sure it is in the range [0, 1]
    
    return fss


def calculate_percentile_thresholds(
    data: torch.Tensor,
    percentiles: List[float] = [75, 90, 95, 99],
    exclude_zeros: bool = True,
    zero_threshold: float = -0.99
) -> List[float]:
    """Calculate percentile threshold based on data
    
    Args:
        data: data tensor (B, C, H, W) or (B, H, W) or (H, W)
        percentiles: list of percentiles, for example [75, 90, 95, 99]
        exclude_zeros: Whether to exclude "no precipitation" pixels (recommended for precipitation data), default True
        zero_threshold: A value lower than this is considered "no precipitation", default -0.99
    
    Returns:
        thresholds: corresponding threshold list"""
    # Flatten data
    data_flat = data.flatten().cpu().numpy()
    
    total_pixels = len(data_flat)
    
    if exclude_zeros:
        # Calculate percentiles only on pixels with "precipitation"
        data_flat = data_flat[data_flat > zero_threshold]
        valid_pixels = len(data_flat)
        
        if valid_pixels == 0:
            print(f"Warning: After excluding pixels without precipitation, there are no valid pixels! Return zero_threshold as all thresholds")
            return [zero_threshold] * len(percentiles)
        
        print(f"Exclude pixels without precipitation (<={zero_threshold:.2f})back:")
        print(f"Valid pixels:{valid_pixels:,} / {total_pixels:,} ({valid_pixels / total_pixels * 100:.2f}%)")
    
    # Calculate percentiles
    thresholds = np.percentile(data_flat, percentiles).tolist()
    
    return thresholds


def sanity_check_fss_implementation():
    """Sanity check: Quickly verify the correctness of FSS implementation
    Hidden errors for excluding dimensionality/pooling/padding"""
    print("=" * 80)
    print("FSS implements self-check (Sanity Check)")
    print("=" * 80)
    print()
    
    # Test 1: Use the same picture as pred and target
    print("Test 1: The same picture as pred and target")
    print("-" * 80)
    test_image = torch.randn(1, 1, 100, 100)
    threshold = 0.0
    neighborhood_size = 21
    
    fss_same = calculate_fss_correct(test_image, test_image, threshold, neighborhood_size)
    print(f"Input: pred = target (same image)")
    print(f"Threshold:{threshold}")
    print(f"Neighborhood size:{neighborhood_size}")
    print(f"FSS results:{fss_same:.10f}")
    print(f"Expectation: FSS ≈ 1.0 (or very close to 1, depending on EPS/floating point error)")
    
    if abs(fss_same - 1.0) < 1e-6:
        print(f"✅ By: FSS ={fss_same:.10f}(very close to 1.0)")
    elif abs(fss_same - 1.0) < 1e-3:
        print(f"⚠️ WARNING: FSS ={fss_same:.10f}(close to 1.0, but may have floating point errors)")
    else:
        print(f"❌ Failure: FSS ={fss_same:.10f}(should be close to 1.0)")
    print()
    
    # Test 2: Use all-0 pred and all-0 target
    print("Test 2: all-0 pred and all-0 target")
    print("-" * 80)
    pred_zero = torch.zeros(1, 1, 100, 100)
    target_zero = torch.zeros(1, 1, 100, 100)
    
    fss_zero = calculate_fss_correct(pred_zero, target_zero, threshold, neighborhood_size)
    print(f"Input: pred = all 0, target = all 0")
    print(f"Threshold:{threshold}")
    print(f"Neighborhood size:{neighborhood_size}")
    print(f"FSS results:{fss_zero:.10f}")
    print(f"Expectation: FSS = 1.0 (exactly the same, and eps prevents division by zero)")
    
    if abs(fss_zero - 1.0) < 1e-6:
        print(f"✅ By: FSS ={fss_zero:.10f}(equal to 1.0)")
    else:
        print(f"❌ Failure: FSS ={fss_zero:.10f}(Should be equal to 1.0)")
    print()
    
    # Test 3: Completely opposite pred and target
    print("Test 3: Completely opposite pred and target")
    print("-" * 80)
    pred_ones = torch.ones(1, 1, 100, 100)
    target_zeros = torch.zeros(1, 1, 100, 100)
    
    fss_opposite = calculate_fss_correct(pred_ones, target_zeros, 0.5, neighborhood_size)
    print(f"Input: pred = all 1s, target = all 0s")
    print(f"Threshold: 0.5")
    print(f"Neighborhood size:{neighborhood_size}")
    print(f"FSS results:{fss_opposite:.10f}")
    print(f"Expectation: FSS ≈ 0.0 (complete opposite, worst case)")
    
    if fss_opposite < 0.1:
        print(f"✅ By: FSS ={fss_opposite:.10f}(close to 0.0)")
    else:
        print(f"⚠️ WARNING: FSS ={fss_opposite:.10f}(should be close to 0.0)")
    print()
    
    # Test 4: Inputs of different sizes
    print("Test 4: Inputs of different sizes")
    print("-" * 80)
    test_cases = [
        (torch.randn(1, 1, 50, 50), torch.randn(1, 1, 50, 50), "1×1×50×50"),
        (torch.randn(2, 1, 100, 100), torch.randn(2, 1, 100, 100), "2×1×100×100"),
        (torch.randn(1, 50, 50), torch.randn(1, 50, 50), "1×50×50 (3D)"),
    ]
    
    all_passed = True
    for pred, target, desc in test_cases:
        try:
            fss = calculate_fss_correct(pred, target, 0.0, 21)
            print(f"  ✅ {desc}: FSS = {fss:.6f}(Calculation successful)")
        except Exception as e:
            print(f"  ❌ {desc}: mistake -{e}")
            all_passed = False
    
    print()
    print("=" * 80)
    if all_passed and abs(fss_same - 1.0) < 1e-3 and abs(fss_zero - 1.0) < 1e-6:
        print("✅ All sanity checks passed!")
    else:
        print("⚠️ Part of the sanity check failed, please check the implementation")
    print("=" * 80)
    print()
    
    return all_passed and abs(fss_same - 1.0) < 1e-3 and abs(fss_zero - 1.0) < 1e-6


if __name__ == "__main__":
    # Run sanity check
    sanity_check_fss_implementation()
    
    # additional tests
    print("\n" + "=" * 80)
    print("Additional testing")
    print("=" * 80)
    print()
    
    # Test multiple thresholds
    print("Test: multiple thresholds")
    print("-" * 80)
    pred = torch.randn(1, 1, 100, 100)
    target = pred + torch.randn_like(pred) * 0.1
    thresholds = [-0.5, 0.0, 0.5, 1.0]
    
    fss_dict = calculate_fss_multiple_thresholds_correct(pred, target, thresholds, neighborhood_size=21)
    for thresh, fss_val in fss_dict.items():
        print(f"threshold{thresh:+.2f}: FSS = {fss_val:.6f}")
    print()
    
    # Test multiple neighborhood sizes
    print("Test: multiple neighborhood sizes")
    print("-" * 80)
    sizes = [5, 11, 21, 31]
    fss_dict = calculate_fss_multiple_scales_correct(pred, target, 0.0, sizes)
    for size, fss_val in fss_dict.items():
        print(f"neighborhood size{size}: FSS = {fss_val:.6f}")
    print()
    
    print("=" * 80)
    print("Test completed!")
    print("=" * 80)

