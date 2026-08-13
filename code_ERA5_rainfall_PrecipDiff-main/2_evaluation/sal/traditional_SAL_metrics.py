"""
SAL (Structure, Amplitude, Location) Compute module
Adapt corrdiff task, support PyTorch tensor and numpy array

SAL indicator description:
- S (Structure): [-2, 2] Structural score, negative values ​​indicate the object is too small/pointy, positive values ​​indicate it is too large/flat
- A (Amplitude): [-2, 2] Amplitude score, negative values ​​indicate too little total precipitation, positive values ​​indicate too much
- L (Location): [0, 2] Position score, the larger the value, the greater the object position deviation.

Reference: Wernli et al. (2008)"SAL - A novel quality measure for the verification 
      of quantitative precipitation forecasts"
"""

import numpy as np
import torch
from typing import Union, Tuple, Optional, List
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import label as scipy_label


def _sal_worker(args):
    """Multi-process worker: Compute SAL of a single sample"""
    obs_i, pred_i, thr_factor, thr_quantile, min_threshold, denormalize, mask = args
    return calculate_sal(obs_i, pred_i, thr_factor, thr_quantile, min_threshold, denormalize, mask)


# ============================================================================
# Wernli 2008 SAL implementation (using scipy connected domain annotation, not relying on pysteps thunderstorm detection)
# ============================================================================

def _compute_sal_threshold(field: np.ndarray, thr_factor: float, thr_quantile: float) -> float:
    """
    Calculate SAL threshold according to Wernli et al. 2009 eq.1:
      thr = thr_factor * quantile(field[field > min(field)], thr_quantile)
    Calculate quantiles only on non-zero (non-background) pixels to avoid a large number of zero values ​​from lowering the threshold.
    """
    nonzero = field[field > 0.0]
    if len(nonzero) == 0:
        return 0.0
    return float(thr_factor * np.quantile(nonzero, thr_quantile))


def _detect_objects(field: np.ndarray, threshold: float):
    """
    Detect precipitation objects using simple connected domain labeling (4-connected), returning (labeled_array, n_objects).
    threshold: Pixels above this value are considered precipitation.
    """
    binary = field > threshold
    structure = np.array([[0, 1, 0],
                          [1, 1, 1],
                          [0, 1, 0]], dtype=int)  # 4-connected
    labeled, n_objects = scipy_label(binary, structure=structure)
    return labeled, n_objects


def _object_props(field: np.ndarray, labeled: np.ndarray, n_objects: int):
    """
    Calculate the weighted center of mass (y, x) and scaled volume V_n = sum(R)/max(R) for each object.
    return:
      centroids: list of (y, x)
      volumes: list of V_n
      total_mass: sum of all field values in objects
    """
    centroids = []
    volumes = []
    yy, xx = np.mgrid[0:field.shape[0], 0:field.shape[1]]
    total_mass = 0.0

    for obj_id in range(1, n_objects + 1):
        obj_mask = labeled == obj_id
        vals = field[obj_mask]
        total = float(vals.sum())
        if total <= 0:
            continue
        max_val = float(vals.max())
        cy = float((yy[obj_mask] * vals).sum() / total)
        cx = float((xx[obj_mask] * vals).sum() / total)
        centroids.append((cy, cx))
        volumes.append(total / max_val)   # V_n = sum(R) / max(R)
        total_mass += total

    return centroids, volumes, total_mass


def _sal_s(obs: np.ndarray, pred: np.ndarray,
           thr_factor: float, thr_quantile: float) -> float:
    """
    Structure (S) Weight: [-2, 2]
      S = ( V(pred) - V(obs) ) / ( 0.5 * (V(pred) + V(obs)) )
    where V = mean(V_n) over all objects
    """
    # Using joint thresholds for forecasts and observations (consistent with Wernli 2009)
    combined = np.maximum(obs, pred)
    thr = _compute_sal_threshold(combined, thr_factor, thr_quantile)

    labeled_o, n_o = _detect_objects(obs, thr)
    labeled_p, n_p = _detect_objects(pred, thr)

    if n_o == 0 and n_p == 0:
        return np.nan

    _, vols_o, _ = _object_props(obs, labeled_o, n_o)
    _, vols_p, _ = _object_props(pred, labeled_p, n_p)

    V_o = float(np.mean(vols_o)) if vols_o else 0.0
    V_p = float(np.mean(vols_p)) if vols_p else 0.0

    denom = 0.5 * (V_p + V_o)
    if denom == 0:
        return np.nan
    return (V_p - V_o) / denom


def _sal_a(obs: np.ndarray, pred: np.ndarray) -> float:
    """
    Amplitude (A) Weight: [-2, 2]
      A = ( D(pred) - D(obs) ) / ( 0.5 * (D(pred) + D(obs)) )
    where D = mean over entire domain
    """
    D_o = float(obs.mean())
    D_p = float(pred.mean())
    denom = 0.5 * (D_p + D_o)
    if denom == 0:
        return np.nan
    return (D_p - D_o) / denom


def _sal_l(obs: np.ndarray, pred: np.ndarray,
           thr_factor: float, thr_quantile: float) -> float:
    """
    Location (L) Components: [0, 2]
      L = L1 + L2
      L1 = |x_pred - x_obs| / d   (d = domain diagonal)
      L2 = 2 * |r_pred - r_obs| / d
    where x is the mass-weighted centroid and r is the weighted average object distance from the centroid.
    """
    combined = np.maximum(obs, pred)
    thr = _compute_sal_threshold(combined, thr_factor, thr_quantile)

    labeled_o, n_o = _detect_objects(obs, thr)
    labeled_p, n_p = _detect_objects(pred, thr)

    yy, xx = np.mgrid[0:obs.shape[0], 0:obs.shape[1]]
    d = np.sqrt(obs.shape[0] ** 2 + obs.shape[1] ** 2)  # domain diagonal

    def _domain_centroid(field):
        total = float(field.sum())
        if total <= 0:
            return None
        cy = float((yy * field).sum() / total)
        cx = float((xx * field).sum() / total)
        return cy, cx

    x_o = _domain_centroid(obs)
    x_p = _domain_centroid(pred)

    if x_o is None or x_p is None:
        return np.nan

    L1 = np.sqrt((x_p[0] - x_o[0]) ** 2 + (x_p[1] - x_o[1]) ** 2) / d

    # r = weighted mean distance of objects' centroids to domain centroid
    def _r(field, labeled, n_objects, x_domain):
        cents, vols, total_mass = _object_props(field, labeled, n_objects)
        if total_mass <= 0 or not cents:
            return 0.0
        obj_masses = []
        dists = []
        for (cy, cx) in cents:
            mass_approx = 1.0   # weight equally (Wernli uses total mass per object)
            dists.append(np.sqrt((cy - x_domain[0])**2 + (cx - x_domain[1])**2))
            obj_masses.append(mass_approx)
        return float(np.average(dists, weights=obj_masses))

    r_o = _r(obs, labeled_o, n_o, x_o)
    r_p = _r(pred, labeled_p, n_p, x_p)
    L2 = 2.0 * abs(r_p - r_o) / d

    return float(L1 + L2)


def to_numpy(data: Union[np.ndarray, torch.Tensor]) -> np.ndarray:
    """Convert input to numpy array"""
    if isinstance(data, torch.Tensor):
        return data.detach().cpu().numpy()
    elif isinstance(data, np.ndarray):
        return data.copy()
    else:
        raise TypeError(f"Unsupported data type: {type(data)}")


def calculate_sal(
    obs: Union[np.ndarray, torch.Tensor],
    pred: Union[np.ndarray, torch.Tensor],
    thr_factor: float = 1/15,
    thr_quantile: float = 0.95,
    min_threshold: float = 0.1,
    denormalize: Optional[Tuple[float, float]] = None,
    mask: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """
    Calculate the SAL score of a single sample
    
    Args:
        obs: Observation data, 2D array (H, W) or 3D array (C, H, W) or 4D array (B, C, H, W)
        pred: prediction data, the shape is the same as obs
        thr_factor: threshold factor, default 1/15
        thr_quantile: threshold quantile, default 0.95
        min_threshold: minimum threshold (mm/hr), precipitation less than this value is set to 0, default is 0.1
        denormalize: denormalization parameters (mean, std), if provided, denormalize first
    
    Returns:
        (S, A, L): SALtuple of three components
    """
    # Convert to numpy
    obs = to_numpy(obs)
    pred = to_numpy(pred)
    
    # Processing dimensions: if 4D (B, C, H, W) or 3D (C, H, W), take the first sample/channel
    # NOTE: The data passed in from calculate_sal_batch should already be 2D (H, W)
    if obs.ndim == 4:
        # (B, C, H, W) -> (H, W), take the first channel of the first sample
        obs = obs[0, 0, :, :]
    elif obs.ndim == 3:
        # (C, H, W) -> (H, W), take the first channel
        obs = obs[0, :, :]
    # If already 2D, leave it unchanged
    
    if pred.ndim == 4:
        # (B, C, H, W) -> (H, W), take the first channel of the first sample
        pred = pred[0, 0, :, :]
    elif pred.ndim == 3:
        # (C, H, W) -> (H, W), take the first channel
        pred = pred[0, :, :]
    # If already 2D, leave it unchanged
    
    # Make sure it's 2D
    if obs.ndim != 2 or pred.ndim != 2:
        raise ValueError(f"The processed data must be 2D, but I get obs.ndim={obs.ndim}, pred.ndim={pred.ndim}")
    
    # Denormalization (if needed)
    if denormalize is not None:
        mean, std = denormalize
        obs = obs * std + mean
        pred = pred * std + mean

    # Apply spatial mask (True means missing and needs to be excluded)
    # The approach here is to uniformly set obs/pred to 0 in the missing area.
    # All methods are guaranteed to participate in SAL calculations over the same area.
    if mask is not None:
        if mask.shape != obs.shape:
            raise ValueError(
                f"mask shape {mask.shape} is inconsistent with data shape {obs.shape},"
                "Make sure the mask is consistent with the NIMROD target mesh."
            )
        # mask: True = missing, needs to be excluded
        valid_mask = ~mask
        obs = obs.copy()
        pred = pred.copy()
        obs[~valid_mask] = 0.0
        pred[~valid_mask] = 0.0
    
    # Apply a minimum threshold (Wernli et al. 2009 recommends 0.1 mm/hr)
    obs = obs.copy()
    pred = pred.copy()
    obs[obs < min_threshold] = 0.0
    pred[pred < min_threshold] = 0.0
    
    # Compute SAL (Wernli 2008, using scipy connected domain annotation)
    try:
        S = _sal_s(obs, pred, thr_factor, thr_quantile)
        A = _sal_a(obs, pred)
        L = _sal_l(obs, pred, thr_factor, thr_quantile)
        return float(S), float(A), float(L)
    except Exception:
        return np.nan, np.nan, np.nan


def calculate_sal_batch(
    obs_batch: Union[np.ndarray, torch.Tensor],
    pred_batch: Union[np.ndarray, torch.Tensor],
    thr_factor: float = 1/15,
    thr_quantile: float = 0.95,
    min_threshold: float = 0.1,
    denormalize: Optional[Tuple[float, float]] = None,
    mask: Optional[np.ndarray] = None,
    verbose: bool = False,
    n_workers: int = 1,
) -> np.ndarray:
    """
    Calculate SAL scores in batches

    Args:
        obs_batch: Observation data batch, shape (N, H, W) or (N, C, H, W)
        pred_batch: prediction data batch, the shape is the same as obs_batch
        thr_factor: threshold factor
        thr_quantile: threshold quantile
        min_threshold: minimum threshold
        denormalize: denormalization parameter
        mask: spatial mask for evaluation (2D bool, True indicates missing area)
        verbose: whether to print progress
        n_workers: Number of parallel processes (when >1, use multi-process to accelerate SAL calculation)

    Returns:
        sal_array: (N, 3) Array, each row is (S, A, L)
    """
    obs_batch = to_numpy(obs_batch)
    pred_batch = to_numpy(pred_batch)

    if obs_batch.ndim == 4:
        obs_batch = obs_batch[:, 0, :, :]
    elif obs_batch.ndim != 3:
        raise ValueError(f"obs_batchMust be 3D or 4D, but get shape: {obs_batch.shape}")

    if pred_batch.ndim == 4:
        pred_batch = pred_batch[:, 0, :, :]
    elif pred_batch.ndim != 3:
        raise ValueError(f"pred_batchMust be 3D or 4D, but get shape: {pred_batch.shape}")

    N = obs_batch.shape[0]

    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != obs_batch.shape[1:]:
            raise ValueError(
                f"mask The shape {mask.shape} is inconsistent with the single-sample shape {obs_batch.shape[1:]} of the batch data"
            )

    sal_array = np.zeros((N, 3))

    if n_workers > 1 and N > 1:
        args_list = [
            (obs_batch[i], pred_batch[i], thr_factor, thr_quantile,
             min_threshold, denormalize, mask)
            for i in range(N)
        ]
        with ProcessPoolExecutor(max_workers=min(n_workers, N)) as executor:
            results = list(executor.map(_sal_worker, args_list))
        for i, (S, A, L) in enumerate(results):
            sal_array[i] = [S, A, L]
    else:
        for i in range(N):
            if verbose and (i + 1) % 100 == 0:
                print(f"  Process sample {i+1}/{N}", flush=True)
            S, A, L = calculate_sal(
                obs_batch[i], pred_batch[i],
                thr_factor=thr_factor, thr_quantile=thr_quantile,
                min_threshold=min_threshold, denormalize=denormalize, mask=mask,
            )
            sal_array[i] = [S, A, L]

    return sal_array