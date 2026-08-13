#!/usr/bin/env python3
"""
Neighbourhood exceedance reliability vs Nimrod (HDF5 targets), aligned with run_rapsd.py.

Methods (lightweight_corrdiff stack):
  unetpp     — RainUNet++ deterministic forecast → binary exceedance → neighbourhood fraction p,o
  precipdiff — PrecipDiff (TEDM diffusion): n_ensemble stochastic samples → exceedance probability
               per pixel, then neighbourhood-mean p vs neighbourhood-mean o from Nimrod binary field
  ukv        — UKV reprojected to OSGB vs Nimrod target (requires --tplus 0 or 6)

Outputs under ``<output_dir>/<method_tag>/`` (same layout as before):
  reliability_accumulators.npz, *.npy, meta.json, checkpoint during run.

Examples:
  python calculate_RAPSD_reliability_diagram/run_reliability_neighbourhood.py \\
      --method unetpp --threshold_mm_h 4 --neighbourhood_km 100 --grid_spacing_km 1.0 --device cuda

  python calculate_RAPSD_reliability_diagram/run_reliability_neighbourhood.py \\
      --method precipdiff --n_ensemble 4 --num_steps 32 --device cuda

  python calculate_RAPSD_reliability_diagram/run_reliability_neighbourhood.py \\
      --method ukv --tplus 0 --device cuda
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import types
from pathlib import Path
# Ensure 1_model and evaluation helpers are importable
_ROOT = Path(__file__).resolve().parents[2]
_EVAL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "1_model"))
sys.path.insert(0, str(_EVAL / "common"))
sys.path.insert(0, str(_EVAL / "fss"))
sys.path.insert(0, str(_EVAL / "sal"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
CORRDIFF_DIR = _ROOT
SCRATCH_DIR = CORRDIFF_DIR.parent

sys.path.insert(0, str(SCRIPT_DIR))

import run_rapsd as rsd  # noqa: E402
from calculate_fss import load_diffusion_model  # noqa: E402
from model_io import load_regression_model  # noqa: E402
from lightweight_corrdiff import edm_sampler  # noqa: E402
from neighbourhood_reliability_core import (  # noqa: E402
    accumulate_reliability_and_brier,
    default_bin_edges,
    neighbourhood_fraction_field_np,
    odd_square_kernel_from_physical_neighbourhood,
)
from dataset import CorrDiffDataset  # noqa: E402

MASK_PATH_DEFAULT = rsd.MASK_PATH_DEFAULT
DEFAULT_DATA_DIR = rsd.DEFAULT_DATA_DIR
DEFAULT_UKV_DATA_DIR = rsd.DEFAULT_UKV_DATA_DIR
DEFAULT_UNETPP_CHECKPOINT = rsd.DEFAULT_UNETPP_CHECKPOINT
DEFAULT_DIFFUSION_CHECKPOINT = rsd.DEFAULT_DIFFUSION_CHECKPOINT
TARGET_HEIGHT = rsd.TARGET_HEIGHT
TARGET_WIDTH = rsd.TARGET_WIDTH




def _ensemble_exceedance_probability(
    model,
    img_lr: torch.Tensor,
    device: torch.device,
    num_steps: int,
    sigma_min: float,
    sigma_max: float,
    n_ensemble: int,
    base_seed: int,
    sample_idx: int,
    threshold_mm_h: float,
) -> np.ndarray:
    """PrecipDiff ensemble exceedance probability (per pixel, H_full×W_full).

    regression_step + _build_condition are computed once and reused across all
    EDM samples (cf. calculate_crps.generate_ensemble_members), avoiding the
    per-member redundancy of run_rapsd.sample_precipdiff_mmh.
    """
    with torch.no_grad():
        y_mean = model.regression_step(img_lr)
        cond = model._build_condition(img_lr, y_mean)
        B = img_lr.shape[0]
        h_hr, w_hr = model.img_resolution
        out_ch = model.regression_net.out_channels
        shape = (B, out_ch, h_hr, w_hr)

        ensemble_exceed = np.zeros((h_hr, w_hr), dtype=np.float64)
        for e in range(n_ensemble):
            seed_i = base_seed + sample_idx * 10007 + e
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
            pred = y_mean + residual
            pred_np = pred[0, 0].detach().cpu().numpy().astype(np.float64)
            del residual, pred
            pred_mmh = rsd.denormalize_nimrod_np(pred_np)
            ensemble_exceed += (pred_mmh >= threshold_mm_h).astype(np.float64)
            del pred_np, pred_mmh

        del y_mean, cond

    return ensemble_exceed / float(n_ensemble)


def save_checkpoint(
    path: Path,
    sum_p_bins: np.ndarray,
    sum_o_bins: np.ndarray,
    counts_bins: np.ndarray,
    brier_ss: float,
    brier_n: int,
    n_samples_ok: int,
    next_idx: int,
    meta: dict,
) -> None:
    np.savez(
        str(path),
        sum_p_bins=sum_p_bins,
        sum_o_bins=sum_o_bins,
        counts_bins=counts_bins,
        brier_ss=np.array([brier_ss], dtype=np.float64),
        brier_n=np.array([brier_n], dtype=np.int64),
        n_samples_ok=np.array([n_samples_ok], dtype=np.int64),
        next_idx=np.array([next_idx], dtype=np.int64),
        meta_json=np.array([json.dumps(meta)], dtype=object),
    )


def load_checkpoint(path: Path):
    z = np.load(str(path), allow_pickle=True)
    meta = json.loads(str(z["meta_json"][0]))
    return (
        z["sum_p_bins"].astype(np.float64),
        z["sum_o_bins"].astype(np.float64),
        z["counts_bins"].astype(np.int64),
        float(z["brier_ss"][0]),
        int(z["brier_n"][0]),
        int(z["n_samples_ok"][0]),
        int(z["next_idx"][0]),
        meta,
    )


def _finalize_outputs(
    out_dir: Path,
    ckpt_path: Path,
    sum_p_bins: np.ndarray,
    sum_o_bins: np.ndarray,
    counts_bins: np.ndarray,
    edges: np.ndarray,
    brier_ss: float,
    brier_n: int,
    n_samples_ok: int,
    failed: int,
    meta_base: dict,
) -> None:
    brier_mean = (brier_ss / float(brier_n)) if brier_n > 0 else float("nan")
    counts_safe = np.where(counts_bins > 0, counts_bins.astype(np.float64), np.nan)
    mean_p_bin = sum_p_bins / counts_safe   # already float64, NaN where count==0
    mean_o_bin = sum_o_bins / counts_safe
    counts_bins_i64 = counts_bins.astype(np.int64)  # cast once, reused below

    meta_out = dict(meta_base)
    meta_out["n_samples_accumulated"] = int(n_samples_ok)
    meta_out["n_failed"] = int(failed)
    meta_out["brier_neighbourhood"] = float(brier_mean)
    meta_out["brier_term_count_pixels"] = int(brier_n)
    meta_out["sum_p_bins"] = sum_p_bins.tolist()
    meta_out["sum_o_bins"] = sum_o_bins.tolist()
    meta_out["counts_bins"] = counts_bins_i64.tolist()
    meta_out["mean_forecast_frac_per_bin"] = np.nan_to_num(mean_p_bin, nan=0.0).tolist()
    meta_out["mean_obs_frac_per_bin"] = np.nan_to_num(mean_o_bin, nan=0.0).tolist()
    meta_out["npy_artefacts"] = [
        "bin_edges.npy",
        "sum_p_bins.npy",
        "sum_o_bins.npy",
        "counts_bins.npy",
        "mean_p_bin.npy",
        "mean_o_bin.npy",
    ]

    np.savez(
        str(out_dir / "reliability_accumulators.npz"),
        sum_p_bins=sum_p_bins,
        sum_o_bins=sum_o_bins,
        counts_bins=counts_bins_i64,
        bin_edges=edges,
        mean_p_bin=mean_p_bin,
        mean_o_bin=mean_o_bin,
    )
    np.save(out_dir / "bin_edges.npy", edges)
    np.save(out_dir / "sum_p_bins.npy", sum_p_bins)
    np.save(out_dir / "sum_o_bins.npy", sum_o_bins)
    np.save(out_dir / "counts_bins.npy", counts_bins_i64)
    np.save(out_dir / "mean_p_bin.npy", mean_p_bin)
    np.save(out_dir / "mean_o_bin.npy", mean_o_bin)
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta_out, f, indent=2)

    if ckpt_path.is_file():
        try:
            ckpt_path.unlink()
        except OSError:
            pass
    print(
        f"Done. Output -> {out_dir} | Brier (neighbourhood)={brier_mean:.6g} n_pix={brier_n}",
        flush=True,
    )


def run_ukv_reliability(
    *,
    test_data_dir: str,
    ukv_data_dir: str,
    tplus: int,
    mask_path: Path,
    out_dir: Path,
    ckpt_path: Path,
    resume: bool,
    checkpoint_every: int,
    max_samples: Optional[int],
    threshold_mm_h: float,
    neighbourhood_km: float,
    grid_spacing_km: float,
    n_bins: int,
    brier_subsample: Optional[int],
):
    import h5py
    from tqdm import tqdm
    from ukv_io import (
        convert_units,
        find_ukv_file,
        load_ukv_data,
        parse_timestamp_to_ukv_path,
        reproject_ukv_to_osgb,
    )

    _, valid_mask_full = rsd.load_missing_mask(str(mask_path))
    kernel_px = odd_square_kernel_from_physical_neighbourhood(neighbourhood_km, grid_spacing_km)
    edges = default_bin_edges(n_bins)
    print(
        f"UKV T+{tplus} | threshold={threshold_mm_h} mm/h | "
        f"neighbourhood={neighbourhood_km} km, dx={grid_spacing_km} km → kernel={kernel_px}px",
        flush=True,
    )

    test_dir = Path(test_data_dir)
    test_files = sorted(test_dir.glob("qpe_test_part*.h5"))
    if not test_files:
        raise FileNotFoundError(f"No test HDF5 files in {test_dir}")

    file_ranges = []
    total_samples = 0
    for fp in test_files:
        with h5py.File(fp, "r") as f:
            n = f["targets"].shape[0]
            file_ranges.append((total_samples, total_samples + n, fp))
            total_samples += n

    if max_samples is not None:
        total_samples = min(total_samples, max_samples)

    tplus_dir = f"Tplus{tplus:02d}"
    method_tag = f"ukv_t{tplus}"
    meta_base = {
        "method": method_tag,
        "test_data_dir": test_data_dir,
        "ukv_data_dir": ukv_data_dir,
        "tplus": tplus,
        "mask_path": str(mask_path),
        "threshold_mm_h": threshold_mm_h,
        "neighbourhood_km": neighbourhood_km,
        "grid_spacing_km": grid_spacing_km,
        "kernel_px": kernel_px,
        "n_bins": n_bins,
        "bin_edges": edges.tolist(),
        "n_ensemble": 1,
    }

    sum_p_bins = np.zeros(n_bins, dtype=np.float64)
    sum_o_bins = np.zeros(n_bins, dtype=np.float64)
    counts_bins = np.zeros(n_bins, dtype=np.int64)
    brier_ss = 0.0
    brier_n = 0
    n_samples_ok = 0
    start_idx = 0

    if resume and ckpt_path.is_file():
        try:
            sum_p_bins, sum_o_bins, counts_bins, brier_ss, brier_n, n_samples_ok, start_idx, loaded = (
                load_checkpoint(ckpt_path)
            )
            if loaded.get("method") != method_tag:
                raise ValueError("checkpoint method mismatch")
            if int(loaded.get("kernel_px", kernel_px)) != kernel_px:
                raise ValueError("checkpoint kernel_px mismatch")
            if int(len(sum_p_bins)) != n_bins:
                raise ValueError("checkpoint n_bins mismatch")
            print(
                f"Resumed: n_ok={n_samples_ok} next_idx={start_idx} brier_n={brier_n}",
                flush=True,
            )
        except Exception as e:
            print(f"Checkpoint load failed ({e}), starting fresh.", flush=True)
            sum_p_bins[:] = 0
            sum_o_bins[:] = 0
            counts_bins[:] = 0
            brier_ss, brier_n, n_samples_ok, start_idx = 0.0, 0, 0, 0

    ukv_cache: dict = {}
    rng = np.random.default_rng(0)
    failed = 0
    linear_idx = 0

    for file_start, file_end, file_path in file_ranges:
        if linear_idx >= total_samples:
            break
        with h5py.File(file_path, "r") as f:
            has_ts = "timestamps" in f
            n_in_file = file_end - file_start
            for local_idx in tqdm(
                range(n_in_file),
                desc=f"{file_path.name}",
                leave=False,
            ):
                if linear_idx >= total_samples:
                    break
                if linear_idx < start_idx:
                    linear_idx += 1
                    continue

                if linear_idx % 50 == 0 or linear_idx < 5:
                    print(
                        f"  sample {linear_idx}/{total_samples} ok={n_samples_ok} fail={failed}",
                        flush=True,
                    )
                t0 = time.time()
                try:
                    if not has_ts:
                        failed += 1
                        linear_idx += 1
                        continue

                    ts_raw = f["timestamps"][local_idx]
                    ts_str = (
                        ts_raw.decode("utf-8")
                        if isinstance(ts_raw, bytes)
                        else str(ts_raw)
                    )
                    ym, day, hour = parse_timestamp_to_ukv_path(ts_str)
                    nc_file = find_ukv_file(
                        Path(ukv_data_dir), tplus_dir, ym, day, hour
                    )

                    cache_key = str(nc_file)
                    if cache_key in ukv_cache:
                        ukv_mmh = ukv_cache[cache_key]
                    else:
                        data, _, coords, units, coord_info = load_ukv_data(nc_file)
                        ukv_mmh = convert_units(data, units)
                        ukv_mmh = reproject_ukv_to_osgb(ukv_mmh, coords, coord_info)
                        ukv_mmh = np.maximum(ukv_mmh.astype(np.float64), 0.0)
                        ukv_cache[cache_key] = ukv_mmh

                    target_norm = np.asarray(f["targets"][local_idx], dtype=np.float64)
                    obs = rsd.denormalize_nimrod_np(target_norm)
                    del target_norm
                    fcst = np.asarray(ukv_mmh, dtype=np.float64)

                    min_h = min(fcst.shape[0], obs.shape[0], TARGET_HEIGHT)
                    min_w = min(fcst.shape[1], obs.shape[1], TARGET_WIDTH)
                    fcst = fcst[:min_h, :min_w]
                    obs = obs[:min_h, :min_w]
                    valid_np = rsd.align_valid_mask(valid_mask_full, min_h, min_w)

                    fcst = np.nan_to_num(fcst, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
                    obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0, copy=False)

                    b_fcst = (fcst >= threshold_mm_h).astype(np.float64)
                    b_obs = (obs >= threshold_mm_h).astype(np.float64)
                    p_np = neighbourhood_fraction_field_np(b_fcst, kernel_px)
                    o_np = neighbourhood_fraction_field_np(b_obs, kernel_px)

                    spl, sol, cn, ss, bn = accumulate_reliability_and_brier(
                        p_np,
                        o_np,
                        valid_np,
                        edges,
                        brier_subsample=brier_subsample,
                        rng=rng,
                    )
                    sum_p_bins += spl
                    sum_o_bins += sol
                    counts_bins += cn
                    brier_ss += ss
                    brier_n += bn
                    n_samples_ok += 1

                    if len(ukv_cache) > 600:
                        keys = list(ukv_cache.keys())
                        for k in keys[:-200]:
                            del ukv_cache[k]
                        gc.collect()

                except Exception as e:
                    failed += 1
                    if failed <= 5:
                        print(f"  sample {linear_idx} failed: {e}", flush=True)
                    gc.collect()

                linear_idx += 1

                if linear_idx <= 5:
                    print(f"    sample wall={time.time()-t0:.2f}s", flush=True)

                if (
                    checkpoint_every > 0
                    and linear_idx % checkpoint_every == 0
                    and n_samples_ok > 0
                ):
                    save_checkpoint(
                        ckpt_path,
                        sum_p_bins,
                        sum_o_bins,
                        counts_bins,
                        brier_ss,
                        brier_n,
                        n_samples_ok,
                        linear_idx,
                        meta_base,
                    )
                    print(
                        f"  checkpoint idx={linear_idx} (n_ok={n_samples_ok})",
                        flush=True,
                    )

    if n_samples_ok == 0:
        print("No successful samples; nothing saved.", flush=True)
        return

    _finalize_outputs(
        out_dir,
        ckpt_path,
        sum_p_bins,
        sum_o_bins,
        counts_bins,
        edges,
        brier_ss,
        brier_n,
        n_samples_ok,
        failed,
        meta_base,
    )


def run_unetpp_or_precipdiff_reliability(
    *,
    method: str,
    data_dir: str,
    split: str,
    mask_path: Path,
    out_dir: Path,
    ckpt_path: Path,
    device: torch.device,
    resume: bool,
    checkpoint_every: int,
    max_samples: Optional[int],
    threshold_mm_h: float,
    neighbourhood_km: float,
    grid_spacing_km: float,
    n_bins: int,
    brier_subsample: Optional[int],
    unet_checkpoint: str,
    diffusion_checkpoint: str,
    regression_checkpoint: str,
    in_channels: int,
    out_channels: int,
    base_channels: int,
    depth: int,
    img_resolution: tuple,
    lr_resolution: tuple,
    sigma_data: float,
    hr_mean_conditioning: bool,
    num_steps: int,
    sigma_min: float,
    sigma_max: float,
    base_seed: int,
    n_ensemble: int,
):
    assert method in ("unetpp", "precipdiff")

    _, valid_mask_full = rsd.load_missing_mask(str(mask_path))
    kernel_px = odd_square_kernel_from_physical_neighbourhood(neighbourhood_km, grid_spacing_km)
    edges = default_bin_edges(n_bins)
    print(
        f"method={method} threshold={threshold_mm_h} mm/h | "
        f"neighbourhood={neighbourhood_km} km, dx={grid_spacing_km} km → kernel={kernel_px}px",
        flush=True,
    )

    dataset = CorrDiffDataset(data_dir, split=split)
    n_total = len(dataset)
    if max_samples is not None:
        n_total = min(n_total, max_samples)

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )

    regression_ckpt = unet_checkpoint if method == "unetpp" else regression_checkpoint

    model = None
    if method == "unetpp":
        margs = argparse.Namespace(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
            img_resolution=img_resolution,
            lr_resolution=lr_resolution,
            hr_mean_conditioning=False,
        )
        print(f"Loading RainUNet++ : {regression_ckpt}", flush=True)
        model = load_regression_model(regression_ckpt, device, margs)
    else:
        print(f"Loading PrecipDiff: {diffusion_checkpoint}", flush=True)
        print(f"  regression: {regression_ckpt}", flush=True)
        margs = rsd._ModelArgs(
            regression_checkpoint=regression_ckpt,
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            depth=depth,
            img_resolution=img_resolution,
            lr_resolution=lr_resolution,
            hr_mean_conditioning=hr_mean_conditioning,
            sigma_data=sigma_data,
        )
        model = load_diffusion_model(diffusion_checkpoint, device, margs)

    Ht, Wt = img_resolution
    cur_valid_full = rsd.align_valid_mask(valid_mask_full, Ht, Wt)

    meta_base = {
        "method": method,
        "data_dir": data_dir,
        "split": split,
        "mask_path": str(mask_path),
        "threshold_mm_h": threshold_mm_h,
        "neighbourhood_km": neighbourhood_km,
        "grid_spacing_km": grid_spacing_km,
        "kernel_px": kernel_px,
        "n_bins": n_bins,
        "bin_edges": edges.tolist(),
        "n_ensemble": n_ensemble if method == "precipdiff" else 1,
        "diffusion_checkpoint": diffusion_checkpoint if method == "precipdiff" else None,
        "regression_checkpoint": regression_ckpt,
        "num_steps": num_steps if method == "precipdiff" else None,
        "sigma_min": sigma_min if method == "precipdiff" else None,
        "sigma_max": sigma_max if method == "precipdiff" else None,
        "hr_mean_conditioning": hr_mean_conditioning,
        "target_shape_nopad": [Ht, Wt],
    }

    sum_p_bins = np.zeros(n_bins, dtype=np.float64)
    sum_o_bins = np.zeros(n_bins, dtype=np.float64)
    counts_bins = np.zeros(n_bins, dtype=np.int64)
    brier_ss = 0.0
    brier_n = 0
    n_samples_ok = 0
    start_idx = 0

    if resume and ckpt_path.is_file():
        try:
            sum_p_bins, sum_o_bins, counts_bins, brier_ss, brier_n, n_samples_ok, start_idx, loaded = (
                load_checkpoint(ckpt_path)
            )
            if loaded.get("method") != method:
                raise ValueError("checkpoint method mismatch")
            if int(loaded.get("kernel_px", kernel_px)) != kernel_px:
                raise ValueError("checkpoint kernel_px mismatch")
            if int(len(sum_p_bins)) != n_bins:
                raise ValueError("checkpoint n_bins mismatch")
            print(
                f"Resumed: n_ok={n_samples_ok} next_idx={start_idx} brier_n={brier_n}",
                flush=True,
            )
        except Exception as e:
            print(f"Checkpoint load failed ({e}), starting fresh.", flush=True)
            sum_p_bins[:] = 0
            sum_o_bins[:] = 0
            counts_bins[:] = 0
            brier_ss, brier_n, n_samples_ok, start_idx = 0.0, 0, 0, 0

    rng = np.random.default_rng(0)
    failed = 0

    for idx, (img_clean, img_lr) in enumerate(loader):
        if idx >= n_total:
            break
        if idx < start_idx:
            del img_clean, img_lr
            continue

        if idx % 50 == 0 or idx < 5:
            print(f"  sample {idx}/{n_total} ok={n_samples_ok} fail={failed}", flush=True)
        t0 = time.time()
        try:
            img_lr = img_lr.to(device)
            target_np = img_clean[0, 0].detach().cpu().numpy().astype(np.float64)
            del img_clean
            obs = rsd.denormalize_nimrod_np(target_np)
            del target_np

            if method == "unetpp":
                fcst = rsd.run_unetpp_mmh(model, img_lr)
            else:
                fcst = _ensemble_exceedance_probability(
                    model,
                    img_lr,
                    device,
                    num_steps,
                    sigma_min,
                    sigma_max,
                    n_ensemble,
                    base_seed,
                    idx,
                    threshold_mm_h,
                )

            del img_lr

            min_h = min(fcst.shape[0], obs.shape[0], Ht)
            min_w = min(fcst.shape[1], obs.shape[1], Wt)
            fcst = fcst[:min_h, :min_w]
            obs = obs[:min_h, :min_w]
            valid_np = cur_valid_full[:min_h, :min_w]

            fcst = np.nan_to_num(fcst, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
            obs = np.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0, copy=False)

            if method == "precipdiff":
                b_fcst = fcst
            else:
                b_fcst = (fcst >= threshold_mm_h).astype(np.float64)
            b_obs = (obs >= threshold_mm_h).astype(np.float64)

            p_np = neighbourhood_fraction_field_np(b_fcst, kernel_px)
            o_np = neighbourhood_fraction_field_np(b_obs, kernel_px)

            spl, sol, cn, ss, bn = accumulate_reliability_and_brier(
                p_np,
                o_np,
                valid_np,
                edges,
                brier_subsample=brier_subsample,
                rng=rng,
            )
            sum_p_bins += spl
            sum_o_bins += sol
            counts_bins += cn
            brier_ss += ss
            brier_n += bn
            n_samples_ok += 1

            del fcst, obs, b_fcst, b_obs, p_np, o_np, valid_np

        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"  sample {idx} failed: {e}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            continue

        if (idx + 1) % 200 == 0:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if checkpoint_every > 0 and (idx + 1) % checkpoint_every == 0 and n_samples_ok > 0:
            save_checkpoint(
                ckpt_path,
                sum_p_bins,
                sum_o_bins,
                counts_bins,
                brier_ss,
                brier_n,
                n_samples_ok,
                idx + 1,
                meta_base,
            )
            print(f"  checkpoint idx={idx+1} (n_ok={n_samples_ok})", flush=True)

        if idx < 3:
            print(f"    sample {idx} wall={time.time()-t0:.2f}s", flush=True)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if n_samples_ok == 0:
        print("No successful samples; nothing saved.", flush=True)
        return

    _finalize_outputs(
        out_dir,
        ckpt_path,
        sum_p_bins,
        sum_o_bins,
        counts_bins,
        edges,
        brier_ss,
        brier_n,
        n_samples_ok,
        failed,
        meta_base,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Neighbourhood reliability — RainUNet++ / PrecipDiff / UKV vs Nimrod"
    )
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=["unetpp", "precipdiff", "ukv"],
    )
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--checkpoint_every", type=int, default=200)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", action="store_false", dest="resume")
    parser.add_argument("--threshold_mm_h", type=float, default=4.0)
    parser.add_argument("--neighbourhood_km", type=float, default=100.0)
    parser.add_argument(
        "--grid_spacing_km",
        type=float,
        default=1.0,
        help="Nimrod/OSGB grid spacing in km (kernel size from neighbourhood_km).",
    )
    parser.add_argument("--n_bins", type=int, default=10)
    parser.add_argument(
        "--brier_subsample",
        type=int,
        default=None,
        help="Optional random pixel cap per sample for Brier term.",
    )

    parser.add_argument("--unet_checkpoint", type=str, default=DEFAULT_UNETPP_CHECKPOINT)
    parser.add_argument("--diffusion_checkpoint", type=str, default=DEFAULT_DIFFUSION_CHECKPOINT)
    parser.add_argument(
        "--regression_checkpoint",
        type=str,
        default=DEFAULT_UNETPP_CHECKPOINT,
        help="Regression weights for PrecipDiff (default same as RAPSD/CRPS).",
    )

    parser.add_argument("--in_channels", type=int, default=54)
    parser.add_argument("--out_channels", type=int, default=1)
    parser.add_argument("--base_channels", type=int, default=48)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--img_resolution", type=int, nargs=2, default=[1372, 1012])
    parser.add_argument("--lr_resolution", type=int, nargs=2, default=[50, 57])
    parser.add_argument("--sigma_data", type=float, default=0.5)
    parser.add_argument(
        "--hr_mean_conditioning",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="PrecipDiff TEDM: default on (same as run_rapsd_precipdiff).",
    )

    parser.add_argument("--num_steps", type=int, default=32)
    parser.add_argument("--sigma_min", type=float, default=0.002)
    parser.add_argument("--sigma_max", type=float, default=80.0)
    parser.add_argument("--base_seed", type=int, default=42)
    parser.add_argument(
        "--n_ensemble",
        type=int,
        default=4,
        help="PrecipDiff: stochastic ensemble size for exceedance probability.",
    )

    parser.add_argument("--mask_path", type=str, default=MASK_PATH_DEFAULT)

    parser.add_argument("--test_data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--ukv_data_dir", type=str, default=DEFAULT_UKV_DATA_DIR)
    parser.add_argument("--tplus", type=int, default=None, choices=[0, 6])

    args = parser.parse_args()
    args.img_resolution = tuple(args.img_resolution)
    args.lr_resolution = tuple(args.lr_resolution)

    if args.method == "ukv" and args.tplus is None:
        parser.error("--method ukv requires --tplus 0 or --tplus 6")

    method_tag = f"ukv_t{args.tplus}" if args.method == "ukv" else args.method
    out_root = Path(args.output_dir) if args.output_dir else SCRIPT_DIR / "reliability_outputs"
    out_dir = out_root / method_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "reliability_checkpoint.npz"

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    mask_path = Path(args.mask_path)
    if not mask_path.is_file():
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    print(f"method={args.method} device={device} -> {out_dir}", flush=True)

    if args.method == "ukv":
        run_ukv_reliability(
            test_data_dir=args.test_data_dir,
            ukv_data_dir=args.ukv_data_dir,
            tplus=args.tplus,
            mask_path=mask_path,
            out_dir=out_dir,
            ckpt_path=ckpt_path,
            resume=args.resume,
            checkpoint_every=args.checkpoint_every,
            max_samples=args.max_samples,
            threshold_mm_h=args.threshold_mm_h,
            neighbourhood_km=args.neighbourhood_km,
            grid_spacing_km=args.grid_spacing_km,
            n_bins=args.n_bins,
            brier_subsample=args.brier_subsample,
        )
        return

    run_unetpp_or_precipdiff_reliability(
        method=args.method,
        data_dir=args.data_dir,
        split=args.split,
        mask_path=mask_path,
        out_dir=out_dir,
        ckpt_path=ckpt_path,
        device=device,
        resume=args.resume,
        checkpoint_every=args.checkpoint_every,
        max_samples=args.max_samples,
        threshold_mm_h=args.threshold_mm_h,
        neighbourhood_km=args.neighbourhood_km,
        grid_spacing_km=args.grid_spacing_km,
        n_bins=args.n_bins,
        brier_subsample=args.brier_subsample,
        unet_checkpoint=args.unet_checkpoint,
        diffusion_checkpoint=args.diffusion_checkpoint,
        regression_checkpoint=args.regression_checkpoint,
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        base_channels=args.base_channels,
        depth=args.depth,
        img_resolution=args.img_resolution,
        lr_resolution=args.lr_resolution,
        sigma_data=args.sigma_data,
        hr_mean_conditioning=args.hr_mean_conditioning,
        num_steps=args.num_steps,
        sigma_min=args.sigma_min,
        sigma_max=args.sigma_max,
        base_seed=args.base_seed,
        n_ensemble=args.n_ensemble,
    )


if __name__ == "__main__":
    main()
