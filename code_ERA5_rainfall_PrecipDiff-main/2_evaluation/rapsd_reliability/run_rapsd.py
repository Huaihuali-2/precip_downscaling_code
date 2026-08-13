#!/usr/bin/env python3
"""
Compute RAPSD (radially averaged PSD) for RainUNet++ (regression), PrecipDiff (tedm ν5
diffusion), UKV precipitation, or Nimrod observations (HDF5 `targets`) on the NIMROD OSGB grid.

- Fields are masked with nimrod_missing_mask (missing=True → zero weight).
- Model outputs / targets follow Nimrod sqrt normalization in HDF5; spectra use mm/h
  after inverse transform (same as calculate-FSS / calculate_SSIM_and_CRPS).

Requires 1_model/ on PYTHONPATH (dataset, lightweight_corrdiff) and local checkpoints/data.

Examples:
  python run_rapsd.py --method unetpp --device cuda
  python run_rapsd.py --method precipdiff --device cuda
  python run_rapsd.py --method ukv --tplus 0
  python run_rapsd.py --method nimrod --device cpu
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

from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

SCRIPT_DIR = Path(__file__).resolve().parent
CORRDIFF_DIR = _ROOT
SCRATCH_DIR = CORRDIFF_DIR.parent

sys.path.insert(0, str(SCRIPT_DIR))

from calculate_fss import load_diffusion_model  # noqa: E402
from model_io import load_regression_model  # noqa: E402
from lightweight_corrdiff import edm_sampler  # noqa: E402
from dataset import CorrDiffDataset  # noqa: E402

from rapsd_core import rapsd_1d, rapsd_radial_freq  # noqa: E402

# ---------------------------------------------------------------------------
# Defaults (aligned with run_ssim_crps_unetpp.sh / run_ssim_crps_tedm_nu5.sh)
# ---------------------------------------------------------------------------
MASK_PATH_DEFAULT = str(CORRDIFF_DIR / "evaluation_mask" / "nimrod_missing_mask.npy")
DEFAULT_DATA_DIR = "/path/to/qpe_dataset"
DEFAULT_UKV_DATA_DIR = "/path/to/ukv_precipitation"

DEFAULT_UNETPP_CHECKPOINT = str(
    CORRDIFF_DIR / "checkpoints" / "best_regression_model.pth"
)
DEFAULT_DIFFUSION_CHECKPOINT = str(
    CORRDIFF_DIR
    / "checkpoints_diffusion_v2_tedm_nu5"
    / "best_diffusion_v2.pth"
)

SQRT_MIN = 0.0
SQRT_MAX = 181.01657104492188

TARGET_HEIGHT = 1372
TARGET_WIDTH = 1012


def denormalize_nimrod_np(x: np.ndarray) -> np.ndarray:
    """[-1, 1] Nimrod normalization → mm/h (numpy)."""
    sqrt_data = np.maximum((x + 1.0) / 2.0 * (SQRT_MAX - SQRT_MIN) + SQRT_MIN, 0.0)
    return (sqrt_data ** 2) / 32.0


def align_valid_mask(valid_mask: Optional[np.ndarray], H: int, W: int) -> np.ndarray:
    if valid_mask is None:
        return np.ones((H, W), dtype=bool)
    mH, mW = valid_mask.shape
    if mH == H and mW == W:
        return valid_mask
    out = np.ones((H, W), dtype=bool)
    out[: min(mH, H), : min(mW, W)] = valid_mask[: min(mH, H), : min(mW, W)]
    return out


def load_missing_mask(mask_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Returns missing_mask (bool True=missing), valid_mask."""
    missing = np.load(mask_path).astype(bool)
    if missing.shape != (TARGET_HEIGHT, TARGET_WIDTH):
        if missing.shape == (TARGET_WIDTH, TARGET_HEIGHT):
            missing = missing.T
        else:
            raise ValueError(
                f"Mask shape {missing.shape}, expected ({TARGET_HEIGHT}, {TARGET_WIDTH})"
            )
    valid = ~missing
    return missing, valid


def save_checkpoint(
    path: Path,
    rapsd_sum: np.ndarray,
    n_accum: int,
    next_idx: int,
    meta: dict,
) -> None:
    np.savez(
        str(path),
        rapsd_sum=rapsd_sum,
        n_accum=np.array([n_accum], dtype=np.int64),
        next_idx=np.array([next_idx], dtype=np.int64),
        meta_json=np.array([json.dumps(meta)], dtype=object),
    )


def load_checkpoint(path: Path):
    z = np.load(str(path), allow_pickle=True)
    meta = json.loads(str(z["meta_json"][0]))
    return (
        z["rapsd_sum"].astype(np.float64),
        int(z["n_accum"][0]),
        int(z["next_idx"][0]),
        meta,
    )


class _ModelArgs:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def sample_precipdiff_mmh(
    model,
    img_lr: torch.Tensor,
    device: torch.device,
    num_steps: int,
    sigma_min: float,
    sigma_max: float,
    seed: Optional[int],
) -> np.ndarray:
    """Single EDM sample → (H, W) mm/h on CPU."""
    with torch.no_grad():
        y_mean = model.regression_step(img_lr)
        cond = model._build_condition(img_lr, y_mean)
        B = img_lr.shape[0]
        h_hr, w_hr = model.img_resolution
        out_ch = model.regression_net.out_channels
        shape = (B, out_ch, h_hr, w_hr)
        residual = edm_sampler(
            diffusion_net=model.diffusion_net,
            condition=cond,
            shape=shape,
            num_steps=num_steps,
            sigma_min=sigma_min,
            sigma_max=sigma_max,
            device=device,
            seed=seed,
        )
        pred = y_mean + residual
        del residual, cond, y_mean
    pred_np = pred[0, 0].detach().cpu().numpy().astype(np.float64)
    del pred
    return denormalize_nimrod_np(pred_np)


def run_unetpp_mmh(model, img_lr: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        y_pred = model.regression_step(img_lr)
    pred_np = y_pred[0, 0].detach().cpu().numpy().astype(np.float64)
    del y_pred
    return denormalize_nimrod_np(pred_np)


def accumulate_field(
    field_hw: np.ndarray,
    valid_f64: np.ndarray,
    rapsd_sum: Optional[np.ndarray],
    out_dir: Path,
    meta_base: dict,
    d_km: float,
) -> np.ndarray:
    """Apply mask, compute RAPSD, accumulate and return updated rapsd_sum."""
    min_h = min(field_hw.shape[0], valid_f64.shape[0])
    min_w = min(field_hw.shape[1], valid_f64.shape[1])
    field = field_hw[:min_h, :min_w].astype(np.float64, copy=False) * valid_f64[:min_h, :min_w]
    field = np.nan_to_num(field, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    fh, fw = int(field.shape[0]), int(field.shape[1])
    spec, r_bins = rapsd_1d(field)
    del field

    if rapsd_sum is None:
        rapsd_sum = spec.copy()
        l_fft = max(fh, fw)
        freq_1d = rapsd_radial_freq(l_fft, d=d_km)
        np.save(out_dir / "radial_bin_index.npy", r_bins.astype(np.int32))
        np.save(out_dir / "freq_1d_cycles_per_unit.npy", freq_1d)
        meta_base["field_shape_cropped"] = [fh, fw]
        meta_base["l_max_m_n"] = l_fft
        meta_base["rapsd_length"] = int(len(spec))
    elif len(spec) != len(rapsd_sum):
        raise RuntimeError(
            f"Inconsistent RAPSD length: got {len(spec)} vs {len(rapsd_sum)}"
        )
    else:
        rapsd_sum = rapsd_sum + spec
    return rapsd_sum


def _save_results(
    out_dir: Path,
    ckpt_path: Path,
    rapsd_sum: np.ndarray,
    n_accum: int,
    failed: int,
    meta_base: dict,
) -> None:
    """Save mean RAPSD, raw sum, sample count and metadata; remove checkpoint."""
    mean_spec = (rapsd_sum / float(n_accum)).astype(np.float64)
    np.save(out_dir / "rapsd_mean.npy", mean_spec)
    np.save(out_dir / "rapsd_sum.npy", rapsd_sum)
    np.save(out_dir / "rapsd_n_samples.npy", np.array([n_accum], dtype=np.int64))
    meta_out = dict(meta_base)
    meta_out["n_samples_accumulated"] = n_accum
    meta_out["n_failed"] = failed
    with open(out_dir / "meta.json", "w") as f:
        json.dump(meta_out, f, indent=2)
    if ckpt_path.is_file():
        try:
            ckpt_path.unlink()
        except OSError:
            pass
    print(f"Done. mean RAPSD saved to {out_dir}/rapsd_mean.npy (n={n_accum})", flush=True)




def run_ukv_loop(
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
    grid_spacing_km: Optional[float],
    d_km: float,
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

    missing_mask, valid_mask_full = load_missing_mask(str(mask_path))
    print(
        f"Mask loaded: shape={missing_mask.shape}, missing_frac={missing_mask.mean():.4f}",
        flush=True,
    )
    valid_f64 = valid_mask_full.astype(np.float64)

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
    meta_base = {
        "method": f"ukv_t{tplus}",
        "test_data_dir": test_data_dir,
        "ukv_data_dir": ukv_data_dir,
        "tplus": tplus,
        "mask_path": str(mask_path),
        "grid_spacing_km": grid_spacing_km,
        "target_shape_nopad": [TARGET_HEIGHT, TARGET_WIDTH],
    }

    rapsd_sum: Optional[np.ndarray] = None
    n_accum = 0
    start_idx = 0
    if resume and ckpt_path.is_file():
        try:
            rapsd_sum, n_accum, start_idx, loaded_meta = load_checkpoint(ckpt_path)
            if loaded_meta.get("method") != meta_base["method"]:
                raise ValueError("checkpoint method mismatch")
            print(f"Resumed: n_accum={n_accum}, next_idx={start_idx}", flush=True)
        except Exception as e:
            print(f"Checkpoint load failed ({e}), starting fresh.", flush=True)
            rapsd_sum, n_accum, start_idx = None, 0, 0

    ukv_cache: dict = {}
    success = 0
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
                        f"  sample {linear_idx}/{total_samples} ok={success} fail={failed}",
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
                        ukv_mmh = reproject_ukv_to_osgb(
                            ukv_mmh, coords, coord_info
                        )
                        ukv_mmh = np.maximum(ukv_mmh.astype(np.float64), 0.0)
                        ukv_cache[cache_key] = ukv_mmh

                    rapsd_sum = accumulate_field(
                        ukv_mmh, valid_f64, rapsd_sum, out_dir, meta_base, d_km
                    )
                    n_accum += 1
                    success += 1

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
                    and n_accum > 0
                    and rapsd_sum is not None
                ):
                    save_checkpoint(
                        ckpt_path, rapsd_sum, n_accum, linear_idx, meta_base
                    )
                    print(
                        f"  checkpoint saved at idx={linear_idx} (n_accum={n_accum})",
                        flush=True,
                    )

    return rapsd_sum, n_accum, failed, meta_base


def main():
    parser = argparse.ArgumentParser(description="RAPSD — RainUNet++ / PrecipDiff / UKV / Nimrod obs")
    parser.add_argument(
        "--method",
        type=str,
        required=True,
        choices=["unetpp", "unet", "precipdiff", "corrdiff", "ukv", "nimrod"],
        help="unet/unetpp = regression; corrdiff/precipdiff = tedm diffusion + regression; nimrod = HDF5 targets (obs)",
    )
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--checkpoint_every", type=int, default=200)
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--no_resume", action="store_false", dest="resume")
    parser.add_argument(
        "--grid_spacing_km",
        type=float,
        default=None,
        help="If set, freq axis uses physical spacing d (km)",
    )

    parser.add_argument("--unet_checkpoint", type=str, default=DEFAULT_UNETPP_CHECKPOINT)
    parser.add_argument(
        "--diffusion_checkpoint", type=str, default=DEFAULT_DIFFUSION_CHECKPOINT
    )
    parser.add_argument(
        "--regression_checkpoint",
        type=str,
        default=DEFAULT_UNETPP_CHECKPOINT,
        help="Regression weights for PrecipDiff (same default as SSIM/CRPS tedm nu5)",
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
        help="PrecipDiff tedm ν5: enabled by default (consistent with calculate_crps.py); can be disabled with --no-hr_mean_conditioning",
    )

    parser.add_argument("--num_steps", type=int, default=32)
    parser.add_argument("--sigma_min", type=float, default=0.002)
    parser.add_argument("--sigma_max", type=float, default=80.0)
    parser.add_argument("--base_seed", type=int, default=42)

    parser.add_argument("--mask_path", type=str, default=MASK_PATH_DEFAULT)

    parser.add_argument("--test_data_dir", type=str, default=DEFAULT_DATA_DIR)
    parser.add_argument("--ukv_data_dir", type=str, default=DEFAULT_UKV_DATA_DIR)
    parser.add_argument("--tplus", type=int, default=None, choices=[0, 6])

    args = parser.parse_args()
    args.img_resolution = tuple(args.img_resolution)
    args.lr_resolution = tuple(args.lr_resolution)

    method = args.method
    if method == "unet":
        method = "unetpp"
    if method == "corrdiff":
        method = "precipdiff"

    if method == "ukv" and args.tplus is None:
        parser.error("--method ukv requires --tplus 0 or --tplus 6")

    out_tag = f"ukv_t{args.tplus}" if method == "ukv" else method
    out_root = Path(args.output_dir) if args.output_dir else SCRIPT_DIR / "rapsd_outputs"
    out_dir = out_root / out_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "rapsd_checkpoint.npz"

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    d_km = args.grid_spacing_km if args.grid_spacing_km is not None else 1.0

    mask_path = Path(args.mask_path)
    if not mask_path.is_file():
        raise FileNotFoundError(f"Mask not found: {mask_path}")

    print(f"method={method} device={device}", flush=True)
    print(f"output -> {out_dir}", flush=True)

    if method == "ukv":
        rapsd_sum, n_accum, failed, meta_base = run_ukv_loop(
            test_data_dir=args.test_data_dir,
            ukv_data_dir=args.ukv_data_dir,
            tplus=args.tplus,
            mask_path=mask_path,
            out_dir=out_dir,
            ckpt_path=ckpt_path,
            resume=args.resume,
            checkpoint_every=args.checkpoint_every,
            max_samples=args.max_samples,
            grid_spacing_km=args.grid_spacing_km,
            d_km=d_km,
        )
        if rapsd_sum is None or n_accum == 0:
            print("No successful samples; nothing saved.", flush=True)
            return
        _save_results(out_dir, ckpt_path, rapsd_sum, n_accum, failed, meta_base)
        return

    if method == "nimrod":
        _, valid_mask_full = load_missing_mask(str(mask_path))
        print(
            f"Mask loaded: shape={valid_mask_full.shape}, "
            f"missing_frac={(~valid_mask_full).mean():.4f}",
            flush=True,
        )

        dataset = CorrDiffDataset(args.data_dir, split=args.split)
        n_total = len(dataset)
        if args.max_samples is not None:
            n_total = min(n_total, args.max_samples)

        loader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=4,
            pin_memory=False,
        )

        Ht, Wt = args.img_resolution
        cur_valid_f64 = align_valid_mask(valid_mask_full, Ht, Wt).astype(np.float64)

        meta_base = {
            "method": "nimrod",
            "data_dir": args.data_dir,
            "split": args.split,
            "mask_path": str(mask_path),
            "grid_spacing_km": args.grid_spacing_km,
            "note": "RAPSD from HDF5 targets, denormalized to mm/h (same as model metrics)",
        }
        meta_base["target_shape_nopad"] = [Ht, Wt]

        rapsd_sum: Optional[np.ndarray] = None
        n_accum = 0
        start_idx = 0

        if args.resume and ckpt_path.is_file():
            try:
                rapsd_sum, n_accum, start_idx, loaded_meta = load_checkpoint(ckpt_path)
                if loaded_meta.get("method") != "nimrod":
                    raise ValueError("checkpoint method mismatch")
                print(f"Resumed: n_accum={n_accum}, next_idx={start_idx}", flush=True)
            except Exception as e:
                print(f"Checkpoint load failed ({e}), starting fresh.", flush=True)
                rapsd_sum, n_accum, start_idx = None, 0, 0

        success = 0
        failed = 0

        for idx, (img_clean, img_lr) in enumerate(loader):
            if idx >= n_total:
                break
            if idx < start_idx:
                del img_clean, img_lr
                continue
            del img_lr

            if idx % 50 == 0 or idx < 5:
                print(f"  sample {idx}/{n_total} ok={success} fail={failed}", flush=True)
            t0 = time.time()
            try:
                target_np = (
                    img_clean[0, 0].detach().cpu().numpy().astype(np.float64)
                )
                del img_clean
                field_mmh = denormalize_nimrod_np(target_np)
                del target_np

                rapsd_sum = accumulate_field(
                    field_mmh, cur_valid_f64, rapsd_sum, out_dir, meta_base, d_km
                )
                del field_mmh
                n_accum += 1
                success += 1

            except Exception as e:
                failed += 1
                if failed <= 5:
                    print(f"  sample {idx} failed: {e}", flush=True)
                gc.collect()

            if (idx + 1) % 200 == 0:
                gc.collect()

            if (
                args.checkpoint_every > 0
                and (idx + 1) % args.checkpoint_every == 0
                and n_accum > 0
                and rapsd_sum is not None
            ):
                save_checkpoint(ckpt_path, rapsd_sum, n_accum, idx + 1, meta_base)
                print(f"  checkpoint saved at idx={idx+1} (n_accum={n_accum})", flush=True)

            if idx < 3:
                print(f"    sample {idx} wall={time.time()-t0:.2f}s", flush=True)

        gc.collect()

        if rapsd_sum is None or n_accum == 0:
            print("No successful samples; nothing saved.", flush=True)
            return
        _save_results(out_dir, ckpt_path, rapsd_sum, n_accum, failed, meta_base)
        return

    _, valid_mask_full = load_missing_mask(str(mask_path))
    print(
        f"Mask loaded: shape={valid_mask_full.shape}, "
        f"missing_frac={(~valid_mask_full).mean():.4f}",
        flush=True,
    )

    dataset = CorrDiffDataset(args.data_dir, split=args.split)
    n_total = len(dataset)
    if args.max_samples is not None:
        n_total = min(n_total, args.max_samples)

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4,
        pin_memory=(device.type == "cuda"),
    )

    regression_ckpt = (
        args.unet_checkpoint if method == "unetpp" else args.regression_checkpoint
    )

    model = None
    if method == "unetpp":
        print(f"Loading RainUNet++ : {regression_ckpt}", flush=True)
        model = load_regression_model(regression_ckpt, device, args)
    else:
        print(f"Loading PrecipDiff diffusion: {args.diffusion_checkpoint}", flush=True)
        print(f"  regression: {regression_ckpt}", flush=True)
        margs = _ModelArgs(
            regression_checkpoint=regression_ckpt,
            in_channels=args.in_channels,
            out_channels=args.out_channels,
            base_channels=args.base_channels,
            depth=args.depth,
            img_resolution=args.img_resolution,
            lr_resolution=args.lr_resolution,
            hr_mean_conditioning=args.hr_mean_conditioning,
            sigma_data=args.sigma_data,
        )
        model = load_diffusion_model(args.diffusion_checkpoint, device, margs)

    Ht, Wt = args.img_resolution
    cur_valid_f64 = align_valid_mask(valid_mask_full, Ht, Wt).astype(np.float64)

    meta_base = {
        "method": method,
        "data_dir": args.data_dir,
        "split": args.split,
        "mask_path": str(mask_path),
        "grid_spacing_km": args.grid_spacing_km,
        "diffusion_checkpoint": args.diffusion_checkpoint
        if method == "precipdiff"
        else None,
        "regression_checkpoint": regression_ckpt,
        "num_steps": args.num_steps if method == "precipdiff" else None,
        "sigma_min": args.sigma_min if method == "precipdiff" else None,
        "sigma_max": args.sigma_max if method == "precipdiff" else None,
        "hr_mean_conditioning": args.hr_mean_conditioning,
    }
    meta_base["target_shape_nopad"] = [Ht, Wt]

    rapsd_sum: Optional[np.ndarray] = None
    n_accum = 0
    start_idx = 0

    if args.resume and ckpt_path.is_file():
        try:
            rapsd_sum, n_accum, start_idx, loaded_meta = load_checkpoint(ckpt_path)
            if loaded_meta.get("method") != method:
                raise ValueError("checkpoint method mismatch")
            print(f"Resumed: n_accum={n_accum}, next_idx={start_idx}", flush=True)
        except Exception as e:
            print(f"Checkpoint load failed ({e}), starting fresh.", flush=True)
            rapsd_sum, n_accum, start_idx = None, 0, 0

    success = 0
    failed = 0

    for idx, (img_clean, img_lr) in enumerate(loader):
        if idx >= n_total:
            break
        if idx < start_idx:
            del img_clean, img_lr
            continue

        if idx % 50 == 0 or idx < 5:
            print(f"  sample {idx}/{n_total} ok={success} fail={failed}", flush=True)
        t0 = time.time()
        try:
            img_lr = img_lr.to(device)
            del img_clean

            if method == "unetpp":
                pred_mmh = run_unetpp_mmh(model, img_lr)
            else:
                seed_i = args.base_seed + idx
                pred_mmh = sample_precipdiff_mmh(
                    model,
                    img_lr,
                    device,
                    args.num_steps,
                    args.sigma_min,
                    args.sigma_max,
                    seed_i,
                )
            del img_lr

            rapsd_sum = accumulate_field(
                pred_mmh, cur_valid_f64, rapsd_sum, out_dir, meta_base, d_km
            )
            del pred_mmh
            n_accum += 1
            success += 1

        except Exception as e:
            failed += 1
            if failed <= 5:
                print(f"  sample {idx} failed: {e}", flush=True)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if (idx + 1) % 200 == 0:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if (
            args.checkpoint_every > 0
            and (idx + 1) % args.checkpoint_every == 0
            and n_accum > 0
            and rapsd_sum is not None
        ):
            save_checkpoint(ckpt_path, rapsd_sum, n_accum, idx + 1, meta_base)
            print(f"  checkpoint saved at idx={idx+1} (n_accum={n_accum})", flush=True)

        if idx < 3:
            print(f"    sample {idx} wall={time.time()-t0:.2f}s", flush=True)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if rapsd_sum is None or n_accum == 0:
        print("No successful samples; nothing saved.", flush=True)
        return
    _save_results(out_dir, ckpt_path, rapsd_sum, n_accum, failed, meta_base)


if __name__ == "__main__":
    main()
