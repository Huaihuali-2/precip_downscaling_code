"""Calculate precipitation distribution histogram only for Diffusion v2 and save .npy

Histograms from other methods (NIMROD/UNet++/UKV) already have ready-made results and do not need to be recalculated.
This script only loads the Diffusion model and performs inference on all test samples.
Accumulate histograms after denormalization, and finally save Diffusion_hist_counts.npy / Diffusion_pdf.npy, etc."""

import sys
import gc
import traceback
from typing import Optional
from pathlib import Path
# Ensure 1_model and evaluation helpers are importable
_ROOT = Path(__file__).resolve().parents[2]
_EVAL = _ROOT / "2_evaluation"
sys.path.insert(0, str(_ROOT / "1_model"))
sys.path.insert(0, str(_EVAL / "common"))
sys.path.insert(0, str(_EVAL / "fss"))
sys.path.insert(0, str(_EVAL / "sal"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
from tqdm import tqdm
import numpy as np
import h5py
import torch
from scipy import stats
import warnings

SCRIPT_DIR = Path(__file__).resolve().parent
CORRDIFF_DIR = _ROOT
sys.path.insert(0, str(SCRIPT_DIR))

from calculate_fss import load_diffusion_model, predict_diffusion_single_sigma

warnings.filterwarnings('ignore')

# NIMROD denormalization parameter
SQRT_MIN = 0.0
SQRT_MAX = 181.01657104492188

TARGET_HEIGHT = 1372
TARGET_WIDTH  = 1012

DEFAULT_BIN_MIN  = 0.0
DEFAULT_BIN_MAX  = 50.0
DEFAULT_NUM_BINS = 50

DEFAULT_REGRESSION_CHECKPOINT = str(CORRDIFF_DIR / "checkpoints" / "best_regression_model.pth")
DEFAULT_DIFFUSION_CHECKPOINT  = str(CORRDIFF_DIR / "checkpoints_diffusion_v2" / "best_diffusion_v2.pth")
DEFAULT_TEST_DATA_DIR = "/path/to/qpe_dataset"
DEFAULT_MASK_FILE     = str(CORRDIFF_DIR / "evaluation_mask" / "nimrod_missing_mask.npy")


def denormalize_nimrod(data, sqrt_min=SQRT_MIN, sqrt_max=SQRT_MAX):
    if torch.is_tensor(data):
        sqrt_val = (data + 1.0) / 2.0 * (sqrt_max - sqrt_min) + sqrt_min
        return torch.clamp(sqrt_val ** 2 / 32.0, min=0.0)
    arr = np.asarray(data, dtype=np.float64)
    sqrt_val = (arr + 1.0) / 2.0 * (sqrt_max - sqrt_min) + sqrt_min
    return np.maximum(sqrt_val ** 2 / 32.0, 0.0)


def load_evaluation_mask(mask_path: str) -> np.ndarray:
    mask = np.load(Path(mask_path))
    if mask.shape == (TARGET_WIDTH, TARGET_HEIGHT):
        mask = mask.T
    elif mask.shape != (TARGET_HEIGHT, TARGET_WIDTH):
        raise ValueError(f"Mask shape {mask.shape} != expected ({TARGET_HEIGHT}, {TARGET_WIDTH})")
    if mask.dtype != bool:
        mask = mask.astype(bool)
    evaluation_mask = ~mask
    valid_cnt = int(evaluation_mask.sum())
    total_cnt = evaluation_mask.size
    print(f"Mask: shape={evaluation_mask.shape}, "
          f"valid={valid_cnt:,} ({valid_cnt/total_cnt:.1%})")
    return evaluation_mask


def accumulate_histogram(values, bins, hist_counts, zero_counter, max_tracker, clipped_counter):
    valid = np.isfinite(values)
    flat = values[valid].ravel()
    if flat.size == 0:
        return
    max_tracker[0] = max(max_tracker[0], float(flat.max()))
    zero_counter[0] += int((flat <= 0.0).sum())
    pos = flat[flat > 0.0]
    del flat
    if pos.size == 0:
        return
    clipped_counter[0] += int((pos > bins[-1]).sum())
    pos = np.clip(pos, bins[0], bins[-1])
    h, _ = np.histogram(pos, bins=bins)
    hist_counts += h
    del pos, h


CHECKPOINT_INTERVAL = 3000


def peek_student_t_nu_from_checkpoint(checkpoint_path: str) -> float:
    """Read student_t_nu(t-EDM) in diffusion checkpoint; default is 0."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    nu = float(ckpt.get("student_t_nu", 0.0))
    del ckpt
    return nu


def compute_diffusion_histogram(
    regression_checkpoint: str,
    diffusion_checkpoint: str,
    test_data_dir: str,
    mask_file: str,
    output_dir: str,
    run_name: str = "Diffusion",
    bin_min: float = DEFAULT_BIN_MIN,
    bin_max: float = DEFAULT_BIN_MAX,
    num_bins: int = DEFAULT_NUM_BINS,
    max_samples: int = None,
    device: str = "cuda",
    in_channels: int = 54,
    out_channels: int = 1,
    base_channels: int = 48,
    depth: int = 3,
    img_resolution=(1372, 1012),
    lr_resolution=(50, 57),
    hr_mean_conditioning: bool = True,
    P_mean: float = -2.0,
    P_std: float = 1.0,
    sigma_min: float = 0.02,
    inference_seed: int = 42,
    student_t_nu: Optional[float] = None,
    num_steps: int = 32,
    ensemble_size: int = 1,
    sigma_max: float = 80.0,
):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if student_t_nu is None:
        student_t_nu = peek_student_t_nu_from_checkpoint(diffusion_checkpoint)
        print(f"  student_t_nu = {student_t_nu}(Read from checkpoint; 0 if no key)")
    else:
        print(f"  student_t_nu = {student_t_nu}(specified on the command line)")

    print("=" * 60)
    print(f"Diffusion-only histogram calculation [{run_name}]")
    print("=" * 60)
    print(f"Regression: {regression_checkpoint}")
    print(f"Diffusion:  {diffusion_checkpoint}")
    print(f"Run name:   {run_name}")
    print(f"Test data:  {test_data_dir}")
    print(f"Mask:       {mask_file}")
    print(f"Output:     {output_dir}")
    print(f"Device:     {device}")
    print("=" * 60)

    evaluation_mask = load_evaluation_mask(mask_file)

    test_dir = Path(test_data_dir)
    test_files = sorted(test_dir.glob("qpe_test_part*.h5"))
    if not test_files:
        raise FileNotFoundError(f"No test files: {test_data_dir}")

    file_indices = []
    total_samples = 0
    for f in test_files:
        with h5py.File(f, 'r') as hf:
            n = hf['targets'].shape[0]
            file_indices.append((total_samples, total_samples + n, f))
            total_samples += n
    if max_samples:
        total_samples = min(total_samples, max_samples)
    print(f"Total samples: {total_samples}")

    bins        = np.linspace(bin_min, bin_max, num_bins + 1)
    bin_centers = (bins[:-1] + bins[1:]) / 2.0
    bin_widths  = np.full(num_bins, (bin_max - bin_min) / num_bins)
    print(f"Bins: [{bin_min}, {bin_max}] mm/h, {num_bins} bins, width={bin_widths[0]:.2f}")

    hist_data = {
        "hist":      np.zeros(num_bins, dtype=np.int64),
        "n_zero":    np.array([0], dtype=np.int64),
        "max_value": np.array([0.0], dtype=np.float64),
        "n_clipped": np.array([0], dtype=np.int64),
    }

    torch.backends.cudnn.benchmark = True
    print("\nLoading Diffusion model...")
    model_args = argparse.Namespace(
        in_channels=in_channels, out_channels=out_channels,
        base_channels=base_channels, depth=depth,
        img_resolution=img_resolution, lr_resolution=lr_resolution,
        hr_mean_conditioning=hr_mean_conditioning,
        regression_checkpoint=regression_checkpoint,
    )
    diffusion_model = load_diffusion_model(diffusion_checkpoint, device, model_args)

    z_med = stats.norm.ppf(0.5)
    inference_sigma = max(float(np.exp(P_mean + P_std * z_med)), sigma_min)
    print(f"inference sigma (legacy indicator) ={inference_sigma:.4f}")
    print(f"  EDM: num_steps={num_steps}, ensemble_size={ensemble_size}, sigma_max={sigma_max}")

    PRINT_N = 5
    print(f"\nProcessing (first {PRINT_N} samples verbose)...")
    pbar = tqdm(total=total_samples, desc="Diffusion hist", unit="sample")
    ok_diff = 0

    for file_start, file_end, file_path in file_indices:
        if file_start >= total_samples:
            break
        actual_end = min(file_end, total_samples)

        with h5py.File(file_path, 'r') as f:
            for local_idx in range(actual_end - file_start):
                idx = file_start + local_idx
                verbose = (idx < PRINT_N)

                try:
                    nimrod_norm = np.array(f['targets'][local_idx])
                    inputs_norm = np.array(f['inputs'][local_idx])
                except Exception as e:
                    if verbose:
                        print(f"\n[sample {idx}] read error: {e}")
                    pbar.update(1)
                    continue

                try:
                    nimrod_mmh = denormalize_nimrod(nimrod_norm)
                    sample_mask = np.isfinite(nimrod_mmh) & evaluation_mask

                    img_lr = torch.from_numpy(inputs_norm).float().unsqueeze(0).to(device)

                    with torch.inference_mode():
                        out_diff = predict_diffusion_single_sigma(
                            diffusion_model,
                            img_lr,
                            device,
                            inference_sigma,
                            P_mean,
                            P_std,
                            True,
                            inference_seed,
                            ensemble_size=ensemble_size,
                            sigma_max=sigma_max,
                            num_steps=num_steps,
                            student_t_nu=student_t_nu,
                        )
                    out_np = out_diff.detach().cpu().numpy()
                    if out_np.ndim == 4:
                        out_np = out_np[0, 0]
                    elif out_np.ndim == 3:
                        out_np = out_np[0]
                    del out_diff, img_lr

                    pred_diff = denormalize_nimrod(out_np)
                    del out_np

                    min_h = min(pred_diff.shape[0], sample_mask.shape[0])
                    min_w = min(pred_diff.shape[1], sample_mask.shape[1])
                    pred_diff = pred_diff[:min_h, :min_w]
                    sm = sample_mask[:min_h, :min_w]

                    if verbose:
                        vd = pred_diff[sm & np.isfinite(pred_diff)]
                        if vd.size > 0:
                            print(f"  [sample {idx}] min={vd.min():.4f} max={vd.max():.4f} "
                                  f"mean={vd.mean():.4f} P99={np.percentile(vd, 99):.4f} mm/h")
                        del vd

                    diff_valid = np.where(sm, pred_diff, np.nan)
                    accumulate_histogram(
                        diff_valid, bins,
                        hist_data["hist"], hist_data["n_zero"],
                        hist_data["max_value"], hist_data["n_clipped"],
                    )
                    ok_diff += 1
                    del pred_diff, diff_valid, nimrod_mmh, nimrod_norm, inputs_norm, sample_mask

                except Exception as e:
                    print(f"\n[sample {idx}] error: {type(e).__name__}: {e}")
                    traceback.print_exc()
                    gc.collect()
                    if device == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()

                if (idx + 1) % 50 == 0:
                    gc.collect()
                    if device == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()

                if (idx + 1) % CHECKPOINT_INTERVAL == 0:
                    ckpt_dir = output_dir / "checkpoints"
                    ckpt_dir.mkdir(exist_ok=True)
                    np.savez_compressed(
                        ckpt_dir / f"checkpoint_{idx+1:06d}.npz",
                        sample_idx=np.array([idx + 1]),
                        bins=bins, bin_centers=bin_centers, bin_widths=bin_widths,
                        **{f"{run_name}_hist":      hist_data["hist"].copy()},
                        **{f"{run_name}_n_zero":    hist_data["n_zero"].copy()},
                        **{f"{run_name}_max_value": hist_data["max_value"].copy()},
                        **{f"{run_name}_n_clipped": hist_data["n_clipped"].copy()},
                        ok_diff=np.array([ok_diff]),
                    )
                    print(f"\n  Checkpoint saved ({idx+1} samples)", flush=True)

                pbar.update(1)

    pbar.close()
    print(f"\nDone: ok_diff={ok_diff}")

    # ----Save results----
    npy_dir = output_dir / "npy_data"
    npy_dir.mkdir(exist_ok=True)

    np.save(npy_dir / "bins.npy", bins)
    np.save(npy_dir / "bin_centers.npy", bin_centers)
    np.save(npy_dir / "bin_widths.npy", bin_widths)

    hist   = hist_data["hist"]
    n_zero = int(hist_data["n_zero"][0])
    n_total = int(hist.sum()) + n_zero

    if n_total == 0:
        print("WARNING: no valid pixels collected!")
        return

    pdf    = hist.astype(np.float64) / (n_total * bin_widths)
    p_zero = n_zero / n_total
    max_v  = float(hist_data["max_value"][0])
    n_clip = int(hist_data["n_clipped"][0])

    np.save(npy_dir / f"{run_name}_hist_counts.npy", hist)
    np.save(npy_dir / f"{run_name}_pdf.npy", pdf)
    meta = np.array([{
        "n_total": n_total, "n_zero": n_zero, "p_zero": p_zero,
        "max_value": max_v, "n_clipped": n_clip,
        "fraction_clipped": n_clip / n_total,
    }], dtype=object)
    np.save(npy_dir / f"{run_name}_meta.npy", meta)

    global_meta = {
        "bin_min": bin_min, "bin_max": bin_max, "bin_type": "linear_equal_width",
        "num_bins": num_bins, "total_samples": total_samples, "unit": "mm/hr",
        "mask_path": mask_file, "ok_diff": ok_diff, "run_name": run_name,
        "diffusion_checkpoint": diffusion_checkpoint,
    }
    np.save(npy_dir / f"{run_name}_global_meta.npy", np.array([global_meta], dtype=object))

    print(f"\n  [{run_name}] n_total={n_total:,}  P(R=0)={p_zero:.3f}  "
          f"max={max_v:.3f} mm/h  clipped={n_clip/n_total:.4%}")
    print(f"  Saved to: {npy_dir}")
    print("\nDone!")


def main():
    parser = argparse.ArgumentParser(description="Diffusion-only histogram")
    parser.add_argument("--regression_checkpoint", default=DEFAULT_REGRESSION_CHECKPOINT)
    parser.add_argument("--diffusion_checkpoint",  default=DEFAULT_DIFFUSION_CHECKPOINT)
    parser.add_argument("--test_data_dir",         default=DEFAULT_TEST_DATA_DIR)
    parser.add_argument("--mask_file",             default=DEFAULT_MASK_FILE)
    parser.add_argument("--output_dir",            default=str(SCRIPT_DIR / "results_diffusion_v2"))
    parser.add_argument("--run_name",              default="Diffusion",
                        help="Output file name prefix, such as Diffusion_final_checkpoint")
    parser.add_argument("--bin_min",    type=float, default=DEFAULT_BIN_MIN)
    parser.add_argument("--bin_max",    type=float, default=DEFAULT_BIN_MAX)
    parser.add_argument("--num_bins",   type=int,   default=DEFAULT_NUM_BINS)
    parser.add_argument("--max_samples",type=int,   default=None)
    parser.add_argument("--device",                default="cuda")
    parser.add_argument("--in_channels",  type=int, default=54)
    parser.add_argument("--out_channels", type=int, default=1)
    parser.add_argument("--base_channels",type=int, default=48)
    parser.add_argument("--depth",        type=int, default=3)
    parser.add_argument("--img_resolution", type=int, nargs=2, default=[1372, 1012])
    parser.add_argument("--lr_resolution",  type=int, nargs=2, default=[50, 57])
    parser.add_argument("--hr_mean_conditioning", action="store_true", default=True)
    parser.add_argument("--no_hr_mean_conditioning", action="store_false", dest="hr_mean_conditioning")
    parser.add_argument("--inference_seed", type=int,   default=42)
    parser.add_argument("--P_mean",         type=float, default=-2.0)
    parser.add_argument("--P_std",          type=float, default=1.0)
    parser.add_argument("--sigma_min",      type=float, default=0.02)
    parser.add_argument(
        "--student_t_nu",
        type=float,
        default=None,
        help="ν of t-EDM; if omitted, student_t_nu is read from diffusion checkpoint, if not, 0",
    )
    parser.add_argument("--num_steps",      type=int,   default=32,
                        help="EDM sampling steps")
    parser.add_argument("--ensemble_size", type=int,   default=1,
                        help="Multi-sample averaging (>1 is more stable but slower, alignable with FSS scripts)")
    parser.add_argument("--sigma_max",      type=float, default=80.0)

    args = parser.parse_args()
    args.img_resolution = tuple(args.img_resolution)
    args.lr_resolution  = tuple(args.lr_resolution)

    compute_diffusion_histogram(
        regression_checkpoint=args.regression_checkpoint,
        diffusion_checkpoint=args.diffusion_checkpoint,
        test_data_dir=args.test_data_dir,
        mask_file=args.mask_file,
        output_dir=args.output_dir,
        run_name=args.run_name,
        bin_min=args.bin_min,
        bin_max=args.bin_max,
        num_bins=args.num_bins,
        max_samples=args.max_samples,
        device=args.device,
        in_channels=args.in_channels,
        out_channels=args.out_channels,
        base_channels=args.base_channels,
        depth=args.depth,
        img_resolution=args.img_resolution,
        lr_resolution=args.lr_resolution,
        hr_mean_conditioning=args.hr_mean_conditioning,
        P_mean=args.P_mean,
        P_std=args.P_std,
        sigma_min=args.sigma_min,
        inference_seed=args.inference_seed,
        student_t_nu=args.student_t_nu,
        num_steps=args.num_steps,
        ensemble_size=args.ensemble_size,
        sigma_max=args.sigma_max,
    )


if __name__ == "__main__":
    main()
