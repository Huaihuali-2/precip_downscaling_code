"""Plot a precipitation histogram from a saved .npy file - side-by-side grouped histogram style.

Differences from an earlier histogram script:
  - NIMROD and the two columns of the model are grouped side by side (grouped bar) on each bin instead of translucent overlapping
  - A more concise paper style: remove top/right borders, no grid, upper left corner of legend

Usage:
    python plot_histogram.py \
        --data_dir /path/to/histogram_npy \
        --diffusion_dir /path/to/diffusion_histogram_npy \
        --cap 50 --year 2024 \
        --output intensity_histogram.png"""
from pathlib import Path
import sys
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

NIMROD_COLOR = "#4a7c8c"   # Reference picture teal/slate-blue
MODEL_COLORS = {
    "UNet++":    "#c47a3a",   # Reference picture terracotta/orange
    "Diffusion": "#8e44ad",
    "UKV_T0":    "#00bcd4",
    "UKV_T6":    "#e74c3c",
}
MODEL_DISPLAY = {
    "UNet++":    "RainUnet++",
    "Diffusion": "PrecipDiff",
    "UKV_T0":    "UKV T+0",
    "UKV_T6":    "UKV T+6",
}


def load_source(npy_dir: Path, name: str):
    hist_path = npy_dir / f"{name}_hist_counts.npy"
    meta_path = npy_dir / f"{name}_meta.npy"
    if not hist_path.exists():
        print(f"[Skip] Not found:{hist_path.name}")
        return None
    hist = np.load(hist_path).astype(np.float64)
    meta = np.load(meta_path, allow_pickle=True)[0]
    return {"hist_counts": hist, **meta}


def _style_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def plot_pair_grouped(ax,
                      nimrod: dict, model: dict,
                      model_key: str, model_display: str,
                      bin_centers: np.ndarray, bin_widths: np.ndarray,
                      cap: float, xtick_step: int):
    """Side-by-side grouped histogram: two bars per bin (NIMROD | Model)."""

    model_color = MODEL_COLORS.get(model_key, "tab:gray")
    bin_width = float(bin_widths[0])

    bin_right = bin_centers + bin_width * 0.5
    keep = bin_right < cap
    bc = bin_centers[keep]
    nim_h = nimrod["hist_counts"][keep]
    mod_h = model["hist_counts"][keep]

    # Side-by-side: Each column is approximately 45% of the bin width
    bar_w = bin_width * 0.42
    offset = bar_w * 0.55

    ax.bar(bc - offset, nim_h, width=bar_w,
           color=NIMROD_COLOR, edgecolor="none", label="NIMROD")
    ax.bar(bc + offset, mod_h, width=bar_w,
           color=model_color, edgecolor="none", label=model_display)

    ax.set_yscale("log")
    ax.set_xlabel("Rainfall Rate (mm/h)", fontsize=14, fontweight="bold")
    ax.set_ylabel("Pixel Count", fontsize=14, fontweight="bold")
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(fontsize=11, loc="upper left", frameon=False)
    _style_axis(ax)

    ax.set_xlim(-bin_width, cap + bin_width)
    step = max(1, xtick_step)
    xticks = np.arange(0, cap + 1, step).tolist()
    if xticks[-1] != cap:
        xticks.append(cap)
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(int(t)) for t in xticks], fontsize=12)


def main():
    parser = argparse.ArgumentParser(description="Side-by-side grouped bar chart style precipitation histogram")
    parser.add_argument("--data_dir", type=str,
                        default="results_unetpp_diffusion_ukv_2024_linear50")
    parser.add_argument("--diffusion_dir", type=str, default=None)
    parser.add_argument("--diffusion_key", type=str, default="Diffusion")
    parser.add_argument("--year", type=int, default=2024)
    parser.add_argument("--cap", type=float, default=50.0)
    parser.add_argument("--xtick_step", type=int, default=5,
                        help="x-axis scale interval (mm/h)")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    npy_dir = data_dir / "npy_data"
    cap = args.cap
    year = args.year

    bin_centers = np.load(npy_dir / "bin_centers.npy")
    bin_widths = np.load(npy_dir / "bin_widths.npy")

    nimrod = load_source(npy_dir, "NIMROD")
    if nimrod is None:
        raise FileNotFoundError(f"NIMROD data not found:{npy_dir}")

    model_keys = ["UNet++", "Diffusion", "UKV_T0", "UKV_T6"]
    models = {}
    for k in model_keys:
        if k == "Diffusion" and args.diffusion_dir is not None:
            diff_npy_dir = Path(args.diffusion_dir) / "npy_data"
            d = load_source(diff_npy_dir, args.diffusion_key)
            if d is not None:
                print(f"[Diffusion] Use override paths:{diff_npy_dir}/{args.diffusion_key}_*")
                models[k] = d
                continue
        d = load_source(npy_dir, k)
        if d is not None:
            models[k] = d

    if not models:
        raise RuntimeError("No model data found.")

    n_panels = len(models)
    fig, axes = plt.subplots(
        nrows=n_panels, ncols=1,
        figsize=(10, 3.8 * n_panels),
        sharex=False,
        dpi=200,
    )
    if n_panels == 1:
        axes = [axes]

    for ax, (model_key, mdata) in zip(axes, models.items()):
        display = MODEL_DISPLAY.get(model_key, model_key)
        plot_pair_grouped(ax, nimrod, mdata, model_key, display,
                          bin_centers, bin_widths, cap=cap,
                          xtick_step=args.xtick_step)
        ax.set_title(f"NIMROD vs {display} ({year})",
                     fontsize=14, fontweight="bold", loc="left")

    plt.tight_layout()

    out_path = Path(args.output) if args.output else\
        data_dir / f"hist_grouped_{year}_cap{int(cap)}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"\n✓ Picture saved:{out_path}")


if __name__ == "__main__":
    main()
