#!/usr/bin/env python3
"""Plot neighbourhood reliability curves from run_reliability_neighbourhood outputs."""
from __future__ import annotations

from pathlib import Path
import sys
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from downscale.metrics.style import (
    FIG_SIZE,
    LABEL_FONTSIZE,
    PLOT_DPI,
    add_legend,
    apply_publication_style,
    save_figure,
)

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUTS_DIR = Path(
    "./"
    "calculate_RAPSD_reliability_diagram/reliability_outputs"
)

# Subfolder name -> legend display name (folder names unchanged on disk)
METHOD_DISPLAY_NAMES: dict[str, str] = {
    "precipdiff": "PrecipDiff",
    "corrdiff": "CorrDiff",
    "unetpp": "RainUNet++",
    "unet": "SongUnet",
    "era5": "ERA5",
}


def dir_has_neighbourhood_reliability(method_dir: Path) -> bool:
    """True if this folder can supply neighbourhood reliability curves."""
    if (method_dir / "reliability_accumulators.npz").is_file():
        return True
    meta_path = method_dir / "meta.json"
    if not meta_path.is_file():
        return False
    try:
        with open(meta_path) as f:
            meta = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    return (
        "counts_bins" in meta
        and "mean_forecast_frac_per_bin" in meta
        and "mean_obs_frac_per_bin" in meta
    )


def discover_methods(out_root: Path) -> list[str]:
    """Subfolder names that look like completed neighbourhood reliability runs."""
    names: list[str] = []
    if not out_root.is_dir():
        return names
    for d in sorted(out_root.iterdir()):
        if not d.is_dir():
            continue
        if dir_has_neighbourhood_reliability(d):
            names.append(d.name)
    return names


def load_method(out_root: Path, method: str):
    d = out_root / method
    meta_path = d / "meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(meta_path)
    with open(meta_path) as f:
        meta = json.load(f)

    npz_path = d / "reliability_accumulators.npz"
    if npz_path.is_file():
        z = np.load(str(npz_path))
        counts = np.asarray(z["counts_bins"], dtype=np.float64)
        mean_p = np.asarray(z["mean_p_bin"], dtype=np.float64)
        mean_o = np.asarray(z["mean_o_bin"], dtype=np.float64)
    else:
        counts = np.asarray(meta["counts_bins"], dtype=np.float64)
        mean_p = np.asarray(meta["mean_forecast_frac_per_bin"], dtype=np.float64)
        mean_o = np.asarray(meta["mean_obs_frac_per_bin"], dtype=np.float64)

    sel = counts > 0
    return meta, mean_p[sel], mean_o[sel], counts[sel]


def series_label(method_folder: str, meta: dict) -> str:
    """Human-readable series name (e.g. UKV T+6 from meta tplus)."""
    tp = meta.get("tplus")
    if tp is not None:
        return f"UKV T+{tp}"
    return METHOD_DISPLAY_NAMES.get(method_folder, method_folder)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--inputs_dir",
        type=str,
        default=str(DEFAULT_INPUTS_DIR),
        help="Directory containing per-method subfolders (each with meta.json; optional npz)",
    )
    ap.add_argument(
        "--methods",
        type=str,
        nargs="*",
        default=None,
        metavar="NAME",
        help=(
            "Subfolder names under inputs_dir. If omitted, auto-discover runs that have "
            "neighbourhood reliability in meta.json or npz, then apply --exclude."
        ),
    )
    ap.add_argument(
        "--exclude",
        type=str,
        nargs="*",
        default=[],
        metavar="NAME",
        help="Method folder names to skip (default: none). Example: --exclude ukv_t6",
    )
    ap.add_argument("--output", type=str, default=str(SCRIPT_DIR / "neighbourhood_reliability.png"))
    ap.add_argument("--dpi", type=int, default=PLOT_DPI)
    args = ap.parse_args()

    apply_publication_style()
    out_root = Path(args.inputs_dir)
    exclude = set(args.exclude)

    if args.methods is None:
        methods = [m for m in discover_methods(out_root) if m not in exclude]
    else:
        methods = [m for m in args.methods if m not in exclude]

    if not methods:
        print(
            "No methods to plot (check --inputs_dir, --methods, --exclude). "
            f"Discovered: {discover_methods(out_root)}"
        )
        return

    fig, ax = plt.subplots(figsize=FIG_SIZE, constrained_layout=True)
    for m in methods:
        try:
            meta, mx, my, _ = load_method(out_root, m)
        except (FileNotFoundError, KeyError, ValueError, TypeError) as e:
            print(f"skip {m}: {e}")
            continue
        thresh = meta.get("threshold_mm_h")
        nk = meta.get("neighbourhood_km")
        lab = f"{series_label(m, meta)} ({thresh} mm/h, {nk} km)"
        ax.scatter(mx, my, s=40, marker="o", label=lab)
        order = np.argsort(mx)
        ax.plot(mx[order], my[order], linewidth=1.2, alpha=0.85)

    xy = np.linspace(0.0, 1.0, 200)
    ax.plot(xy, xy, color="k", linestyle="--", linewidth=1.0, label="perfect calibration")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    # Title / axis labels slightly larger than ticks & legend (unchanged inside).
    outer_fs = LABEL_FONTSIZE
    ax.set_xlabel("Predicted neighbourhood fraction (mean in bin)", fontsize=outer_fs)
    ax.set_ylabel("Observed neighbourhood fraction (mean in bin)", fontsize=outer_fs)
    ax.set_title(
        "Neighbourhood exceedance reliability (Nimrod verification)",
        fontsize=outer_fs,
    )
    add_legend(ax, loc="upper left", ncol=2, columnspacing=1.0)
    ax.grid(True, alpha=0.35)
    outp = Path(args.output)
    save_figure(fig, outp, dpi=args.dpi)
    plt.close()
    print(f"Saved {outp}")


if __name__ == "__main__":
    main()
