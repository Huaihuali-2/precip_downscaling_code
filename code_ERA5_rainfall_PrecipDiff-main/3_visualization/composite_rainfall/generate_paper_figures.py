"""
Generate publication-quality composite climatology figures.

Design choices:
- Weather-app style colormap (blue -> purple -> pink -> yellow), adapted for
  white paper backgrounds.
- Ocean precipitation is shown by default (use --mask_ocean to hide).
- Observation panels are lightly smoothed (NaN-aware Gaussian) to suppress
  radar-network artifacts; note this in the caption.

Outputs are written to Composite_plots/paper_figures/ by default.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
# Ensure 1_model and evaluation helpers are importable
_ROOT = Path(__file__).resolve().parents[2]
_EVAL = _ROOT / "2_evaluation"
sys.path.insert(0, str(_ROOT / "1_model"))
sys.path.insert(0, str(_EVAL / "common"))
sys.path.insert(0, str(_EVAL / "fss"))
sys.path.insert(0, str(_EVAL / "sal"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import sys

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.mpl.ticker as cticker
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).parent.parent))

from osgb import create_coordinate_grids

TMPS_VALUE = 0.005
TMPS_VALUE_SUM = 1.0
DEFAULT_VMAX = 0.35
DEFAULT_VMAX_SUM = 1500.0
DEFAULT_BIAS_VMAX = 0.08
DEFAULT_BIAS_VMAX_SUM = 300.0
DEFAULT_OBS_SIGMA = 1.2  # Gaussian sigma (pixels) applied to observation panels
DEFAULT_CMAP_STYLE = "met_office"

# Module-level colormap config (set in main from CLI).
CMAP_STYLE = DEFAULT_CMAP_STYLE
CLIM_LEVELS: list[float] | None = None

# When True, ocean is painted over and only land data is shown.
# When False (default), precipitation over the sea is kept.
MASK_OCEAN = False

MAP_EXTENT = (-10.0, 4.0, 49.6, 62.0)
X_LOCS = np.arange(-10, 5, 2)
Y_LOCS = np.arange(50, 63, 2)
# Subset of ticks that receive text labels (grid/tick marks stay at full resolution).
X_LABEL_LOCS = np.array([-8, -4, 0, 4])
Y_LABEL_LOCS = np.arange(50, 63, 2)   # every 2° on the left axis

LAND_COLOR = "#ededed"       # missing-data land background
OCEAN_COLOR = "#ffffff"      # ocean overlay (blends with white figure)
COAST_COLOR = "#4d4d4d"
BORDER_COLOR = "#8a8a8a"

# Weather-app precipitation colormap (weak/medium/strong/extreme), adapted for white backgrounds.
# Node positions are weighted so the blue (weak) section spans most of the range,
# since annual-mean values are concentrated at the low end; purple/pink/orange/yellow
# are reserved for the sparser high values.
WEATHER_APP_PRECIP_COLORS = [
    (0.00, "#ffffff"),  # no / trace
    (0.10, "#cfe0fd"),  # very light blue
    (0.28, "#7fa8f7"),  # light blue
    (0.45, "#3a63e8"),  # weak blue
    (0.58, "#5546e0"),  # blue-purple
    (0.70, "#8b2fc9"),  # medium purple
    (0.80, "#c026a8"),  # purple-magenta
    (0.88, "#ee4771"),  # magenta-pink
    (0.94, "#ff8c3a"),  # strong orange
    (1.00, "#ffd93b"),  # extreme yellow
]

# RdYlBu-style sequential palette (light blue → dark blue → cream → orange → red).
# Weak precipitation uses lighter colours; strong uses darker / warmer colours.
MET_OFFICE_PRECIP_COLORS = [
    "#ffffff",  # 0–0.05    no rain / trace
    "#abd9e9",  # 0.05–0.10 very light blue (weak)
    "#74add1",  # 0.10–0.15 light blue
    "#4575b4",  # 0.15–0.20 medium blue (moderate)
    "#ffffbf",  # 0.20–0.25 pale yellow / cream
    "#fdae61",  # 0.25–0.30 orange (heavy)
    "#a50026",  # 0.30–0.40 dark red (extreme)
]

# Clean, physically meaningful levels for annual-mean rainfall rate (mm/h).
DEFAULT_MET_OFFICE_LEVELS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40]
# Levels for annual accumulated rainfall (mm).
DEFAULT_MET_OFFICE_LEVELS_SUM = [0.0, 100.0, 200.0, 400.0, 600.0, 800.0, 1000.0, 1500.0]

GRID_FONT_SIZE = 12          # axis tick labels
GRID_TITLE_FONT_SIZE = 14    # model name above each panel
GRID_CBAR_FONT_SIZE = 14     # colorbar ticks and label
GRID_TEXT_COLOR = "#000000"  # pure black for all figure text

PAPER_RC = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": GRID_FONT_SIZE,
    "text.color": GRID_TEXT_COLOR,
    "axes.titlesize": GRID_FONT_SIZE,
    "axes.titleweight": "normal",
    "axes.labelsize": GRID_FONT_SIZE,
    "axes.labelcolor": GRID_TEXT_COLOR,
    "axes.edgecolor": GRID_TEXT_COLOR,
    "xtick.labelsize": GRID_FONT_SIZE,
    "ytick.labelsize": GRID_FONT_SIZE,
    "xtick.color": GRID_TEXT_COLOR,
    "ytick.color": GRID_TEXT_COLOR,
    "axes.linewidth": 0.7,
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
}


def apply_paper_style() -> None:
    plt.rcParams.update(PAPER_RC)


def mask_invalid(data: np.ndarray, threshold: float | None = None) -> np.ndarray:
    if threshold is None:
        threshold = TMPS_VALUE
    masked = data.copy().astype(np.float64)
    masked[~np.isfinite(masked) | (masked <= threshold)] = np.nan
    return masked


def smooth_nan_aware(data: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing that ignores NaNs and does not bleed into them."""
    if sigma <= 0:
        return data
    valid = np.isfinite(data)
    filled = np.where(valid, data, 0.0)
    smoothed = gaussian_filter(filled, sigma=sigma, mode="nearest")
    weight = gaussian_filter(valid.astype(np.float64), sigma=sigma, mode="nearest")
    out = np.full_like(data, np.nan, dtype=np.float64)
    ok = weight > 1e-6
    out[ok] = smoothed[ok] / weight[ok]
    out[~valid] = np.nan  # never fill originally-missing pixels
    return out


def compute_metrics(prediction: np.ndarray, target: np.ndarray) -> dict:
    valid = np.isfinite(prediction) & np.isfinite(target)
    pred = prediction[valid]
    targ = target[valid]
    diff = pred - targ
    return {
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "bias": float(np.mean(diff)),
        "pred_mean": float(np.mean(pred)),
        "obs_mean": float(np.mean(targ)),
        "spatial_corr": float(np.corrcoef(pred, targ)[0, 1])
        if np.std(pred) > 1e-6 and np.std(targ) > 1e-6
        else float("nan"),
        "valid_pixels": int(np.sum(valid)),
    }


def _nice_upper_bound(value: float) -> float:
    """Round up to a readable color-bar upper limit."""
    if value <= 0:
        return 0.1
    if value <= 0.15:
        return 0.15
    if value <= 0.20:
        return 0.20
    if value <= 0.25:
        return 0.25
    if value <= 0.30:
        return 0.30
    if value <= 0.35:
        return 0.35
    if value <= 0.40:
        return 0.40
    if value <= 0.50:
        return 0.50
    if value <= 100:
        step = 10.0
        return float(np.ceil(value / step) * step)
    if value <= 500:
        step = 50.0
        return float(np.ceil(value / step) * step)
    if value <= 2000:
        step = 100.0
        return float(np.ceil(value / step) * step)
    step = 0.1 if value <= 1.0 else 0.5
    return float(np.ceil(value / step) * step)


def _valid_values(*arrays: np.ndarray) -> np.ndarray:
    chunks = []
    for arr in arrays:
        masked = mask_invalid(arr)
        valid = masked[np.isfinite(masked)]
        if valid.size:
            chunks.append(valid)
    if not chunks:
        return np.array([], dtype=np.float64)
    return np.concatenate(chunks)


def suggest_vmax(*arrays: np.ndarray, cap_percentile: float = 99.5) -> float:
    valid = _valid_values(*arrays)
    if valid.size == 0:
        return DEFAULT_VMAX
    return _nice_upper_bound(float(np.percentile(valid, cap_percentile)) * 1.02)


def suggest_met_office_levels(
    *arrays: np.ndarray, cap_percentile: float = 99.5, stat: str = "mean"
) -> list[float]:
    """Return clean, evenly-spaced levels scaled to the actual data range."""
    default_levels = (
        DEFAULT_MET_OFFICE_LEVELS_SUM if stat == "sum" else DEFAULT_MET_OFFICE_LEVELS
    )
    valid = _valid_values(*arrays)
    if valid.size == 0:
        return default_levels.copy()

    top = _nice_upper_bound(float(np.percentile(valid, cap_percentile)) * 1.02)
    # Scale the default breakpoints proportionally to the actual upper limit.
    default_top = default_levels[-1]
    scale = top / default_top
    scaled = [round(v * scale, 2 if stat == "mean" else 0) for v in default_levels]
    # Ensure strictly increasing and 0 is always first.
    levels = [0.0]
    for v in scaled[1:]:
        if v > levels[-1]:
            levels.append(v)
    return levels


def parse_levels(levels_str: str) -> list[float]:
    return [float(x.strip()) for x in levels_str.split(",") if x.strip()]


def create_climatology_cmap(vmax: float | None = None, levels: list[float] | None = None):
    style = CMAP_STYLE
    if style == "met_office":
        lv = levels or CLIM_LEVELS or DEFAULT_MET_OFFICE_LEVELS
        if vmax is not None and vmax > lv[-1]:
            lv = lv[:-1] + [vmax]
        colors = MET_OFFICE_PRECIP_COLORS[: len(lv) - 1]
        cmap = mcolors.ListedColormap(colors, name="met_office_precip")
        cmap.set_bad(alpha=0.0)
        norm = mcolors.BoundaryNorm(lv, cmap.N, clip=False)
        return cmap, norm, lv

    upper = vmax if vmax is not None else DEFAULT_VMAX
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "weather_app_precip", WEATHER_APP_PRECIP_COLORS
    )
    cmap = cmap.copy()
    cmap.set_bad(alpha=0.0)
    norm = mcolors.Normalize(vmin=0.0, vmax=upper)
    return cmap, norm, None


CLIM_CBAR_LABEL_MEAN = "{year} annual-mean rainfall rate (mm h$^{{-1}}$)"
CLIM_CBAR_LABEL_SUM = "{year} annual accumulated rainfall (mm)"
# Backward-compatible alias used by older call sites.
CLIM_CBAR_LABEL = CLIM_CBAR_LABEL_MEAN


def create_bias_cmap(vmax: float):
    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(alpha=0.0)
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    return cmap, norm


def style_map_base(
    ax,
    draw_left_labels: bool = True,
    draw_bottom_labels: bool = True,
    x_label_locs: np.ndarray | None = None,
    y_label_locs: np.ndarray | None = None,
) -> None:
    """Background layers drawn BELOW the data (fill + dotted gridlines + real tick marks)."""
    ax.set_extent(MAP_EXTENT, crs=ccrs.PlateCarree())
    ax.set_facecolor("white")
    if MASK_OCEAN:
        # Neutral land fill so missing-data land is distinguishable from sea.
        ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor=LAND_COLOR, zorder=0)

    # Dotted reference gridlines only (no text — labels are drawn as real axis ticks below).
    ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=False,
        linewidth=0.35,
        alpha=0.5,
        color="#b0b0b0",
        linestyle=":",
        xlocs=X_LOCS,
        ylocs=Y_LOCS,
        zorder=0.5,
    )

    x_labels = x_label_locs if x_label_locs is not None else X_LABEL_LOCS
    y_labels = y_label_locs if y_label_locs is not None else Y_LABEL_LOCS
    lon_fmt = cticker.LongitudeFormatter()
    lat_fmt = cticker.LatitudeFormatter()

    # Tick marks at every grid line; text labels only at the sparser subset.
    ax.set_xticks(X_LOCS, crs=ccrs.PlateCarree())
    ax.set_yticks(Y_LOCS, crs=ccrs.PlateCarree())
    ax.xaxis.set_major_formatter(lon_fmt)
    ax.yaxis.set_major_formatter(lat_fmt)
    ax.tick_params(
        axis="both", which="major",
        labelsize=GRID_FONT_SIZE, length=3, width=0.7,
        color=GRID_TEXT_COLOR, labelcolor=GRID_TEXT_COLOR, direction="in",
        top=False, right=False,
    )
    x_label_set = set(float(v) for v in x_labels)
    y_label_set = set(float(v) for v in y_labels)
    if draw_bottom_labels:
        ax.set_xticklabels([
            lon_fmt.format_data(x) if float(x) in x_label_set else ""
            for x in X_LOCS
        ])
    else:
        ax.set_xticklabels([])
    if draw_left_labels:
        ax.set_yticklabels([
            lat_fmt.format_data(y) if float(y) in y_label_set else ""
            for y in Y_LOCS
        ])
    else:
        ax.set_yticklabels([])
    for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
        tick_label.set_color(GRID_TEXT_COLOR)


def overlay_ocean_and_coast(ax) -> None:
    """Coastline (and optional ocean mask) drawn ABOVE the data."""
    if MASK_OCEAN:
        ax.add_feature(cfeature.OCEAN.with_scale("10m"), facecolor=OCEAN_COLOR, zorder=2)
    ax.add_feature(
        cfeature.COASTLINE.with_scale("10m"), linewidth=0.5, edgecolor=COAST_COLOR, zorder=3
    )
    ax.add_feature(
        cfeature.BORDERS.with_scale("10m"), linewidth=0.35, edgecolor=BORDER_COLOR, zorder=3
    )


def plot_field(ax, x_edges, y_edges, data, cmap, norm):
    plot_data = mask_invalid(data)
    return ax.pcolormesh(
        x_edges,
        y_edges,
        plot_data,
        cmap=cmap,
        norm=norm,
        shading="auto",
        transform=ccrs.OSGB(),
        rasterized=True,
        zorder=1,
    )


def set_panel_title(ax, panel: str, title: str, fontsize: int = 10) -> None:
    """Single-line title with the panel letter, e.g. '(a) Regression'."""
    ax.set_title(f"{panel} {title}", fontsize=fontsize, pad=6, loc="left")


def add_bottom_colorbar(fig, mappable, rect, label, extend, levels=None):
    cax = fig.add_axes(rect)
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend=extend)
    if levels is not None:
        cbar.set_ticks(levels)
        tick_labels = [f"{v:g}" for v in levels]
        cbar.set_ticklabels(tick_labels)
        # Rotate only when labels are likely to overlap (many ticks or long labels).
        if len(levels) > 6:
            cbar.ax.tick_params(labelrotation=45)
    cbar.set_label(label, fontsize=9)
    cbar.ax.tick_params(labelsize=8, length=3, width=0.7)
    cbar.outline.set_linewidth(0.7)
    return cbar


def save_figure(fig, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    pdf_path = output_path.with_suffix(".pdf")
    fig.savefig(pdf_path, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")
    print(f"  Saved: {pdf_path}")


def _clim_overflow(*arrays, vmax=None, levels=None) -> bool:
    upper = levels[-1] if levels else vmax
    return any(np.nanmax(a) > upper for a in arrays)


def plot_prediction_observation(
    prediction, target, model_type, year, output_path, vmax, obs_sigma
) -> dict:
    x_edges, y_edges = create_coordinate_grids(prediction.shape)
    cmap, norm, levels = create_climatology_cmap(vmax)
    metrics = compute_metrics(prediction, target)
    target_display = smooth_nan_aware(target, obs_sigma)
    has_overflow = _clim_overflow(prediction, target, vmax=vmax, levels=levels)

    fig = plt.figure(figsize=(7.0, 3.4))
    axes = [
        fig.add_subplot(1, 2, 1, projection=ccrs.PlateCarree()),
        fig.add_subplot(1, 2, 2, projection=ccrs.PlateCarree()),
    ]
    data_list = [prediction, target_display]
    titles = [f"{model_type} prediction", "NIMROD observation"]

    im = None
    for ax, data, title, panel, left in zip(axes, data_list, titles, ["(a)", "(b)"], [True, False]):
        style_map_base(ax, draw_left_labels=left)
        im = plot_field(ax, x_edges, y_edges, data, cmap, norm)
        overlay_ocean_and_coast(ax)
        set_panel_title(ax, panel, title)

    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.20, wspace=0.06)
    add_bottom_colorbar(
        fig, im, [0.28, 0.07, 0.44, 0.035],
        CLIM_CBAR_LABEL.format(year=year),
        "max" if has_overflow else "neither",
        levels=levels,
    )
    save_figure(fig, output_path)
    return metrics


def plot_model_comparison(
    regression_pred, diffusion_pred, target, year, output_path, vmax, obs_sigma
) -> dict:
    x_edges, y_edges = create_coordinate_grids(target.shape)
    cmap, norm, levels = create_climatology_cmap(vmax)
    target_display = smooth_nan_aware(target, obs_sigma)
    arrays = [regression_pred, diffusion_pred, target_display]
    titles = ["Regression", "Diffusion", "NIMROD"]
    panels = ["(a)", "(b)", "(c)"]
    has_overflow = _clim_overflow(regression_pred, diffusion_pred, target, vmax=vmax, levels=levels)

    fig = plt.figure(figsize=(7.2, 3.3))
    axes = [fig.add_subplot(1, 3, i + 1, projection=ccrs.PlateCarree()) for i in range(3)]

    im = None
    for ax, data, title, panel, left in zip(axes, arrays, titles, panels, [True, False, False]):
        style_map_base(ax, draw_left_labels=left)
        im = plot_field(ax, x_edges, y_edges, data, cmap, norm)
        overlay_ocean_and_coast(ax)
        set_panel_title(ax, panel, title, fontsize=9)

    fig.subplots_adjust(left=0.05, right=0.99, top=0.92, bottom=0.22, wspace=0.06)
    add_bottom_colorbar(
        fig, im, [0.30, 0.09, 0.40, 0.032],
        CLIM_CBAR_LABEL.format(year=year),
        "max" if has_overflow else "neither",
        levels=levels,
    )
    save_figure(fig, output_path)
    return {
        "regression": compute_metrics(regression_pred, target),
        "diffusion": compute_metrics(diffusion_pred, target),
    }


def plot_bias_map(
    prediction, target, model_type, year, output_path, bias_vmax, obs_sigma, stat="mean"
) -> dict:
    x_edges, y_edges = create_coordinate_grids(prediction.shape)
    bias = mask_invalid(prediction) - mask_invalid(target)
    bias = smooth_nan_aware(bias, obs_sigma)  # display-only smoothing to suppress radar artifacts
    cmap, norm = create_bias_cmap(bias_vmax)
    metrics = compute_metrics(prediction, target)

    units_math = "mm" if stat == "sum" else "mm h$^{-1}$"
    kind = "annual accumulated" if stat == "sum" else "annual mean"

    fig = plt.figure(figsize=(3.9, 3.9))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    style_map_base(ax)
    im = ax.pcolormesh(
        x_edges, y_edges, np.clip(bias, -bias_vmax, bias_vmax),
        cmap=cmap, norm=norm, shading="auto", transform=ccrs.OSGB(),
        rasterized=True, zorder=1,
    )
    overlay_ocean_and_coast(ax)
    ax.set_title(f"{model_type} bias ({year} {kind})", fontsize=10, pad=6)

    fig.subplots_adjust(left=0.08, right=0.96, top=0.92, bottom=0.16)
    add_bottom_colorbar(
        fig, im, [0.18, 0.07, 0.64, 0.03],
        f"Bias (prediction $-$ observation, {units_math})", "both",
    )
    save_figure(fig, output_path)
    return metrics


def plot_era5(era5_avg, year, output_path, vmax) -> dict:
    x_edges, y_edges = create_coordinate_grids(era5_avg.shape)
    cmap, norm, levels = create_climatology_cmap(vmax)
    valid = era5_avg[np.isfinite(era5_avg) & (era5_avg > TMPS_VALUE)]
    metrics = {
        "mean": float(np.mean(valid)),
        "std": float(np.std(valid)),
        "max": float(np.max(valid)),
    }
    has_overflow = _clim_overflow(era5_avg, vmax=vmax, levels=levels)

    fig = plt.figure(figsize=(3.9, 3.9))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
    style_map_base(ax)
    im = plot_field(ax, x_edges, y_edges, era5_avg, cmap, norm)
    overlay_ocean_and_coast(ax)
    ax.set_title("ERA5 reanalysis", fontsize=10, pad=6)

    fig.subplots_adjust(left=0.08, right=0.96, top=0.92, bottom=0.16)
    add_bottom_colorbar(
        fig, im, [0.18, 0.07, 0.64, 0.03],
        CLIM_CBAR_LABEL.format(year=year),
        "max" if has_overflow else "neither",
        levels=levels,
    )
    save_figure(fig, output_path)
    return metrics


def write_caption_file(
    output_dir, caption_data, vmax, bias_vmax, obs_sigma, levels=None, stat="mean"
) -> None:
    units = "mm" if stat == "sum" else "mm h-1"
    kind = "annual accumulated rainfall" if stat == "sum" else "annual-mean rainfall rate"
    fmt = ".1f" if stat == "sum" else ".4f"
    if levels:
        scale_desc = f"Discrete color scale ({units}): {', '.join(f'{v:g}' for v in levels)}."
    else:
        scale_desc = f"Color scale: 0-{vmax:.2f} {units} (climatology)."
    lines = [
        "Suggested figure captions",
        "=========================",
        "",
        scale_desc + f" Bias: +/-{bias_vmax:.2f} {units}.",
        "Precipitation over the sea is shown where covered by the data "
        "(radar-network range for NIMROD)." if not MASK_OCEAN else
        "Ocean is masked; only land pixels are shown.",
        f"NIMROD observation panels are lightly smoothed (Gaussian sigma={obs_sigma:g} px) "
        "to suppress radar-network artifacts; metrics are computed on the unsmoothed field.",
        "Sparse NIMROD values above the upper color limit use the 'max' color-bar extension.",
        "",
    ]
    if "model_comparison" in caption_data:
        reg = caption_data["model_comparison"]["regression"]
        diff = caption_data["model_comparison"]["diffusion"]
        lines += [
            f"Figure: Model comparison of 2024 {kind}.",
            f"(a) Regression (RMSE={reg['rmse']:{fmt}}, bias={reg['bias']:{fmt}}, r={reg['spatial_corr']:.3f}); "
            f"(b) Diffusion (RMSE={diff['rmse']:{fmt}}, bias={diff['bias']:{fmt}}, r={diff['spatial_corr']:.3f}); "
            f"(c) NIMROD observation (domain mean={reg['obs_mean']:{fmt}} {units}).",
            "",
        ]
    for key in ("regression", "diffusion"):
        if key in caption_data:
            m = caption_data[key]
            lines.append(
                f"{key.capitalize()} pred/obs: RMSE={m['rmse']:{fmt}}, bias={m['bias']:{fmt}}, "
                f"spatial corr={m['spatial_corr']:.4f}, pred mean={m['pred_mean']:{fmt}}, "
                f"obs mean={m['obs_mean']:{fmt}}."
            )
    if "era5" in caption_data:
        e = caption_data["era5"]
        lines.append(
            f"ERA5: mean={e['mean']:{fmt}}, std={e['std']:{fmt}}, max={e['max']:{fmt}} {units}."
        )

    (output_dir / "figure_captions.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "metrics.json").write_text(json.dumps(caption_data, indent=2), encoding="utf-8")
    print(f"  Saved: {output_dir / 'figure_captions.txt'}")
    print(f"  Saved: {output_dir / 'metrics.json'}")


# Rename mapping: slugified key → display label for the combined grid figure.
PANEL_DISPLAY_NAMES = {
    "regression":        "SongUNet",
    "diffusion":         "CorrDiff",
    "unetpp":            "RainUNet++",
    "diffusion_t-edm_nu5": "PrecipDiff",
    "ukv_tp0":           "UKV T+0",
    "ukv_tp6":           "UKV T+6",
    "era5":              "ERA5",
    "nimrod":            "Ground Truth (NIMROD)",
}

# Canonical display order for the combined grid figure.
COMBINED_PANEL_ORDER = [
    "nimrod",
    "era5",
    "ukv_tp0",
    "ukv_tp6",
    "regression",
    "diffusion",
    "unetpp",
    "diffusion_t-edm_nu5",
]


def plot_all_models_grid(
    panels: list[tuple[str, np.ndarray]],
    year: int,
    output_path: Path,
    n_cols: int = 3,
    cbar_label_template: str = CLIM_CBAR_LABEL_MEAN,
) -> None:
    """Plot every model and reference in a grid with a shared vertical colorbar on the right.

    Parameters
    ----------
    panels:
        Ordered list of (display_label, 2-D array).  Arrays must share the same shape.
    year:
        Data year, used in the colorbar label.
    output_path:
        Destination .png file.
    n_cols:
        Number of map columns (default 3).
    """
    from matplotlib.gridspec import GridSpec

    n = len(panels)
    n_rows = math.ceil(n / n_cols)

    cmap, norm, lv = create_climatology_cmap()
    has_overflow = _clim_overflow(*[d for _, d in panels], levels=lv)

    fs = GRID_FONT_SIZE
    title_fs = GRID_TITLE_FONT_SIZE
    cbar_fs = GRID_CBAR_FONT_SIZE

    # --- Geometry -----------------------------------------------------------
    # Cartopy's PlateCarree axes enforce a 1:1 data aspect (1 deg lon == 1 deg
    # lat in plot units). If the *axes box* we hand it has a different aspect
    # ratio than the map extent, matplotlib letterboxes the map inside the box,
    # leaving big blank strips above/below (which is what produced the large
    # gaps between rows). We size each map box to exactly match the extent's
    # aspect ratio so it fills the box completely, then reserve separate room
    # around the box for the title (above) and axis tick labels (left/bottom).
    lon_range = MAP_EXTENT[1] - MAP_EXTENT[0]
    lat_range = MAP_EXTENT[3] - MAP_EXTENT[2]
    data_aspect = lon_range / lat_range  # width / height of a perfectly filled box

    box_w = 2.55                 # inches — width of each map's data area
    box_h = box_w / data_aspect  # inches — height that exactly matches the map

    wspace = 0.08   # gap between columns, as a fraction of box_w
    hspace = 0.14   # gap between rows, as a fraction of box_h (room for title + x tick labels)

    gs_left, gs_right = 0.058, 0.90   # leaves room on the left for the first column's y labels
    gs_top,  gs_bot   = 0.96,  0.06   # leaves room for the top title row and bottom x labels

    fig_w = box_w * (n_cols + (n_cols - 1) * wspace) / (gs_right - gs_left)
    fig_h = box_h * (n_rows + (n_rows - 1) * hspace) / (gs_top - gs_bot)

    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = GridSpec(
        n_rows, n_cols,
        figure=fig,
        left=gs_left, right=gs_right,
        top=gs_top,   bottom=gs_bot,
        wspace=wspace, hspace=hspace,
    )

    # Compute coordinate edges once (all arrays share the same shape).
    x_edges, y_edges = create_coordinate_grids(panels[0][1].shape)

    im = None
    last_row_start = n_rows * n_cols - n_cols
    for idx, (label, data) in enumerate(panels):
        row, col = divmod(idx, n_cols)
        ax = fig.add_subplot(gs[row, col], projection=ccrs.PlateCarree())

        # Left column only: latitude labels.
        # Bottom row + CorrDiff (idx 5, top-right of middle row): longitude labels.
        style_map_base(
            ax,
            draw_left_labels=(col == 0),
            draw_bottom_labels=(idx >= last_row_start or idx == 5),
        )
        im = plot_field(ax, x_edges, y_edges, data, cmap, norm)
        overlay_ocean_and_coast(ax)

        # Centered title — same size as all other text, not bold.
        ax.set_title(
            label, fontsize=title_fs, fontweight="normal",
            pad=4, loc="center", color=GRID_TEXT_COLOR,
        )

    # Hide any unused grid cells.
    for idx in range(n, n_rows * n_cols):
        row, col = divmod(idx, n_cols)
        fig.add_subplot(gs[row, col]).set_visible(False)

    # Vertical colorbar placed so it spans exactly gs_bot → gs_top (= full map height).
    cbar_left  = gs_right + 0.025
    cbar_width = 0.022
    cax = fig.add_axes([cbar_left, gs_bot, cbar_width, gs_top - gs_bot])
    cbar = fig.colorbar(
        im, cax=cax, orientation="vertical",
        extend="max" if has_overflow else "neither",
    )
    if lv is not None:
        cbar.set_ticks(lv)
        cbar.set_ticklabels([f"{v:g}" for v in lv])
    cbar.set_label(
        cbar_label_template.format(year=year),
        fontsize=cbar_fs, labelpad=6, color=GRID_TEXT_COLOR,
    )
    cbar.ax.tick_params(
        labelsize=cbar_fs, length=3, width=0.7,
        color=GRID_TEXT_COLOR, labelcolor=GRID_TEXT_COLOR,
    )
    cbar.outline.set_linewidth(0.7)
    cbar.outline.set_edgecolor(GRID_TEXT_COLOR)
    for tick_label in cbar.ax.get_yticklabels():
        tick_label.set_color(GRID_TEXT_COLOR)

    save_figure(fig, output_path)


def load_model_npz(path: Path) -> dict:
    data = np.load(path)
    return {
        "prediction": data["prediction_avg"],
        "target": data["target_avg"],
        "year": int(data["year"]),
        "model_type": str(data["model_type"]),
    }


def slugify(name: str) -> str:
    return name.lower().replace(" ", "_").replace("+", "p").replace("(", "").replace(")", "").replace("=", "").replace("ν", "nu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate publication-quality composite figures")
    parser.add_argument("--results_dir", type=str,
                        default=str(Path(__file__).parent / "results"))
    parser.add_argument("--output_dir", type=str,
                        default=str(Path(__file__).parent / "paper_figures"))
    parser.add_argument("--vmax", type=float, default=None,
                        help="Upper color limit; auto-computed from data if omitted")
    parser.add_argument("--bias_vmax", type=float, default=None,
                        help="Bias color limit; defaults depend on --stat")
    parser.add_argument("--obs_sigma", type=float, default=DEFAULT_OBS_SIGMA,
                        help="Gaussian sigma (px) for observation smoothing; 0 disables")
    parser.add_argument("--cmap_style", choices=("met_office", "weather_app"),
                        default=DEFAULT_CMAP_STYLE,
                        help="met_office: discrete green-blue-magenta scheme; weather_app: continuous")
    parser.add_argument("--levels", type=str, default=None,
                        help="Comma-separated discrete levels, e.g. 0,100,200,...,1500")
    parser.add_argument("--mask_ocean", action="store_true",
                        help="Hide precipitation over the sea (default: show ocean data)")
    parser.add_argument(
        "--stat",
        choices=("mean", "sum"),
        default="mean",
        help="mean=rainfall rate (mm/h); sum=accumulated rainfall (mm)",
    )
    args = parser.parse_args()

    global MASK_OCEAN, CMAP_STYLE, CLIM_LEVELS, TMPS_VALUE
    MASK_OCEAN = args.mask_ocean
    CMAP_STYLE = args.cmap_style
    if args.stat == "sum":
        TMPS_VALUE = TMPS_VALUE_SUM
    if args.bias_vmax is None:
        args.bias_vmax = DEFAULT_BIAS_VMAX_SUM if args.stat == "sum" else DEFAULT_BIAS_VMAX

    apply_paper_style()
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cbar_label = CLIM_CBAR_LABEL_SUM if args.stat == "sum" else CLIM_CBAR_LABEL_MEAN
    file_glob = "composite_*_2024_sum.npz" if args.stat == "sum" else "composite_*_2024.npz"
    # Exclude *_sum.npz when plotting means (glob composite_*_2024.npz also matches
    # nothing with _sum because of the exact suffix, but be explicit for clarity).
    nimrod_name = (
        f"composite_nimrod_2024_sum.npz" if args.stat == "sum"
        else "composite_nimrod_2024.npz"
    )
    era5_name = (
        f"composite_era5_2024_sum.npz" if args.stat == "sum"
        else "composite_era5_2024.npz"
    )

    print(f"Reading data from: {results_dir}")
    print(f"Writing figures to: {output_dir}")
    print(f"stat={args.stat}, cmap_style={args.cmap_style}, bias_vmax={args.bias_vmax}, "
          f"obs_sigma={args.obs_sigma}, mask_ocean={MASK_OCEAN}")

    model_files = sorted(results_dir.glob(file_glob))
    if args.stat == "mean":
        model_files = [p for p in model_files if not p.name.endswith("_sum.npz")]
    models = {}
    for path in model_files:
        data = np.load(path)
        if "prediction_avg" not in data:
            continue
        key = slugify(str(data["model_type"]))
        models[key] = load_model_npz(path)
        print(f"  Loaded {path.name}: {models[key]['model_type']}")

    if not models:
        raise FileNotFoundError(f"No model npz files matching {file_glob} in {results_dir}")

    all_arrays = []
    for model in models.values():
        all_arrays.extend([model["prediction"], model["target"]])

    if args.levels:
        CLIM_LEVELS = parse_levels(args.levels)
    elif CMAP_STYLE == "met_office":
        CLIM_LEVELS = suggest_met_office_levels(*all_arrays, stat=args.stat)

    vmax = args.vmax
    if vmax is None:
        vmax = CLIM_LEVELS[-1] if CLIM_LEVELS else suggest_vmax(*all_arrays)

    year = next(iter(models.values()))["year"]
    caption_data = {}
    step = 1
    total = len(models) * 2 + 1  # pred/obs + bias per model, plus comparison

    print(f"cmap_style={CMAP_STYLE}, vmax={vmax:.3f}")
    if CLIM_LEVELS:
        print(f"levels: {', '.join(f'{v:g}' for v in CLIM_LEVELS)}")

    # Temporarily point CLIM_CBAR_LABEL used by helper plots to the right units.
    global CLIM_CBAR_LABEL
    CLIM_CBAR_LABEL = cbar_label

    for key, model in models.items():
        label = model["model_type"]
        print(f"\n[{step}/{total}] {label} prediction vs observation")
        caption_data[key] = plot_prediction_observation(
            model["prediction"], model["target"], label, year,
            output_dir / f"{key}_pred_obs.png", args.vmax, args.obs_sigma,
        )
        step += 1

        print(f"\n[{step}/{total}] {label} bias map")
        plot_bias_map(
            model["prediction"], model["target"], label, year,
            output_dir / f"{key}_bias.png", args.bias_vmax, args.obs_sigma,
            stat=args.stat,
        )
        step += 1

    if "unetpp" in models and "diffusion_t-edm_nu5" in models:
        print(f"\n[{step}/{total}] Three-panel model comparison (UNet++ / Diffusion / NIMROD)")
        caption_data["model_comparison"] = plot_model_comparison(
            models["unetpp"]["prediction"],
            models["diffusion_t-edm_nu5"]["prediction"],
            models["unetpp"]["target"],
            year,
            output_dir / "model_comparison_unetpp_diffusion.png",
            args.vmax,
            args.obs_sigma,
        )
    elif len(models) >= 2:
        keys = list(models.keys())[:2]
        print(f"\n[{step}/{total}] Three-panel model comparison")
        caption_data["model_comparison"] = plot_model_comparison(
            models[keys[0]]["prediction"],
            models[keys[1]]["prediction"],
            models[keys[0]]["target"],
            year,
            output_dir / "model_comparison.png",
            args.vmax,
            args.obs_sigma,
        )

    # --- ERA5 individual plot ---
    era5_data = None
    era5_npz = results_dir / era5_name
    if era5_npz.exists():
        print("\n[extra] ERA5 climatology")
        era5_npz_data = np.load(era5_npz)
        era5_key = "era5_avg" if "era5_avg" in era5_npz_data else "prediction_avg"
        era5_data = era5_npz_data[era5_key]
        caption_data["era5"] = plot_era5(
            era5_data, year, output_dir / "era5_climatology.png", vmax
        )
    else:
        print(f"\n[extra] ERA5 file not found ({era5_name}), skipped")

    # --- NIMROD individual reference ---
    nimrod_data = None
    nimrod_npz = results_dir / nimrod_name
    if nimrod_npz.exists():
        nimrod_raw = np.load(nimrod_npz)["target_avg"]
        nimrod_data = smooth_nan_aware(nimrod_raw, args.obs_sigma)
    elif models:
        # Fall back to the target stored in any model file (all are identical).
        nimrod_raw = next(iter(models.values()))["target"]
        nimrod_data = smooth_nan_aware(nimrod_raw, args.obs_sigma)

    # --- Combined all-models grid figure ---
    print("\n[combined] All models grid figure")
    combined_pool: dict[str, tuple[str, np.ndarray]] = {}
    for key, model in models.items():
        display = PANEL_DISPLAY_NAMES.get(key, model["model_type"])
        combined_pool[key] = (display, mask_invalid(model["prediction"]))
    if era5_data is not None:
        combined_pool["era5"] = (PANEL_DISPLAY_NAMES.get("era5", "ERA5"), mask_invalid(era5_data))
    if nimrod_data is not None:
        combined_pool["nimrod"] = (PANEL_DISPLAY_NAMES.get("nimrod", "NIMROD"), nimrod_data)

    # Sort panels by canonical order; unknowns go at the end.
    def _panel_order_key(k):
        try:
            return COMBINED_PANEL_ORDER.index(k)
        except ValueError:
            return len(COMBINED_PANEL_ORDER)

    ordered_panels = [
        combined_pool[k]
        for k in sorted(combined_pool, key=_panel_order_key)
    ]

    grid_name = "all_models_grid_sum.png" if args.stat == "sum" else "all_models_grid.png"
    if ordered_panels:
        plot_all_models_grid(
            ordered_panels,
            year,
            output_dir / grid_name,
            n_cols=3,
            cbar_label_template=cbar_label,
        )

    write_caption_file(
        output_dir, caption_data, vmax, args.bias_vmax, args.obs_sigma, CLIM_LEVELS,
        stat=args.stat,
    )
    print("\nDone!")


if __name__ == "__main__":
    main()
