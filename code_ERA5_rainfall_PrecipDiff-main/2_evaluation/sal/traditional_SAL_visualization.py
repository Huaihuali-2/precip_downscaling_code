"""
Script to draw SAL images
Load three sets of SAL data in the intermediate_data directory and visualize them
You may want to ask, where did these three sets of data come from?
./calculate_SAL/calculate_sal_xl_c.py
What this script calculates are the SAL results of ERA5, UNet and Diffusion Ensemble respectively.
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import matplotlib.lines as mlines
from pathlib import Path

from visualize_sal_four_models import (
    plot_sal_panel,
    plot_sal_colorbar_panel,
    SINGLE_SCATTER_SIZE,
    SINGLE_MEAN_SIZE,
    SINGLE_LEGEND_DOT_MARKERSIZE,
    SINGLE_LEGEND_MEAN_MARKERSIZE,
    SINGLE_AXIS_LINEWIDTH,
    SINGLE_MEAN_LINEWIDTH,
    SINGLE_TITLE_FONTSIZE,
    SINGLE_AXIS_LABEL_FONTSIZE,
    SINGLE_TICK_FONTSIZE,
    SINGLE_LEGEND_FONTSIZE,
    SINGLE_STATS_FONTSIZE,
    SINGLE_QUADRANT_FONTSIZE,
    COLORBAR_LABEL_FONTSIZE,
    COLORBAR_TICK_FONTSIZE,
    COMPARISON_FONTSIZE,
    COMPARISON_SCATTER_SIZE,
    COMPARISON_LEGEND_MARKERSIZE,
    COMPARISON_AXIS_LINEWIDTH,
    COMPARISON_MARKER_LINEWIDTH,
)

# data path
data_dir = Path(__file__).parent / "sal_results_comparison" / "intermediate_data"
output_dir = Path(__file__).parent / "sal_results_comparison" / "figs"
output_dir.mkdir(parents=True, exist_ok=True)

# Load data
print("Loading data...")
sal_diffusion = np.load(data_dir / "sal_Diffusion_ensemble.npy")
sal_era5 = np.load(data_dir / "sal_ERA5.npy")
sal_unet = np.load(data_dir / "sal_Regression.npy")

print(f"Diffusion ensemble shape: {sal_diffusion.shape}")
print(f"ERA5 shape: {sal_era5.shape}")
print(f"UNet shape: {sal_unet.shape}")

# -------------------------------
# Auxiliary drawing functions
# -------------------------------
def add_quadrant_inset(ax, S_arr, A_arr, fontsize=10):
    """Add quadrant statistics to the graph"""
    Sflat, Aflat = S_arr.reshape(-1), A_arr.reshape(-1)
    mask = (~np.isnan(Sflat)) & (~np.isnan(Aflat))
    Sflat, Aflat = Sflat[mask], Aflat[mask]
    N = max(len(Sflat), 1)
    ul = np.sum((Aflat < 0) & (Sflat > 0))
    ur = np.sum((Aflat > 0) & (Sflat > 0))
    ll = np.sum((Aflat < 0) & (Sflat < 0))
    lr = np.sum((Aflat > 0) & (Sflat < 0))
    pct = [100*ul/N, 100*ur/N, 100*ll/N, 100*lr/N]

    ax_in = ax.inset_axes([0.76, 0.02, 0.22, 0.22])
    ax_in.set_xticks([])
    ax_in.set_yticks([])
    ax_in.set_xlim(0, 1)
    ax_in.set_ylim(0, 1)
    ax_in.plot([0,1,1,0,0], [0,0,1,1,0], color='k', lw=0.7)
    ax_in.plot([0.5,0.5], [0,1], color='k', lw=0.6)
    ax_in.plot([0,1], [0.5,0.5], color='k', lw=0.6)

    fmt = lambda v: f"{v:0.1f}%"
    ax_in.text(0.25, 0.75, fmt(pct[0]), ha='center', va='center', fontsize=fontsize)
    ax_in.text(0.75, 0.75, fmt(pct[1]), ha='center', va='center', fontsize=fontsize)
    ax_in.text(0.25, 0.25, fmt(pct[2]), ha='center', va='center', fontsize=fontsize)
    ax_in.text(0.75, 0.25, fmt(pct[3]), ha='center', va='center', fontsize=fontsize)

    ax_in.patch.set_facecolor("white")
    ax_in.patch.set_alpha(0.7)
    return ax_in


# -------------------------------
# main drawing function
# -------------------------------
def plot_sal_comparison(sal_era5, sal_unet, sal_diffusion, save_path):
    """Draw the SAL comparison chart of the three models"""

    # Define color
    COLOR_ERA5 = "#1f77b4"      # blue
    COLOR_UNET = "#2ca02c"      # Green (SongUnet / original Regression model)
    COLOR_DIFF = "#d62728"      # red

    # Extract S, A, L
    S_era5, A_era5, L_era5 = sal_era5[..., 0], sal_era5[..., 1], sal_era5[..., 2]
    S_unet, A_unet, L_unet = sal_unet[..., 0], sal_unet[..., 1], sal_unet[..., 2]
    S_diff, A_diff, L_diff = sal_diffusion[..., 0], sal_diffusion[..., 1], sal_diffusion[..., 2]

    # Calculate the set mean
    mean_era5 = (np.nanmean(A_era5), np.nanmean(S_era5))
    mean_unet = (np.nanmean(A_unet), np.nanmean(S_unet))
    mean_diff = (np.nanmean(A_diff), np.nanmean(S_diff))
    
    meanLoc_era5 = np.nanmean(L_era5)
    meanLoc_unet = np.nanmean(L_unet)
    meanLoc_diff = np.nanmean(L_diff)

    # Normalization for mean coloring - using Reds colormap
    all_L_vals = np.array([meanLoc_era5, meanLoc_unet, meanLoc_diff])
    norm_mean = mpl.colors.Normalize(vmin=np.nanmin(all_L_vals), vmax=np.nanmax(all_L_vals))
    cmap_mean = mpl.cm.Reds
    
    # Create dynamic normalization ranges for individual forecasts (based on actual data, not fixed 0-2)
    all_L_individual = np.concatenate([L_era5.reshape(-1), L_unet.reshape(-1), L_diff.reshape(-1)])
    all_L_individual = all_L_individual[~np.isnan(all_L_individual)]
    norm_individual = mpl.colors.Normalize(vmin=np.nanmin(all_L_individual), vmax=np.nanmax(all_L_individual))
    cmap_individual = mpl.cm.jet

    # Create graph: 2 rows x 3 columns
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # ========== First row: separate panels for each model ==========
    
    panel_kwargs = dict(
        cmap=cmap_individual, norm=norm_individual,
        scatter_size=SINGLE_SCATTER_SIZE, axis_linewidth=SINGLE_AXIS_LINEWIDTH,
        title_fontsize=SINGLE_TITLE_FONTSIZE,
        label_fontsize=SINGLE_AXIS_LABEL_FONTSIZE,
        tick_fontsize=SINGLE_TICK_FONTSIZE,
        tick_step=0.5,
    )

    # ERA5 panel
    plot_sal_panel(axes[0, 0], S_era5, A_era5, L_era5, "ERA5",
                   marker="o", edgecolor=COLOR_ERA5, **panel_kwargs)
    mean_fc_era5 = cmap_mean(norm_mean(meanLoc_era5))
    axes[0, 0].scatter(
        mean_era5[0], mean_era5[1], s=SINGLE_MEAN_SIZE, marker="o",
        edgecolor=mean_fc_era5, linewidth=SINGLE_MEAN_LINEWIDTH, facecolor=mean_fc_era5,
    )
    add_quadrant_inset(axes[0, 0], S_era5, A_era5, fontsize=SINGLE_QUADRANT_FONTSIZE)
    legend_era5 = [
        mlines.Line2D([], [], color="lightgray", marker="o", linestyle="None",
                      markersize=SINGLE_LEGEND_DOT_MARKERSIZE,
                      markerfacecolor="lightgray", markeredgecolor="black",
                      label="Individual Forecasts"),
        mlines.Line2D([], [], color=mean_fc_era5, marker="o", linestyle="None",
                      markersize=SINGLE_LEGEND_MEAN_MARKERSIZE,
                      markerfacecolor=mean_fc_era5, markeredgewidth=SINGLE_MEAN_LINEWIDTH,
                      label="Ensemble Mean")
    ]
    axes[0, 0].legend(handles=legend_era5, loc="lower left", fontsize=SINGLE_LEGEND_FONTSIZE)
    s_v = np.nanmean(S_era5); a_v = np.nanmean(A_era5); l_v = np.nanmean(L_era5)
    m_v = (np.abs(s_v) + np.abs(a_v) + np.abs(l_v)) / 3
    axes[0, 0].text(0.5, 0.3, f"S={s_v:+.2f}  A={a_v:+.2f}  L={l_v:.2f}  M={m_v:.2f}",
                    transform=axes[0, 0].transAxes, ha='center', va='bottom',
                    fontsize=SINGLE_STATS_FONTSIZE, family='monospace',
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor='gray', linewidth=0.5))

    # SongUnet panel (formerly Regression)
    plot_sal_panel(axes[0, 1], S_unet, A_unet, L_unet, "SongUnet",
                   marker="^", edgecolor=COLOR_UNET, **panel_kwargs)
    mean_fc_unet = cmap_mean(norm_mean(meanLoc_unet))
    axes[0, 1].scatter(
        mean_unet[0], mean_unet[1], s=SINGLE_MEAN_SIZE, marker="^",
        edgecolor=mean_fc_unet, linewidth=SINGLE_MEAN_LINEWIDTH, facecolor=mean_fc_unet,
    )
    add_quadrant_inset(axes[0, 1], S_unet, A_unet, fontsize=SINGLE_QUADRANT_FONTSIZE)
    legend_unet = [
        mlines.Line2D([], [], color="lightgray", marker="o", linestyle="None",
                      markersize=SINGLE_LEGEND_DOT_MARKERSIZE,
                      markerfacecolor="lightgray", markeredgecolor="black",
                      label="Individual Forecasts"),
        mlines.Line2D([], [], color=mean_fc_unet, marker="^", linestyle="None",
                      markersize=SINGLE_LEGEND_MEAN_MARKERSIZE,
                      markerfacecolor=mean_fc_unet, markeredgewidth=SINGLE_MEAN_LINEWIDTH,
                      label="Ensemble Mean")
    ]
    axes[0, 1].legend(handles=legend_unet, loc="lower left", fontsize=SINGLE_LEGEND_FONTSIZE)
    s_v = np.nanmean(S_unet); a_v = np.nanmean(A_unet); l_v = np.nanmean(L_unet)
    m_v = (np.abs(s_v) + np.abs(a_v) + np.abs(l_v)) / 3
    axes[0, 1].text(0.5, 0.3, f"S={s_v:+.2f}  A={a_v:+.2f}  L={l_v:.2f}  M={m_v:.2f}",
                    transform=axes[0, 1].transAxes, ha='center', va='bottom',
                    fontsize=SINGLE_STATS_FONTSIZE, family='monospace',
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor='gray', linewidth=0.5))

    # Corrdiff panel (formerly Diffusion Ensemble)
    plot_sal_panel(axes[0, 2], S_diff, A_diff, L_diff, "Corrdiff",
                   marker="D", edgecolor=COLOR_DIFF, **panel_kwargs)
    mean_fc_diff = cmap_mean(norm_mean(meanLoc_diff))
    axes[0, 2].scatter(
        mean_diff[0], mean_diff[1], s=SINGLE_MEAN_SIZE, marker="D",
        edgecolor=mean_fc_diff, linewidth=SINGLE_MEAN_LINEWIDTH, facecolor=mean_fc_diff,
    )
    add_quadrant_inset(axes[0, 2], S_diff, A_diff, fontsize=SINGLE_QUADRANT_FONTSIZE)
    legend_diff = [
        mlines.Line2D([], [], color="lightgray", marker="o", linestyle="None",
                      markersize=SINGLE_LEGEND_DOT_MARKERSIZE,
                      markerfacecolor="lightgray", markeredgecolor="black",
                      label="Individual Forecasts"),
        mlines.Line2D([], [], color=mean_fc_diff, marker="D", linestyle="None",
                      markersize=SINGLE_LEGEND_MEAN_MARKERSIZE,
                      markerfacecolor=mean_fc_diff, markeredgewidth=SINGLE_MEAN_LINEWIDTH,
                      label="Ensemble Mean")
    ]
    axes[0, 2].legend(handles=legend_diff, loc="lower left", fontsize=SINGLE_LEGEND_FONTSIZE)
    s_v = np.nanmean(S_diff); a_v = np.nanmean(A_diff); l_v = np.nanmean(L_diff)
    m_v = (np.abs(s_v) + np.abs(a_v) + np.abs(l_v)) / 3
    axes[0, 2].text(0.5, 0.3, f"S={s_v:+.2f}  A={a_v:+.2f}  L={l_v:.2f}  M={m_v:.2f}",
                    transform=axes[0, 2].transAxes, ha='center', va='bottom',
                    fontsize=SINGLE_STATS_FONTSIZE, family='monospace',
                    bbox=dict(facecolor="white", alpha=0.85, edgecolor='gray', linewidth=0.5))

    # ========== Second row: Comprehensive comparison panel ==========
    ax_means = axes[1, 0]
    axes[1, 1].axis('off')
    axes[1, 2].axis('off')

    ax_means.set_title("All Models Comparison", fontsize=COMPARISON_FONTSIZE)
    ax_means.set_xlim([-2, 2])
    ax_means.set_ylim([-2, 2])
    ax_means.set_xlabel("Amplitude", fontsize=COMPARISON_FONTSIZE)
    ax_means.set_ylabel("Structure", fontsize=COMPARISON_FONTSIZE)

    # Plot the set mean
    ax_means.scatter(
        mean_era5[0], mean_era5[1], s=COMPARISON_SCATTER_SIZE, marker="o",
        edgecolor=cmap_mean(norm_mean(meanLoc_era5)), linewidth=COMPARISON_MARKER_LINEWIDTH,
        facecolor=cmap_mean(norm_mean(meanLoc_era5)), label="ERA5"
    )
    ax_means.scatter(
        mean_unet[0], mean_unet[1], s=COMPARISON_SCATTER_SIZE, marker="^",
        edgecolor=cmap_mean(norm_mean(meanLoc_unet)), linewidth=COMPARISON_MARKER_LINEWIDTH,
        facecolor=cmap_mean(norm_mean(meanLoc_unet)), label="SongUnet"
    )
    ax_means.scatter(
        mean_diff[0], mean_diff[1], s=COMPARISON_SCATTER_SIZE, marker="D",
        edgecolor=cmap_mean(norm_mean(meanLoc_diff)), linewidth=COMPARISON_MARKER_LINEWIDTH,
        facecolor=cmap_mean(norm_mean(meanLoc_diff)), label="Corrdiff"
    )

    ax_means.axhline(0, color="black", linewidth=COMPARISON_AXIS_LINEWIDTH)
    ax_means.axvline(0, color="black", linewidth=COMPARISON_AXIS_LINEWIDTH)
    ticks = np.arange(-2, 2.25, 0.5)
    ax_means.set_xticks(ticks)
    ax_means.set_yticks(ticks)
    fmt = mpl.ticker.FormatStrFormatter("%.1f")
    ax_means.xaxis.set_major_formatter(fmt)
    ax_means.yaxis.set_major_formatter(fmt)
    ax_means.tick_params(direction='in', which='both', labelsize=COMPARISON_FONTSIZE)

    # Add numerical summary
    s_era5_mean = np.nanmean(S_era5)
    a_era5_mean = np.nanmean(A_era5)
    l_era5_mean = np.nanmean(L_era5)
    weighted_era5 = (np.abs(s_era5_mean) + np.abs(a_era5_mean) + np.abs(l_era5_mean)) / 3

    s_unet_mean = np.nanmean(S_unet)
    a_unet_mean = np.nanmean(A_unet)
    l_unet_mean = np.nanmean(L_unet)
    weighted_unet = (np.abs(s_unet_mean) + np.abs(a_unet_mean) + np.abs(l_unet_mean)) / 3

    s_diff_mean = np.nanmean(S_diff)
    a_diff_mean = np.nanmean(A_diff)
    l_diff_mean = np.nanmean(L_diff)
    weighted_diff = (np.abs(s_diff_mean) + np.abs(a_diff_mean) + np.abs(l_diff_mean)) / 3

    # The legend is placed at the bottom outside the figure (arranged horizontally and does not occupy space within the figure)
    legend_handles = [
        mlines.Line2D([], [], marker="o", linestyle="None",
                     markersize=COMPARISON_LEGEND_MARKERSIZE,
                     markerfacecolor=cmap_mean(norm_mean(meanLoc_era5)),
                     markeredgecolor=cmap_mean(norm_mean(meanLoc_era5)),
                     markeredgewidth=COMPARISON_MARKER_LINEWIDTH,
                     label="ERA5"),
        mlines.Line2D([], [], marker="^", linestyle="None",
                     markersize=COMPARISON_LEGEND_MARKERSIZE,
                     markerfacecolor=cmap_mean(norm_mean(meanLoc_unet)),
                     markeredgecolor=cmap_mean(norm_mean(meanLoc_unet)),
                     markeredgewidth=COMPARISON_MARKER_LINEWIDTH,
                     label="SongUnet"),
        mlines.Line2D([], [], marker="D", linestyle="None",
                     markersize=COMPARISON_LEGEND_MARKERSIZE,
                     markerfacecolor=cmap_mean(norm_mean(meanLoc_diff)),
                     markeredgecolor=cmap_mean(norm_mean(meanLoc_diff)),
                     markeredgewidth=COMPARISON_MARKER_LINEWIDTH,
                     label="Corrdiff"),
    ]
    ax_means.legend(handles=legend_handles,
                    loc="lower center",
                    ncol=3,
                    frameon=True, framealpha=0.9,
                    fontsize=COMPARISON_FONTSIZE)

    # Numerical summaries are placed above the legend at the bottom of the figure
    mono = dict(family="monospace")
    row = "{:<11s}  S={:>+1.2f}   A={:>+1.2f}   L={:>1.2f}   M={:>1.2f}"
    txt = "\n".join([
        row.format("ERA5:", s_era5_mean, a_era5_mean, l_era5_mean, weighted_era5),
        row.format("SongUnet:", s_unet_mean, a_unet_mean, l_unet_mean, weighted_unet),
        row.format("Corrdiff:", s_diff_mean, a_diff_mean, l_diff_mean, weighted_diff),
    ])
    ax_means.text(
        0.5, 0.22, txt,
        transform=ax_means.transAxes,
        ha='center', va='bottom',
        fontsize=COMPARISON_FONTSIZE,
        bbox=dict(facecolor="white", alpha=0.85, edgecolor='gray', linewidth=0.5),
        **mono
    )

    # ========== Add color scale ==========
    cax = axes[1, 1]

    # Reds color scale (mean) - placed on the left
    sm = mpl.cm.ScalarMappable(norm=norm_mean, cmap=cmap_mean)
    cbar1 = fig.colorbar(sm, ax=cax, fraction=0.75, pad=0.0)
    cbar1.set_label("Location (Mean)", fontsize=COLORBAR_LABEL_FONTSIZE)
    cbar1.ax.tick_params(direction='in', which='both', labelsize=COLORBAR_TICK_FONTSIZE)

    # jet color scale (individual prediction, dynamic range) - placed on the right
    sm_individual = mpl.cm.ScalarMappable(norm=norm_individual, cmap=cmap_individual)
    cbar2 = fig.colorbar(sm_individual, ax=cax, fraction=0.92, pad=0.0)
    cbar2.set_label("Location (Individual)", fontsize=COLORBAR_LABEL_FONTSIZE)
    cbar2.ax.tick_params(direction='in', which='both', labelsize=COLORBAR_TICK_FONTSIZE)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Image saved to: {save_path}")
    plt.close(fig)


# -------------------------------
# Perform drawing
# -------------------------------
if __name__ == "__main__":
    output_file = output_dir / "SAL_comparison.png"
    print(f"Start drawing SAL comparison chart...")
    plot_sal_comparison(sal_era5, sal_unet, sal_diffusion, output_file)

    all_L_individual = np.concatenate([
        sal_era5[..., 2].reshape(-1),
        sal_unet[..., 2].reshape(-1),
        sal_diffusion[..., 2].reshape(-1),
    ])
    all_L_individual = all_L_individual[~np.isnan(all_L_individual)]
    norm_individual = mpl.colors.Normalize(
        vmin=np.nanmin(all_L_individual), vmax=np.nanmax(all_L_individual)
    )
    all_L_mean = np.array([
        np.nanmean(sal_era5[..., 2]),
        np.nanmean(sal_unet[..., 2]),
        np.nanmean(sal_diffusion[..., 2]),
    ])
    norm_mean = mpl.colors.Normalize(vmin=np.nanmin(all_L_mean), vmax=np.nanmax(all_L_mean))
    colorbar_file = output_dir / "SAL_Colorbar_panel.png"
    plot_sal_colorbar_panel(norm_individual, norm_mean, str(colorbar_file))
    print(f"Finish! The image is saved in: {output_file}")
    print(f"Color bar images are saved in: {colorbar_file}")
