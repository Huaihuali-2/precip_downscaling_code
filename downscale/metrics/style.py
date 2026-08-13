"""Shared matplotlib styling for publication figures in this directory."""
from __future__ import annotations


from pathlib import Path

PLOT_DPI = 300
FIG_SIZE = (8.0, 5.0)

TITLE_FONTSIZE = 12
LABEL_FONTSIZE = 11
TICK_FONTSIZE = 10
LEGEND_FONTSIZE = 10

FONT_DIR = Path(__file__).resolve().parent / "fonts"


def _register_local_arial() -> None:
    """Register bundled Arial.ttf when the system font is unavailable."""
    from matplotlib import font_manager

    arial_path = FONT_DIR / "Arial.ttf"
    if not arial_path.is_file():
        return
    for f in font_manager.fontManager.ttflist:
        if f.fname == str(arial_path):
            return
    font_manager.fontManager.addfont(str(arial_path))


def apply_publication_style() -> None:
    import matplotlib.pyplot as plt

    _register_local_arial()
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans", "sans-serif"],
            "font.size": TICK_FONTSIZE,
            "axes.titlesize": TITLE_FONTSIZE,
            "axes.labelsize": LABEL_FONTSIZE,
            "xtick.labelsize": TICK_FONTSIZE,
            "ytick.labelsize": TICK_FONTSIZE,
            "legend.fontsize": LEGEND_FONTSIZE,
            "axes.titleweight": "normal",
            "axes.labelweight": "normal",
        }
    )


def add_legend(ax, **kwargs):
    """Legend with identical typography across all figures in this directory."""
    defaults = {
        "fontsize": LEGEND_FONTSIZE,
        "framealpha": 0.9,
        "handlelength": 1.8,
        "handletextpad": 0.6,
        "borderpad": 0.4,
        "labelspacing": 0.35,
    }
    defaults.update(kwargs)
    return ax.legend(**defaults)


def save_figure(fig, path: Path, dpi: int = PLOT_DPI) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
