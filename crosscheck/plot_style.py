"""Shared plotting style for all figures: mplhep (CMS look, without an experiment label) and 2D histograms with
labelled colorbars.

Figure sizes in the plotting scripts are about twice the printed size, so that font size 17 prints at ~8.5 pt.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mplhep as hep  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

BLUE, ORANGE, GREEN, GREY, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#6b6b6b", "#7b4fc9"
CMAP = "viridis"


def use(fontsize=17):
    """Reset matplotlib and apply the mplhep CMS style with a common font size."""
    plt.rcdefaults()
    hep.style.use("CMS")
    plt.rcParams.update({"font.size": fontsize, "axes.labelsize": fontsize, "axes.titlesize": fontsize,
                         "xtick.labelsize": fontsize - 2, "ytick.labelsize": fontsize - 2,
                         "legend.fontsize": fontsize - 3, "legend.frameon": False, "savefig.bbox": "tight",
                         "lines.linewidth": 2.0})


def hist2d(ax, x, y, bins, label="events", cmap=CMAP, log=True):
    """2D histogram of (x, y) with mplhep.hist2dplot: log colour scale, empty bins masked, labelled colorbar."""
    H, xe, ye = np.histogram2d(np.asarray(x), np.asarray(y), bins=bins)
    vmax = max(H.max(), 2)
    H = np.where(H > 0, H, np.nan)                      # empty bins are left blank
    art = hep.hist2dplot(H, xe, ye, ax=ax, cmap=cmap, norm=LogNorm(vmin=1, vmax=vmax) if log else None,
                         cbarextend=False, flow=None)
    art.cbar.set_label(label)
    return art


def hist1d(ax, values, bins, weights=None, density=False, **kw):
    """1D step histogram drawn with mplhep.histplot."""
    kw.setdefault("lw", 2.0)
    H, e = np.histogram(np.asarray(values), bins=bins, weights=weights, density=density)
    return hep.histplot(H, e, ax=ax, histtype=kw.pop("histtype", "step"), flow=None, **kw)
