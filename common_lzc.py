"""Shared paths and helpers. Set LFP_FILE to the compressed LFP if it is not in data/ (see README.md)."""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LFPACK_FILE = Path(os.environ.get("LFP_FILE", HERE / "data" / "lf_compressed_v05_a2p5_fine_all_bwm.h5"))
SCORES_NEON = HERE / "labels" / "neon"
ARGON_SCORES = HERE / "labels" / "argon"
FS = 250.0
EPOCH = 4.0
_BR = None


def brain_regions():
    global _BR
    if _BR is None:
        from iblatlas.regions import BrainRegions
        _BR = BrainRegions()
    return _BR


def robust_z_engaged(x: np.ndarray, eng: np.ndarray) -> np.ndarray:
    """Robust z-score relative to engaged active-task baseline (0 label leakage)."""
    m = eng & np.isfinite(x)
    if m.sum() < 20:
        m = np.isfinite(x)
    med = float(np.median(x[m]))
    mad = float(np.median(np.abs(x[m] - med)) * 1.4826) + 1e-9
    return (x - med) / mad


def roc_auc_mw(pos: np.ndarray, neg: np.ndarray) -> float:
    """Mann-Whitney ROC AUC for P(pos > neg); returns NaN if <5 valid samples."""
    from scipy.stats import mannwhitneyu
    pos = np.asarray(pos, float)
    neg = np.asarray(neg, float)
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if pos.size < 5 or neg.size < 5:
        return float("nan")
    u = mannwhitneyu(pos, neg, alternative="two-sided").statistic
    return float(u / (pos.size * neg.size))


def nature_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.5,
        "axes.labelsize": 7.5,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.0,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.2,
        "ytick.major.size": 2.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "savefig.dpi": 300,
        "figure.dpi": 150,
    })


def panel(ax, letter: str, x: float = -0.12, y: float = 1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8.5, fontweight="bold", va="bottom")
