"""m_a versus coupling: existing bounds against the benchmarks (JCAP style of the project notebooks).
Usage:  python plot_bounds_vs_ma.py [folder with bounds_curves_ma25/50/100.json]   (default: tables_new, else the current folder)
Output: figures_bounds/bounds_vs_ma.pdf      y axis: g_agg = 4/f_a [TeV^-1] (log); each bound excludes everything ABOVE its curve."""
import json, sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullLocator
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# ---------- JCAP plotting style (same as the cell in every notebook of the project) ----------
JCAP_WIDTH = 246          # single column [pt]
NORD = {"red": ["#D62728"], "blue": ["#1F77B4", "#17BECF"], "orange": ["#FF7F0E"], "yellow": ["#BCBD22"], "green": ["#2CA02C"],
        "purple": ["#9467BD"], "navy": ["#2E3440", "#3B4252", "#434C5E", "#4C566A"], "gray": ["#7F7F7F"]}

def fig_size(width=JCAP_WIDTH, ratio="golden", fraction=1, subplots=(1, 1)):
    """fraction = 1: one column; fraction = 2: two columns (a full-width figure)."""
    ratio_ = (5 ** 0.5 - 1) / 2 if ratio == "golden" else (1 if ratio == "square" else ratio)
    rows, cols = subplots
    w = width * fraction / 72.27
    return w, w * ratio_ * (rows / cols)

plt.style.use('classic')
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif', 'Times New Roman', 'Computer Modern Roman'],
    'font.size': 10, 'axes.labelsize': 10, 'axes.titlesize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8,
    'figure.facecolor': 'white', 'axes.linewidth': 0.8, 'xtick.major.width': 0.8, 'ytick.major.width': 0.8,
    'xtick.minor.width': 0.6, 'ytick.minor.width': 0.6, 'xtick.major.size': 3.5, 'ytick.major.size': 3.5,
    'xtick.minor.size': 2.0, 'ytick.minor.size': 2.0, 'axes.grid': False, 'grid.linewidth': 0.5, 'lines.linewidth': 1.0,
    'text.usetex': False, 'mathtext.fontset': 'dejavuserif', 'figure.dpi': 600, 'savefig.dpi': 600,
    'savefig.bbox': 'tight', 'savefig.pad_inches': 0.05})

FIG_DIR, SAVE_FIGS = "figures_bounds", True
def save_fig(fig, name):
    """save a vector PDF (figures_bounds/<name>.pdf)"""
    if SAVE_FIGS:
        os.makedirs(FIG_DIR, exist_ok=True)
        fig.savefig(f"{FIG_DIR}/{name}.pdf")

# ---------- colours: green = allowed, grey = excluded; each bound is a line with its own colour and line style ----------
C_OK, C_EX = "#98DF8A", "#E3E6EA"                            # allowed (light green) / excluded by at least one bound (light grey)
C_PH, C_TP, C_GL, C_FIT = NORD["blue"][0], NORD["navy"][0], NORD["red"][0], NORD["purple"][0]   # photon, top, gluon limit lines; fit reach
BOUNDS = [("g_photon", C_PH, "-", "photon coupling"), ("g_top", C_TP, "--", "top coupling"),
          ("g_gluon_weak", C_GL, "-.", "gluon-fusion diphoton limit")]

folder = sys.argv[1] if len(sys.argv) > 1 else ("tables_new" if os.path.isdir("tables_new") else ".")
MAS = [25, 50, 100]
data = {m: json.load(open(os.path.join(folder, f"bounds_curves_ma{m}.json"))) for m in MAS}
nan = lambda v: np.nan if v is None else v
# convert g_agg from GeV^-1 (as stored in the JSON files) to TeV^-1
for m in MAS:
    for p in data[m]["panels"]:
        for key in ("g_photon", "g_top", "g_gluon_weak", "g_gluon_strong", "g_orig", "g_resc"):
            if p.get(key) is not None: p[key] = p[key] * 1e3
        p["g_fit"] = {n: (None if v is None else v * 1e3) for n, v in p["g_fit"].items()}
npan = len(data[25]["panels"])
fig, axs = plt.subplots(1, npan, figsize=fig_size(fraction=2, ratio=0.56), squeeze=False); axs = axs[0]
top = 1.0e3     # upper edge of the shaded regions [TeV^-1]
for k, ax in enumerate(axs):
    P = {m: data[m]["panels"][k] for m in MAS}
    cur = lambda key: np.array([nan(P[m][key]) for m in MAS], float)
    ax.set_facecolor(C_OK)
    allg = np.concatenate([cur(x) for x in ("g_photon", "g_top", "g_gluon_weak", "g_gluon_strong", "g_orig", "g_resc")]); allg = allg[np.isfinite(allg)]
    lo = 10 ** np.floor(np.log10(allg.min()) - 0.3)
    xs = np.geomspace(20, 125, 300)
    def curve(key):          # limit curve on a fine grid, joined between the three masses (straight in log-log) and flat beyond them
        y = cur(key); ok = np.isfinite(y)
        return np.exp(np.interp(np.log(xs), np.log(np.array(MAS)[ok]), np.log(y[ok]))) if ok.any() else None
    env = [c for c in (curve(b[0]) for b in BOUNDS + [("g_gluon_strong", 0, 0, 0)]) if c is not None]
    ax.fill_between(xs, np.min(env, axis=0), top, facecolor=C_EX, zorder=2)                    # excluded by at least one bound
    for key, col, ls, _ in BOUNDS:
        c = curve(key)
        if c is not None: ax.plot(xs, c, ls, color=col, lw=1.6, zorder=3)
    cs = curve("g_gluon_strong"); cw = curve("g_gluon_weak")
    if cs is not None and cw is not None and not np.allclose(cs, cw, rtol=1e-3): ax.plot(xs, cs, ":", color=C_GL, lw=1.6, zorder=3)   # strong-limit variant
    ax.plot(MAS, cur("g_orig"), "s", mfc="white", mec="k", ms=5, zorder=5)                   # reference benchmark (f_a = 10 TeV)
    for m in MAS:
        p = P[m]
        ax.plot(m, p["g_resc"], "o", color="k", ms=5, zorder=6)                              # rescaled benchmark
        if p["fit_sees"]: ax.plot(m, p["g_resc"], "o", mfc="none", mec="k", ms=10, mew=1.0, zorder=6)   # the fit still excludes part of the plane there
    for name, ls in (("classifier templates", "-"), ("rate, loose", "--")):      # fit 95% C.L. reach: the fit excludes part of the scan plane at g >= this curve
        y = np.array([nan((P[m].get("g_fit") or {}).get(name)) for m in MAS], float); ok = np.isfinite(y)
        if ok.any(): ax.plot(np.array(MAS)[ok], y[ok], ls, color=C_FIT, lw=1.5, marker="^", ms=4, zorder=7)
    t = P[25]["truth"]
    ax.set_title(rf"$(C_{{GG}}, C_{{a\phi}}) = ({t[0]:g}, {t[1]:g})$", fontsize=9)
    ax.set_yscale("log"); ax.set_xscale("log"); ax.set_xticks(MAS); ax.set_xticklabels(MAS); ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.set_xlim(20, 125); ax.set_ylim(lo, top)
    ax.set_xlabel(r"$m_a$ [GeV]")
    if k == 0: ax.set_ylabel(r"$g_{a\gamma\gamma}=4/f_a$ [TeV$^{-1}$]")
h = [Patch(fc=C_OK, ec="0.4"), Patch(fc=C_EX, ec="0.4"),
     Line2D([], [], color=C_PH, ls="-", lw=1.6), Line2D([], [], color=C_TP, ls="--", lw=1.6), Line2D([], [], color=C_GL, ls="-.", lw=1.6),
     Line2D([], [], marker="s", mfc="white", mec="k", ls="", ms=5), Line2D([], [], marker="o", color="k", ls="", ms=5),
     (Line2D([], [], marker="o", color="k", ls="", ms=5), Line2D([], [], marker="o", mfc="none", mec="k", ls="", ms=10, mew=1.0)),
     Line2D([], [], color=C_FIT, lw=1.5, marker="^", ms=4), Line2D([], [], color=C_FIT, lw=1.5, ls="--", marker="^", ms=4)]
l = ["green: allowed by all bounds", "grey: excluded by at least one bound",
     "blue line: photon coupling limit", "navy dashed: top coupling limit", "red dash-dot: gluon-fusion diphoton limit",
     r"square: reference benchmark ($f_a=10$ TeV)", "dot: rescaled benchmark", "circled dot: fit excludes part of the plane",
     "purple solid: fit 95% C.L. reach (classifier)", "purple dashed: fit 95% C.L. reach (rate)"]
from matplotlib.legend_handler import HandlerTuple
fig.legend(h, l, loc="upper center", ncol=3, fontsize=7, frameon=False, numpoints=1, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)})
fig.tight_layout(rect=(0, 0, 1, 0.79))
save_fig(fig, "bounds_vs_ma")
print("saved", f"{FIG_DIR}/bounds_vs_ma.pdf")