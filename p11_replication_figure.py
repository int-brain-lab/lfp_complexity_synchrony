"""Step 11: figures/rev_fig6 (replication with the frozen model). Points are mouse means, coloured by the area of the mouse's first recording."""
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from p06_revised_figures import br, save, ticks, W, RESULTS, HERE
R = HERE / "replication"; D = pd.read_csv(R / "results.csv"); C = pd.read_csv(R / "controls.csv").set_index("pid"); A = D[D.primary & D.r2_lzc12.notna()].copy()
Q = pd.read_csv(RESULTS / "rev_models.csv"); q = Q[(Q.model == "cv_all") & (Q.cv == "mouse") & (Q.scope == "still") & (Q.target == "lzc12")]
for c in ("wake_rate_lzc4", "wake_rate_lzc12"): A[c] = A.pid.map(C[c])
rgb = lambda a: br.rgb[br.acronym2index(a)[1][0][0]] / 255
rng = np.random.default_rng(0); LO = -1.0


def strip(ax, d, c, x):
    g = d[d[c].notna()].groupby("mouse"); v = g[c].mean(); k = [rgb(a) for a in g.area.first()]
    ax.scatter(x + rng.uniform(-.2, .2, len(v)), np.maximum(v, LO), s=8, c=k, edgecolor="k", lw=.25, zorder=3); ax.plot([x - .3, x + .3], [d[c].median()] * 2, "k-", lw=1.6, zorder=4)
    return int((v < LO).sum())


f, ax = plt.subplots(1, 3, figsize=(W, 2.2), gridspec_kw=dict(width_ratios=[1.05, .9, 1.35], wspace=.42))
a = ax[0]; a.scatter(rng.uniform(-.2, .2, len(q)), q.r2, s=8, c=".75", edgecolor="k", lw=.25, zorder=3); a.plot([-.3, .3], [q.r2.median()] * 2, "k-", lw=1.6, zorder=4)
nb = [strip(a, d, "r2_lzc12", i + 1) for i, d in enumerate((A, A[A.sleep], A[~A.sleep]))]; print("mice below axis per column", nb)
a.set_xticks(range(4), ["Disc-\novery", "New\nmice", "New,\n≥30\nNREM", "New,\n<30\nNREM"], fontsize=5.6); a.set_ylabel("$R^2$, population CV")
a = ax[1]; a.scatter(A.n_nrem + 1, np.maximum(A.r2_lzc12, LO), s=8, c=[rgb(x) for x in A.area], edgecolor="k", lw=.25); a.set_xscale("log"); a.set_xticks([1, 31, 301], ["0", "30", "300"]); a.minorticks_off(); a.set_xlabel("NREM epochs in recording"); a.set_ylabel("$R^2$, frozen model"); print("recordings below axis", int((A.r2_lzc12 < LO).sum()))
a = ax[2]
for i, c in enumerate(("rho_lzc4", "nooff_lzc4", "wake_nooff_lzc4", "wake_rate_lzc4", "rho_pnorm")): strip(a, A, c, i)
a.set_xticks(range(5), ["All\nimmobile", "No OFF\nperiod", "Wake,\nno OFF", "Wake,\nno OFF,\ncontrols", "Normal-\nised LZC"], fontsize=5.6); a.set_ylabel(r"$\rho$, population CV and LZC")
for i, x in enumerate(ax): ticks(x, x=False); x.axhline(0, color=".6", lw=.5, ls="--", zorder=0); x.text(-.2, 1.04, "abc"[i], transform=x.transAxes, fontweight="bold", fontsize=8)
save(f, "rev_fig6")
