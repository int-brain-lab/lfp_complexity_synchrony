"""Step 6 (revision): figures/rev_fig1..5.pdf from results/rev_*.csv."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from common_lzc import nature_style, panel, brain_regions
from p01_extract_laminar_bridge import RESULTS, PILOT_PROBES, HERE
from p02_analyze_bridge import broad_region, fit_predict_universal
from p05_revised_analysis import load

FIG = HERE / "figures"; W = 183 / 25.4
AREA = {e: a for e, _, a in PILOT_PROBES}
MK = {"Visual": "o", "Somatosensory": "s", "Motor": "^", "Retrosplenial": "D"}
SC = {1: "#bdbdbd", 2: "#3b6fb6", 3: "#d1495b"}
br = brain_regions()
col = {a: br.rgb[br.acronym2index(a)[1][0][0]] / 255 for a in set(AREA.values())}
nature_style()
plt.rcParams.update({"font.sans-serif": ["Arial", "Liberation Sans", "Noto Sans", "DejaVu Sans"], "axes.labelsize": 7, "xtick.labelsize": 6.3, "ytick.labelsize": 6.3})


def pts(ax, e, x, y, s=15, **k):
    for i, a, b in zip(e, np.broadcast_to(x, len(e)), y):
        if np.isfinite(b): ax.scatter(a, b, s=s, color=col[AREA[i]], marker=MK[broad_region(AREA[i])], edgecolor="k", lw=.4, zorder=3, **k)


def ticks(ax, x=True, y=True):
    if x: ax.xaxis.set_major_locator(MaxNLocator(2, min_n_ticks=2))
    if y: ax.yaxis.set_major_locator(MaxNLocator(2, min_n_ticks=2))


def legend(ax, **k):
    h = [plt.Line2D([], [], marker=m, ls="", mfc=col[a], mec="k", mew=.4, ms=4, label=r) for (r, m), a in zip(MK.items(), ("VISp", "SSp-tr", "MOp", "RSPv"))]
    ax.legend(handles=h, frameon=False, handletextpad=.2, borderpad=0, **k)


def save(f, n): f.savefig(FIG / f"{n}.pdf", bbox_inches="tight"); f.savefig(FIG / f"{n}.png", dpi=200, bbox_inches="tight"); plt.close(f)


def strip(ax, E, cols, labels, w=.28, seed=0):
    r = np.random.default_rng(seed)
    for i, c in enumerate(cols):
        v = np.asarray(c, float); pts(ax, E, i + r.uniform(-.17, .17, len(v)), v, s=11)
        ax.plot([i - w, i + w], [np.nanmedian(v)] * 2, "k-", lw=1.6, zorder=4)
    ax.set_xticks(range(len(cols)), labels); ax.axhline(0, color=".6", lw=.5, ls="--", zorder=0)


def fig1():
    S = load(); i = next(k for k, s in enumerate(S) if s["e"] == "dda5fc59"); s = S[i]
    tr = [j for j in range(len(S)) if S[j]["mouse"] != s["mouse"]]
    f, ax = plt.subplots(4, 1, figsize=(W, 3.5), sharex=True, gridspec_kw=dict(height_ratios=[.25, 1, 1, .9], hspace=.38))
    t = s["t"] / 60; m = (t > 78) & (t < 104) & s["post"]
    for k, c in SC.items(): ax[0].bar(t[m], (s["lab"][m] == k) * 1., width=4 / 60, color=c)
    ax[0].set_axis_off()
    for x, k, c in ((.0, 1, "Wake"), (.07, 2, "NREM"), (.15, 3, "REM")): ax[0].text(x, 1.25, c, color={1: "#777777"}.get(k, SC[k]), transform=ax[0].transAxes, fontsize=6.5, fontweight="bold")
    y = s["y"]["lzc12"]; Xs = [q["X"]["cv_all"][q["post"]][:, None] for q in S]; Xs[i] = s["X"]["cv_all"][:, None]
    p, _ = fit_predict_universal(Xs, [q["y"]["lzc12"][q["post"]] for q in S], tr, i)
    ax[1].plot(t[m], y[m], color="k", lw=.9, label="Measured LZC"); ax[1].plot(t[m], p[m], color="#e07b00", lw=.9, label="Predicted from population CV (other mice)")
    ax[1].legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, .95), borderpad=0); ax[1].set_ylabel("LZC (z)")
    ax[2].plot(t[m], s["Z"]["cv_all"][m], color="#7a3b8f", lw=.8); ax[2].set_ylabel("Population CV")
    ax[3].plot(t[m], s["Z"]["off_all"][m], color="#2a7f8e", lw=.8); ax[3].set_ylabel("OFF fraction"); ax[3].set_xlabel("Time in session (min)")
    for a, l in zip((ax[0], ax[1], ax[2], ax[3]), "abcd"): panel(a, l, x=-.085, y=1.0)
    for a in ax[1:]: ticks(a); a.yaxis.set_label_coords(-.06, .5)
    ax[3].set_xticks([80, 90, 100]); ax[3].set_xlim(78, 104)
    save(f, "rev_fig1")


def fig2():
    M = pd.read_csv(RESULTS / "rev_models.csv"); q = M[(M.scope == "still") & (M.target == "lzc12")]
    P = q[q.cv == "mouse"].pivot(index="e", columns="model", values="r2"); E = P.index
    f = plt.figure(figsize=(W, 4.3)); g = f.add_gridspec(2, 3, hspace=.75, wspace=.5)
    a = f.add_subplot(g[0, :2]); ms = ["rate_all", "rates", "burst", "coupling", "nonsync", "cv_all", "sync", "spikes", "labels", "labels+cv_all", "labels+spikes"]
    strip(a, E, [P[m] for m in ms], ["Mean\nrate", "RS/FS\nrates", "L5\nbursts", "Coupl.,\nspk LZC", "All but\nsync.", "Pop. CV\nonly", "CV +\nOFF", "All\nspikes", "State\nlabels", "Labels\n+ CV", "Labels\n+ spikes"])
    a.axvline(7.5, color=".7", lw=.6); a.set_ylabel("Held-out-mouse $R^2$"); a.set_ylim(-.75, .95); a.set_yticks([-.5, 0, .5]); a.tick_params(axis="x", labelsize=5.4); panel(a, "a", x=-.09, y=1.1)
    legend(a, ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.02), fontsize=6)
    b = f.add_subplot(g[0, 2]); pts(b, E, P["cv_all"].values, P["spikes"].values); b.plot([-.5, .75], [-.5, .75], ":", c=".5", lw=.7); b.set(xlabel="$R^2$, population CV only", ylabel="$R^2$, 13 spike features"); ticks(b); panel(b, "b", x=-.25)
    for j, (x, yy, xl, yl, l) in enumerate(((q[(q.cv == "mouse") & (q.model == "spikes")], q[(q.cv == "mouse+region") & (q.model == "spikes")], "$R^2$, mouse held out", "$R^2$, mouse and\nregion held out", "c"),
                                          (q[(q.cv == "within") & (q.model == "spikes")], q[(q.cv == "mouse") & (q.model == "spikes")], "$R^2$, fitted within session", "$R^2$, mouse held out", "d"))):
        c = f.add_subplot(g[1, j]); x, yy = x.set_index("e").r2.loc[E], yy.set_index("e").r2.loc[E]
        pts(c, E, x.values, yy.values); c.plot([-.2, .8], [-.2, .8], ":", c=".5", lw=.7); c.set(xlabel=xl, ylabel=yl); ticks(c); panel(c, l, x=-.22)
    c = f.add_subplot(g[1, 2]); r = [q[(q.cv == "mouse") & (q.model == m)].set_index("e").r_within.loc[E] for m in ("rate_all", "cv_all", "spikes")]
    strip(c, E, r, ["Mean rate", "Pop. CV", "All spikes"]); c.set_ylabel("Within-state $r$ (detrended)"); ticks(c, x=False); panel(c, "e", x=-.22)
    save(f, "rev_fig2")


def fig3():
    V = pd.read_csv(RESULTS / "rev_validity.csv").set_index("e"); M = pd.read_csv(RESULTS / "rev_models.csv"); E = V.index
    f, ax = plt.subplots(1, 4, figsize=(W, 1.95), gridspec_kw=dict(wspace=.62, width_ratios=[1, 1, 1.05, 1.7]))
    ok = V.other_forebrain.astype(str) == "True"
    a = ax[0]; o = V[ok]
    for e, r in o.iterrows(): a.plot([0, 1], [r.auc_own_lzc12, r.auc_other_lzc12], color=".7", lw=.6, zorder=1)
    pts(a, o.index, 0, o.auc_own_lzc12.values); pts(a, o.index, 1, o.auc_other_lzc12.values)
    a.set_xticks([0, 1], ["Same\nprobe", "Second\nprobe"]); a.set_xlim(-.4, 1.4); a.set_ylim(.5, 1.02); a.set_yticks([.5, .75, 1]); a.set_ylabel("AUC, NREM vs quiet wake"); a.set_xlabel("Source of labels")
    b = ax[1]; strip(b, E, [V.pupil_lzc12, V.pupil_bip12, V.pupil_cv], ["LZC", "Bipolar\nLZC", "Pop.\nCV"]); b.set_ylabel(r"Spearman $\rho$ with pupil (still)"); b.set_ylim(-1, 1); b.set_yticks([-1, 0, 1])
    c = ax[2]; g = lambda t: M[(M.target == t) & (M.model == "spikes") & (M.cv == "mouse") & (M.scope == "still")].set_index("e").r2.loc[E].values
    pts(c, E, g("lzc12"), g("bip12")); c.plot([-.2, .8], [-.2, .8], ":", c=".5", lw=.7); c.set(xlabel="$R^2$, average reference", ylabel="$R^2$, bipolar"); ticks(c)
    d = ax[3]; strip(d, E, [g(t) for t in ("lzc12", "lzc4", "slope", "pnorm")], ["LZC\n12 s", "LZC\n4 s", "1/f\nslope", "Phase-\nnorm."]); d.set_ylabel("Held-out-mouse $R^2$"); d.set_yticks([0, .4, .8])
    for q, l in zip(ax, "abcd"): panel(q, l, x=-.42)
    legend(ax[1], ncol=4, loc="lower left", bbox_to_anchor=(-1.1, 1.12), fontsize=6)
    save(f, "rev_fig3")


def fig4():
    D = pd.read_csv(RESULTS / "rev_depth.csv").pivot(index="e", columns="layer", values="z"); Y = pd.read_csv(RESULTS / "rev_layers_yield.csv").set_index("e")
    f, ax = plt.subplots(1, 4, figsize=(W, 2.0), gridspec_kw=dict(wspace=.6, width_ratios=[1.1, 1, 1, 1.35]))
    a = ax[0]; L = ["L1", "L23", "L4", "L5", "L6"]
    for e, r in D.iterrows(): a.plot(r[L].values, range(5), "-", color=col[AREA[e]], lw=.7, marker=MK[broad_region(AREA[e])], ms=2.6, mec="k", mew=.25)
    a.plot(D[L].median(), range(5), "k-", lw=1.8); a.set_yticks(range(5), ["L1", "L2/3", "L4", "L5", "L6"]); a.invert_yaxis(); a.set_xlabel("NREM LZC (z)"); ticks(a, y=False)
    for b, m, n in ((ax[1], "cv", "CV"), (ax[2], "off", "OFF fraction")):
        x, y = Y[f"{m}_L23"].abs(), Y[f"{m}_L5"].abs(); k = x.notna() & y.notna()
        pts(b, Y.index[k], x[k].values, y[k].values); b.plot([0, .9], [0, .9], ":", c=".5", lw=.7); b.set(xlabel=fr"$|\rho|$, L2/3 {n}", ylabel=fr"$|\rho|$, L5 {n}", xlim=(0, .95), ylim=(0, .95), xticks=[0, .4, .8], yticks=[0, .4, .8])
    c = ax[3]; N = [5, 10, 20, 32, 50, 100]
    for g, cc, lb in (("all", "k", "All layers"), ("noL5", "#c2571a", "Without L5")):
        ns = N if g == "all" else N[:5]; A = np.array([Y[f"y_{g}_{n}"] for n in ns])
        for j, e in enumerate(Y.index):
            if g == "all": c.plot(ns, A[:, j], color="#d1495b" if e == "fc43390d" else ".8", lw=1.2 if e == "fc43390d" else .6, zorder=2 if e == "fc43390d" else 1)
        c.plot(ns, np.nanmedian(A, 1), "o-", color=cc, lw=1.6, ms=3, label=lb, zorder=4)
    c.plot([], [], color="#d1495b", lw=1.2, label="fc43390d"); c.set_xscale("log"); c.set_xticks([5, 20, 100], ["5", "20", "100"]); c.minorticks_off(); c.set_yticks([-.8, -.4, 0]); c.set_xlabel("Units sampled at random"); c.set_ylabel(r"$\rho$ (population CV, LZC)")
    c.legend(frameon=False, fontsize=5.6, loc="lower left", bbox_to_anchor=(-.1, 1.0), ncol=3, borderpad=0, columnspacing=.8, handlelength=1.2)
    for q, l in zip(ax, "abcd"): panel(q, l, x=-.3)
    save(f, "rev_fig4")


def fig5():
    P = pd.read_csv(RESULTS / "rev_states.csv"); K = pd.read_csv(RESULTS / "rev_csd.csv"); st = ["qw", "nrem", "rem"]
    f = plt.figure(figsize=(W, 4.0)); g = f.add_gridspec(2, 12, hspace=.6, wspace=14)
    rem = P[P.state == "rem"].e.unique()
    for j, (ft, yl) in enumerate((("cv_all", "Population CV"), ("off_L5", "L5 OFF fraction"), ("spklzc_L5", "L5 spike-train LZC"), ("rate_L5_FS", "L5 FS rate (Hz)"))):
        a = f.add_subplot(g[0, 3 * j:3 * j + 3]); w = P[P.feature == ft].pivot(index="e", columns="state", values="v")
        for e, r in w.iterrows():
            R = e in rem; a.plot([0, 1] + ([2] if R else []), r[st[:3 if R else 2]].values, "-", color="k" if R else ".78", lw=.9 if R else .6, zorder=2 if R else 1)
            if R: pts(a, [e] * 3, np.arange(3), r[st].values, s=12)
        a.set_xticks(range(3), ["Quiet\nwake", "NREM", "REM"]); a.set_ylabel(yl); ticks(a, x=False); panel(a, "abcd"[j], x=-.45)
    a = f.add_subplot(g[1, :4]); w = P[P.feature == "burst_excess"].pivot(index="e", columns="state", values="v")
    for e, r in w.iterrows(): a.plot([0, 1], [r.qw, r.nrem], color=".75", lw=.6, zorder=1)
    pts(a, w.index, 0, w.qw.values, s=12); pts(a, w.index, 1, w.nrem.values, s=12); a.axhline(0, color=".6", lw=.5, ls="--"); a.set_xticks([0, 1], ["Quiet wake", "NREM"]); a.set_xlim(-.4, 1.4); a.set_ylabel("L5 burst fraction\n(observed $-$ jittered)"); ticks(a, x=False); panel(a, "e", x=-.3)
    n = K[K.state == "NREM"]
    for j, (m, tl) in enumerate((("unmatched", "Unmatched"), ("matched", "Slow-wave matched"))):
        a = f.add_subplot(g[1, 4 + 4 * j:8 + 4 * j]); b_ = a.get_position(); a.set_position([b_.x0 + .035, b_.y0, b_.width - .035, b_.height]); pts(a, n.e.values, n.angle.values, n[m].values); a.axhline(0, color=".6", lw=.5, ls="--"); a.axvline(30, color=".6", lw=.5, ls=":")
        a.set_yscale("symlog", linthresh=50); a.set_ylim(-2000, 700); a.set_yticks([-1000, 0, 100], ["$-$1000", "0", "100"]); a.minorticks_off(); a.set_xlim(0, 80); a.set_xticks([0, 30, 60]); a.set_title(tl, fontsize=7); a.set_xlabel("Probe angle (°)"); a.set_ylabel(r"L5 $\Delta$CSD ($\mu$V mm$^{-2}$)", labelpad=0); panel(a, "fg"[j], x=-.3)
    save(f, "rev_fig5")


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as ex: [q.result() for q in [ex.submit(h) for h in (fig1, fig2, fig3, fig4, fig5)]]
