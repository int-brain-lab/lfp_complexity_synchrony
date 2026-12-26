"""Step 5 (revision): all statistics of the revised manuscript -> results/rev_*.csv, results/rev_stats.json.

Held-out unit = mouse. Predictors = spikes only. Cohort statistics are on mouse means (sessions of a mouse
averaged first); confidence intervals are bootstraps over mice.
"""
from __future__ import annotations
import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from common_lzc import roc_auc_mw, robust_z_engaged
from p01_extract_laminar_bridge import PILOT_PROBES, RESULTS, ARGON_SCORES
from p02_analyze_bridge import broad_region, standardize_session_unsupervised, fit_predict_universal

MOUSE = {"dda5fc59": "CSHL059", "57b5ae8f": "CSHL059", "034e726f": "CSHL045", "51e53aff": "NYU-45", "537677fe": "NYU-45",
         "58b1e920": "ibl_witten_29", "821f1883": "ibl_witten_29", "86b6ba67": "ibl_witten_29", "15b69921": "MFD_07",
         "ecb5520d": "CSHL051", "0deb75fb": "CSHL053", "ebce500b": "MFD_09", "fc43390d": "NYU-47",
         "4aa1d525": "ZFM-01936", "ff4187b5": "ZM_2241", "81a78eac": "CSH_ZAD_026"}
OTHER = {"dda5fc59": "8169d556", "034e726f": "5e84c8e7", "51e53aff": "18be19f9", "ecb5520d": "e55266c7", "fc43390d": "89606895",
         "ff4187b5": "dc7e9403", "81a78eac": "5011eba9", "57b5ae8f": "c42574be", "537677fe": "76f16631", "86b6ba67": "366dabe3"}
SYNC = ["off_L5", "off_all", "cv_L5", "cv_all"]
BURST = ["burst_frac_L5_RS", "burst_rate_L5_RS"]
RATE = ["rate_L5_RS", "rate_L5_FS", "ie_logratio_L5", "ie_logratio_all"]
COUP = ["spk_corr_L23_L5", "spklzc_L5", "spklzc_all"]
SPK = SYNC + BURST + RATE + COUP
MODELS = {"cv_all": ["cv_all"], "sync": SYNC, "burst": BURST, "rates": RATE, "coupling": COUP,
          "nonsync": BURST + RATE + COUP, "spikes": SPK, "labels": ["isN", "isR"],
          "labels+cv_all": ["isN", "isR", "cv_all"], "labels+spikes": ["isN", "isR"] + SPK,
          "spikes+csd": SPK + ["csd_gamma_corr", "csd_delta_corr"], "cv_corr": ["cv_corr_all"], "rate_all": ["rate_all"]}
TARGETS = ["lzc12", "lzc4", "slope", "pnorm", "bip12", "bip4", "bipslope"]
rho = lambda a, b: float(spearmanr(a, b)[0])


def load():
    S = []
    for e, pid, area in PILOT_PROBES:
        f = RESULTS / f"bridge_{e}_{pid[:8]}.npz"
        if not f.exists(): continue
        Z = dict(np.load(f)); C = dict(np.load(RESULTS / f"ctrl_{e}.npz")); Z.update({k: C[k] for k in ("cv_corr_all", "rate_all")})
        lab = Z["labels_argon"]; post = Z["t"] > float(Z["t_eng_end"]); eng = Z["engaged"].astype(bool)
        still = post & ~Z["moving"].astype(bool); s = int(Z["sup_bi"])
        feats = sorted({f for m in MODELS.values() for f in m} - {"isN", "isR"})
        X = dict(zip(feats, standardize_session_unsupervised(Z, feats, post).T)); X["isN"] = (lab == 2) * 1.; X["isR"] = (lab == 3) * 1.
        raw = dict(lzc12=Z["depth_hilb_12s"][s], lzc4=Z["depth_hilb_4s"][s], slope=Z["depth_slope_1_45"][s], pnorm=Z["sup_pnorm"],
                   bip12=C["bip_lzc_12s"], bip4=C["bip_lzc_4s"], bipslope=C["bip_slope"])
        y = {}
        for k, v in raw.items():
            v = v.astype(float); m = post & np.isfinite(v); y[k] = (v - v[m].mean()) / v[m].std()
        S.append(dict(e=e, pid=pid, area=area, reg=broad_region(area), mouse=MOUSE[e], Z=Z, C=C, lab=lab, post=post, still=still, eng=eng,
                      qw=still & (lab == 1), nrem=post & (lab == 2), rem=post & (lab == 3), X=X, y=y, t=Z["t"]))
    return S


def residual(v, lab, t):
    """Remove state means and, within state, a linear trend in time."""
    v = v.copy()
    for c in np.unique(lab):
        m = lab == c
        v[m] = v[m] - np.polyval(np.polyfit(t[m] - t[m].mean(), v[m], 1), t[m] - t[m].mean()) if m.sum() > 10 else 0 * v[m]
    return v


def fit_target(tn):
    S = load(); n = range(len(S)); rows, wts = [], []
    for scope in ("still", "post"):
        ys = [s["y"][tn][s[scope]] for s in S]
        for mn, fl in MODELS.items():
            Xs = [np.column_stack([s["X"][f] for f in fl])[s[scope]] for s in S]
            for i in n:
                tr = {"mouse": [j for j in n if S[j]["mouse"] != S[i]["mouse"]]}
                if mn in ("spikes", "cv_all", "sync"):
                    tr["mouse+region"] = [j for j in tr["mouse"] if S[j]["reg"] != S[i]["reg"]]
                y = ys[i]; ok = np.isfinite(y); lab = S[i]["lab"][S[i][scope]]; t = S[i]["t"][S[i][scope]]
                for cvn, idx in tr.items():
                    p, w = fit_predict_universal(Xs, ys, idx, i)
                    ry, rp = residual(y[ok], lab[ok], t[ok]), residual(p[ok], lab[ok], t[ok])
                    N = ok & (lab == 2)
                    r = dict(target=tn, scope=scope, model=mn, cv=cvn, e=S[i]["e"], mouse=S[i]["mouse"], reg=S[i]["reg"], n=int(ok.sum()),
                             r2=r2_score(y[ok], p[ok]), rho=rho(y[ok], p[ok]),
                             r_within=float(np.corrcoef(ry, rp)[0, 1]) if rp.std() > 1e-9 else np.nan,
                             rho_nrem=rho(y[N], p[N]) if p[N].std() > 1e-9 else np.nan,
                             auc_nrem=roc_auc_mw(p[lab == 1], p[lab == 2]), auc_rem=roc_auc_mw(p[lab == 3], p[lab == 2]))
                    if mn in ("spikes", "cv_all") and cvn == "mouse":
                        rng = np.random.default_rng(i); pp, yy = p[ok], y[ok]; m = len(yy)
                        q = [rho(yy, np.roll(pp, rng.integers(m // 10, m - m // 10))) for _ in range(500)]
                        r["p_shift"] = (1 + np.sum(np.array(q) >= r["rho"])) / 501
                    rows.append(r)
                    if mn == "spikes" and cvn == "mouse": wts += [dict(target=tn, scope=scope, e=S[i]["e"], feature=f, w=a) for f, a in zip(fl, w)]
                # same features, fitted within the session (5 contiguous blocks)
                if mn in ("spikes", "cv_all", "labels"):
                    Xi, yi = Xs[i][ok], y[ok]; p = np.zeros(len(yi))
                    for b in np.array_split(np.arange(len(yi)), 5):
                        k = np.setdiff1d(np.arange(len(yi)), b); p[b] = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit(Xi[k], yi[k]).predict(Xi[b])
                    rows.append(dict(target=tn, scope=scope, model=mn, cv="within", e=S[i]["e"], mouse=S[i]["mouse"], reg=S[i]["reg"], n=len(yi), r2=r2_score(yi, p), rho=rho(yi, p)))
    return rows, wts


def bymouse(x, mouse):
    return pd.Series(np.asarray(x, float)).groupby(np.asarray(mouse)).mean().dropna().values


def summ(x, mouse, null=0.0):
    """Session median, mouse-level Wilcoxon and bootstrap CI (over mice) of the mouse mean values."""
    v = bymouse(x, mouse); rng = np.random.default_rng(0)
    b = np.median(rng.choice(v, (10000, len(v))), 1)
    p = float(wilcoxon(v - null).pvalue) if len(v) >= 5 and np.any(v != null) else None
    return dict(median_sess=float(np.nanmedian(x)), median_mouse=float(np.median(v)), ci=[float(q) for q in np.quantile(b, [.025, .975])],
                n_sess=int(np.isfinite(np.asarray(x, float)).sum()), n_mice=len(v), n_pos=int((np.asarray(x, float) > null).sum()), p=p)


def main():
    S = load(); mouse = [s["mouse"] for s in S]; st = {"n_sess": len(S), "n_mice": len(set(mouse))}
    with ProcessPoolExecutor(7) as ex: R = list(ex.map(fit_target, TARGETS))
    M = pd.DataFrame([r for a, _ in R for r in a]); M.to_csv(RESULTS / "rev_models.csv", index=False)
    pd.DataFrame([r for _, a in R for r in a]).to_csv(RESULTS / "rev_weights.csv", index=False)
    g = lambda t, m, c="mouse", sc="still": M[(M.target == t) & (M.model == m) & (M.cv == c) & (M.scope == sc)].set_index("e").loc[[s["e"] for s in S]]
    mo = {}
    for sc in ("still", "post"):
        for t in TARGETS:
            for m in MODELS:
                a = g(t, m, sc=sc); k = f"{t}|{sc}|{m}"
                mo[k] = {c: summ(a[c], mouse, .5 if "auc" in c else 0) for c in ("r2", "rho", "r_within", "rho_nrem", "auc_nrem", "auc_rem") if a[c].notna().sum() >= 5}
                if "p_shift" in a and m in ("spikes", "cv_all"): mo[k]["n_shift_sig"] = int((a.p_shift < .05).sum())
                if m != "spikes": mo[k]["r2_minus_spikes"] = summ(a.r2 - g(t, "spikes", sc=sc).r2, mouse)
            mo[f"{t}|{sc}|labels+spikes"]["r2_minus_labels"] = summ(g(t, "labels+spikes", sc=sc).r2 - g(t, "labels", sc=sc).r2, mouse)
            mo[f"{t}|{sc}|labels+cv_all"]["r2_minus_labels"] = summ(g(t, "labels+cv_all", sc=sc).r2 - g(t, "labels", sc=sc).r2, mouse)
            for m in ("spikes", "cv_all"):
                mo[f"{t}|{sc}|{m}"]["r2_region_held_out"] = summ(g(t, m, "mouse+region", sc).r2, mouse)
                mo[f"{t}|{sc}|{m}"]["region_minus_mouse"] = summ(g(t, m, "mouse+region", sc).r2 - g(t, m, sc=sc).r2, mouse)
                mo[f"{t}|{sc}|{m}"]["within_session"] = summ(g(t, m, "within", sc).r2, mouse)
                mo[f"{t}|{sc}|{m}"]["heldout_minus_within"] = summ(g(t, m, sc=sc).r2 - g(t, m, "within", sc).r2, mouse)
    st["models"] = mo

    # independent state evidence: labels of the second probe, and pupil
    rows = []
    for s in S:
        r = dict(e=s["e"], mouse=s["mouse"], area=s["area"]); y = s["y"]; q = s["still"]
        cv = s["X"]["cv_all"]
        for k in ("lzc12", "lzc4", "bip12"): r[f"auc_own_{k}"] = roc_auc_mw(y[k][s["qw"]], y[k][s["nrem"]]); r[f"aucR_own_{k}"] = roc_auc_mw(y[k][s["rem"]], y[k][s["nrem"]])
        r["auc_own_cv"] = roc_auc_mw(cv[s["nrem"]], cv[s["qw"]])
        if s["e"] in OTHER:
            f = next(ARGON_SCORES.glob(OTHER[s["e"]] + "*.npz")); A = np.load(f); l = A["labels"]; n = min(len(l), len(q))
            r["other_forebrain"] = bool(A["forebrain_eligible"]); w, nn = q[:n] & (l[:n] == 1), s["post"][:n] & (l[:n] == 2)
            r["n_other_nrem"], r["n_other_qw"] = int(nn.sum()), int(w.sum())
            if min(nn.sum(), w.sum()) >= 20:
                for k in ("lzc12", "lzc4", "bip12"): r[f"auc_other_{k}"] = roc_auc_mw(y[k][:n][w], y[k][:n][nn])
                r["auc_other_cv"] = roc_auc_mw(cv[:n][nn], cv[:n][w])
        p = s["Z"]["pupil_z"].astype(float); m = q & np.isfinite(p)
        r["n_pupil"] = int(m.sum())
        if m.sum() >= 60:
            for k in ("lzc12", "lzc4", "bip12"): r[f"pupil_{k}"] = rho(p[m], y[k][m])
            r["pupil_cv"] = rho(p[m], cv[m])
        m = q & np.isfinite(y["lzc4"]) & np.isfinite(y["slope"])
        r["lzc4_slope"] = rho(y["lzc4"][m], y["slope"][m]); r["lzc12_bip12"] = rho(y["lzc12"][m], y["bip12"][m])
        r["n_nrem"], r["n_rem"], r["n_qw"] = int(s["nrem"].sum()), int(s["rem"].sum()), int(s["qw"].sum())
        rows.append(r)
    V = pd.DataFrame(rows); V.to_csv(RESULTS / "rev_validity.csv", index=False)
    ok = V.other_forebrain == True
    st["validity"] = {c: summ(V[c].where(ok) if "other" in c else V[c], mouse, .5 if "auc" in c else 0) for c in V.columns if c.split("_")[0] in ("auc", "aucR", "pupil", "lzc4", "lzc12")}

    # layers: LZC depth profile, one value per column; synchrony with matched unit counts; yield
    rows = []
    for s in S:
        bl = s["Z"]["blayers"].astype(str)
        z = np.array([robust_z_engaged(x.astype(float), s["eng"]) for x in s["Z"]["depth_hilb_12s"]])
        for L in ("L1", "L23", "L4", "L5", "L6"):
            m = bl == L
            if m.any(): rows.append(dict(e=s["e"], mouse=s["mouse"], layer=L, z=float(np.median([np.median(z[i][s["nrem"]]) for i in np.flatnonzero(m)])),
                 auc=float(np.median([roc_auc_mw(z[i][s["qw"]], z[i][s["nrem"]]) for i in np.flatnonzero(m)]))))
    D = pd.DataFrame(rows); D.to_csv(RESULTS / "rev_depth.csv", index=False)
    pz = D.pivot(index="e", columns="layer", values="z"); dm = [MOUSE[e] for e in pz.index]
    st["depth_median"] = pz.median().to_dict(); st["depth_auc"] = D.groupby("layer").auc.median().to_dict()
    st["depth_L5_minus"] = {k: summ(pz.L5 - pz[k], dm) for k in ("L1", "L23", "L4", "L6")}
    rows = []
    for s in S:
        q = s["still"]; y = s["y"]["lzc12"]; m = q & np.isfinite(y); c = s["C"]
        def ar(A): return float(np.median([rho(a[m], y[m]) for a in A if np.nanstd(a[m]) > 0]))
        r = dict(e=s["e"], mouse=s["mouse"], n_units=int(pd.read_csv(RESULTS / "pilot_probes_meta.csv").set_index("eid8").n_ctx_units[s["e"]]), n_match=int(c["n_match"]), angle=float(c["angle"]))
        if "cv_match_L5" in c:
            for g_ in ("L5", "L23"): r[f"cv_{g_}"] = ar(c[f"cv_match_{g_}"]); r[f"off_{g_}"] = ar(c[f"off_match_{g_}"])
        for g_ in ("all", "noL5"):
            for n in (5, 10, 20, 32, 50, 100):
                if f"cv_yield_{g_}_{n}" in c: r[f"y_{g_}_{n}"] = ar(c[f"cv_yield_{g_}_{n}"])
        r["cv_full"] = ar([s["X"]["cv_all"]]); r["cv_corr"] = ar([s["X"]["cv_corr_all"]]); r["rate"] = ar([s["X"]["rate_all"]])
        rows.append(r)
    Y = pd.DataFrame(rows); Y.to_csv(RESULTS / "rev_layers_yield.csv", index=False)
    st["layer_match"] = dict(cv=summ(Y.cv_L5.abs() - Y.cv_L23.abs(), mouse), off=summ(Y.off_L5.abs() - Y.off_L23.abs(), mouse), cv_L5=float(Y.cv_L5.median()), cv_L23=float(Y.cv_L23.median()))
    st["yield"] = {c: dict(med=float(Y[c].median()), n=int(Y[c].notna().sum())) for c in Y.columns if c.startswith("y_")}
    st["noL5_minus_all"] = {n: summ(Y[f"y_noL5_{n}"].abs() - Y[f"y_all_{n}"].abs(), mouse) for n in (20, 32)}
    st["cv_rho"] = {c: summ(Y[c], mouse) for c in ("cv_full", "cv_corr", "rate")}

    # states, paired within column
    rows = []
    for s in S:
        for f in ("rate_L5_FS", "rate_L23_FS", "rate_L5_RS", "rate_L23_RS", "off_L5", "cv_all", "spklzc_L5", "burst_frac_L5_RS"):
            v = s["Z"][f].astype(float)
            for k in ("qw", "nrem", "rem"):
                if s[k].sum() >= 10 and np.isfinite(v[s[k]]).any(): rows.append(dict(e=s["e"], mouse=s["mouse"], feature=f, state=k, v=float(np.nanmedian(v[s[k]])), n=int(s[k].sum())))
        c = s["C"]
        for k in ("qw", "nrem", "rem"):
            if s[k].sum() >= 10 and c["b_tot"][s[k]].sum() > 200:
                T = c["b_tot"][s[k]].sum(); o, u = c["b_obs"][s[k]].sum() / T, c["b_null"][s[k]].sum() / T
                for nme, val in (("burst_obs", o), ("burst_null", u), ("burst_excess", o - u)): rows.append(dict(e=s["e"], mouse=s["mouse"], feature=nme, state=k, v=float(val), n=int(s[k].sum())))
    P = pd.DataFrame(rows); P.to_csv(RESULTS / "rev_states.csv", index=False)
    st["states"] = {}
    for f, d in P.groupby("feature"):
        w = d.pivot(index="e", columns="state", values="v"); mm = [MOUSE[e] for e in w.index]
        st["states"][f] = {"nrem-qw": summ(w.nrem - w.qw, mm), "qw": float(w.qw.median()), "nrem": float(w.nrem.median())}
        if "rem" in w and w.rem.notna().any(): st["states"][f].update({"rem-nrem": summ(w.rem - w.nrem, mm), "rem-qw": summ(w.rem - w.qw, mm), "rem5": w.dropna().round(3).to_dict("index")})

    # burst CSD
    rows = []
    for s in S:
        c = s["C"]; l5 = s["Z"]["blayers"].astype(str) == "L5"
        for k in ("Wake", "NREM"):
            if f"csd_match_{k}" in c: rows.append(dict(e=s["e"], mouse=s["mouse"], area=s["area"], angle=float(c["angle"]), state=k, n=int(c[f"csd_n_{k}"]),
                matched=float(c[f"csd_match_{k}"][l5][:, 36:45].mean()), unmatched=float(c[f"csd_unmatch_{k}"][l5][:, 36:45].mean())))
    K = pd.DataFrame(rows); K.to_csv(RESULTS / "rev_csd.csv", index=False)
    st["csd"] = {f"{k}|{r}|{m}": summ(-d[m], d.mouse) for k in ("Wake", "NREM") for r, d in (("radial", K[(K.state == k) & (K.angle < 30)]), ("all", K[K.state == k])) for m in ("matched", "unmatched")}
    (RESULTS / "rev_stats.json").write_text(json.dumps(st, indent=1))
    f = lambda d: f"{d['median_sess']:.3f} CI[{d['ci'][0]:.3f},{d['ci'][1]:.3f}] pos {d['n_pos']}/{d['n_sess']} mice {d['n_mice']} p={d['p']}"
    for t in TARGETS:
        print("\n==", t)
        for m in MODELS:
            k = mo[f"{t}|still|{m}"]; print(f"{m:14s} R2 {f(k['r2'])} | within r {k.get('r_within',{}).get('median_sess',float('nan')):.2f} | vs spikes {k['r2_minus_spikes']['median_sess'] if 'r2_minus_spikes' in k else 0:+.3f} p={k.get('r2_minus_spikes',{}).get('p')}")
        for m in ("spikes", "cv_all"):
            k = mo[f"{t}|still|{m}"]; print("  ", m, {q: f(k[q]) for q in ("r2_region_held_out", "region_minus_mouse", "within_session", "heldout_minus_within")}, k["n_shift_sig"])
        print("   labels+spikes-labels", f(mo[f"{t}|still|labels+spikes"]["r2_minus_labels"]), "| +cv", f(mo[f"{t}|still|labels+cv_all"]["r2_minus_labels"]))
        print("   auc", {q: f(mo[f"{t}|still|{m}"][q]) for m in ("spikes",) for q in ("auc_nrem", "auc_rem", "r_within", "rho_nrem")})
    print("\nVALIDITY"); [print(k, f(v)) for k, v in st["validity"].items()]
    print("\nDEPTH", st["depth_median"], st["depth_auc"]); [print(k, f(v)) for k, v in st["depth_L5_minus"].items()]
    print("MATCH", st["layer_match"]); print("YIELD", st["yield"]); print({k: f(v) for k, v in st["noL5_minus_all"].items()}, {k: f(v) for k, v in st["cv_rho"].items()})
    print("\nSTATES"); [print(k, v["qw"], v["nrem"], {q: f(v[q]) for q in ("nrem-qw", "rem-nrem", "rem-qw") if q in v}) for k, v in st["states"].items()]
    print("\nCSD (sink positive)"); [print(k, f(v)) for k, v in st["csd"].items()]; print(K.round(1).to_string()); print(Y.round(2).to_string()); print(V.round(2).to_string())


if __name__ == "__main__":
    main()
