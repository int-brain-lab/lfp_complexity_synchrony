"""Step 10: controls on the replication, chosen AFTER seeing the p09 results (post hoc) -> replication/controls.csv, controls.json"""
import json
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import rankdata
from p01_extract_laminar_bridge import HERE
from p05_revised_analysis import summ
R = HERE / "replication"; F = json.loads((R / "frozen_model.json").read_text())


def res(v, C): return v - C @ np.linalg.lstsq(C, v, rcond=None)[0]
def pr(x, y, C):                                         # rank correlation after regressing covariates out of the ranks
    C = np.column_stack([np.ones(len(x))] + C); return np.corrcoef(res(rankdata(x), C), res(rankdata(y), C))[0, 1]


def one(f):
    Z = dict(np.load(f)); r = dict(pid=str(Z["pid"]), mouse=str(Z["subject"]), n_units=int(Z["n_units"]))
    if "cv_all" not in Z: return r
    post = Z["post"].astype(bool); still = post & ~Z["moving"].astype(bool); lab = Z["labels"]; cv = Z["cv_all"].astype(float); t = Z["t"].astype(float); rate = Z["rate_all"].astype(float); off = Z["off_all"]
    r.update(n_nrem=int((post & (lab == 2)).sum()), off_frac_epochs=float((off[still] > 0).mean())); rng = np.random.default_rng(1)
    nb = np.convolve((off > 0).astype(int), [1, 1, 1], "same") == 0     # no OFF period in this or either neighbouring epoch (the 12-s LZC window)
    for tg in ("lzc4", "lzc12"):
        y = Z[tg].astype(float); ok = still & np.isfinite(y) & np.isfinite(cv)
        if ok.sum() < 100: continue
        zy = (y - np.nanmean(y[post])) / np.nanstd(y[post]); zx = np.clip((cv - np.nanmean(cv[post])) / np.nanstd(cv[post]), -5, 5)
        r[f"r2max_{tg}"] = np.corrcoef(zx[ok], zy[ok])[0, 1] ** 2; r[f"slope_{tg}"] = np.polyfit(zx[ok], zy[ok], 1)[0]
        for nm, k in (("wake", ok & (lab == 1) & nb), ("any", ok & nb)):
            if k.sum() < 60: continue
            T = (t[k] - t[k].mean()) / t[k].std(); D = [T, T ** 2, T ** 3]; rt = rankdata(rate[k]) / k.sum(); x, w = cv[k], y[k]
            r[f"{nm}_raw_{tg}"] = pr(x, w, []); r[f"{nm}_drift_{tg}"] = pr(x, w, D); r[f"{nm}_rate_{tg}"] = pr(x, w, D + [rt, rt ** 2])
            C = np.column_stack([np.ones(len(x))] + D); a, b = res(rankdata(x), C), res(rankdata(w), C); n = len(a); s = rng.integers(max(5, n // 10), n - max(5, n // 10), 500)
            q = np.array([np.corrcoef(np.roll(a, i), b)[0, 1] for i in s]); r[f"{nm}_shiftp_{tg}"] = (1 + (q <= np.corrcoef(a, b)[0, 1]).sum()) / 501; r[f"{nm}_null_{tg}"] = np.median(q)
    return r


if __name__ == "__main__":
    with Pool(8) as p: D = pd.DataFrame(p.map(one, sorted((R / "features").glob("*.npz"))))
    D["primary"] = ~D.mouse.isin(F["mice"]); D.to_csv(R / "controls.csv", index=False); A = D[D.primary & D.r2max_lzc12.notna()]; st = {}
    rs = pd.read_csv(R / "results.csv").set_index("pid").r2_lzc12; A = A.assign(r2=A.pid.map(rs))
    for c in [c for c in A if c.endswith(("lzc4", "lzc12"))]:
        d = A[A[c].notna()]
        if "shiftp" in c: st[c] = dict(n_sig=int((d[c] < .05).sum()), n=len(d)); print(c, st[c]); continue
        s = st[c] = summ(d[c].values, d.mouse.values); print(f"{c:20s} {s['median_sess']:+.3f} CI [{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}] >0 {s['n_pos']}/{s['n_sess']} mice {d.mouse.nunique()} p={s['p']:.1e}")
    for nm, k in (("many NREM (>=139, the discovery minimum)", A.n_nrem >= 139), ("wake no-OFF, units<80", A.n_units < 80), ("units>=80", A.n_units >= 80), ("OFF in >=10% of epochs", A.off_frac_epochs >= .1)):
        d = A[k]; s = summ(d.r2.values, d.mouse.values); w = d[d.wake_drift_lzc4.notna()]; q = summ(w.wake_drift_lzc4.values, w.mouse.values) if len(w) > 4 else None
        st[nm] = dict(r2=s, wake_drift=q); print(nm, len(d), "R2 %.2f [%.2f %.2f]" % (s["median_sess"], *s["ci"]), "| wake no-OFF rho", q and round(q["median_sess"], 2), q and q["n_sess"])
    st["discovery_r2_nrem_corr"] = float(A[["r2", "n_nrem"]].corr("spearman").iloc[0, 1]); print("rho(R2, NREM epochs)", st["discovery_r2_nrem_corr"], "| median fraction of still epochs with OFF", A.off_frac_epochs.median())
    (R / "controls.json").write_text(json.dumps(st, indent=1, default=float))
