"""Step 9: test the frozen model on the replication recordings (replication/PROTOCOL.md) -> replication/results.csv, stats.json."""
import json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score
from p01_extract_laminar_bridge import HERE
from p05_revised_analysis import summ, residual
R = HERE / "replication"; F = json.loads((R / "frozen_model.json").read_text()); TG = ["lzc12", "lzc4", "slope", "bip12", "pnorm"]


def z(v, m):
    m = m & np.isfinite(v); return (v - v[m].mean()) / v[m].std()


rows = []
for f in sorted((R / "features").glob("*.npz")):
    Z = dict(np.load(f)); r = dict(pid=str(Z["pid"]), mouse=str(Z["subject"]), n_units=int(Z["n_units"]))
    if "cv_all" in Z:
        post = Z["post"].astype(bool); still = post & ~Z["moving"].astype(bool); lab = Z["labels"]; cv = Z["cv_all"].astype(float)
        x = np.clip(np.nan_to_num(z(cv, post)), -5, 5); r.update(area=str(Z["area"]), n_still=int(still.sum()), n_nrem=int((post & (lab == 2)).sum()))
        for t in TG:
            v = Z[t].astype(float)
            if np.isfinite(v[still]).sum() < 100 or v[post & np.isfinite(v)].std() == 0: continue
            y = z(v, post); m = still & np.isfinite(y); c = F["coef"][t]; p = c["intercept"] + c["slope"] * x
            r[f"r2_{t}"] = r2_score(y[m], p[m]); r[f"rho_{t}"] = spearmanr(x[m], y[m])[0]
            a, b = residual(y[m], lab[m], Z["t"][m]), residual(x[m], lab[m], Z["t"][m]); r[f"within_{t}"] = np.corrcoef(a, b)[0, 1]
            for nm, k in (("nooff", m & (Z["off_all"] == 0)), ("wake_nooff", m & (Z["off_all"] == 0) & (lab == 1))):
                r[f"n_{nm}"] = int(k.sum())
                if k.sum() >= 60: r[f"{nm}_{t}"] = spearmanr(x[k], y[k])[0]
        y = z(Z["lzc12"].astype(float), post); q = z(Z["rate_all"].astype(float), post); m = still & np.isfinite(y); r["rho_rate"] = spearmanr(q[m], y[m])[0]
    rows.append(r)
D = pd.DataFrame(rows); D["primary"] = ~D.mouse.isin(F["mice"]); D["sleep"] = D.n_nrem >= 30; D.to_csv(R / "results.csv", index=False)
A = D[D.r2_lzc12.notna()]; st = dict(n_extracted=len(D), n_few_units=int((D.n_units < 30).sum()), n_analysed=len(A), n_primary=int(A.primary.sum()), mice_primary=int(A[A.primary].mouse.nunique()))
print(st)
for g, d in (("primary", A[A.primary]), ("primary, sleep", A[A.primary & A.sleep]), ("primary, little sleep", A[A.primary & ~A.sleep]), ("discovery mice", A[~A.primary])):
    st[g] = {}
    for c in [k for k in d.columns if k.split("_")[0] in ("r2", "rho", "within", "nooff", "wake")]:
        if d[c].notna().sum() >= 5: st[g][c] = summ(d[c].values, d.mouse.values)
    print("\n==", g, len(d), "recordings", d.mouse.nunique(), "mice")
    for c, s in st[g].items(): print(f"{c:22s} median {s['median_sess']:+.3f} mouse CI [{s['ci'][0]:+.3f},{s['ci'][1]:+.3f}] >0 in {s['n_pos']}/{s['n_sess']}  p={s['p'] if s['p'] is None else round(s['p'], 14)}")
(R / "stats.json").write_text(json.dumps(st, indent=1))
