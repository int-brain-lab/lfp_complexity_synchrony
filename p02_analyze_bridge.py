"""Step 2 (15-Session Scale-Up): Analyze laminar LFP/CSD profiles, layer- & cell-type-specific
cellular correlates, within-session blocked-CV variance partitioning, paired non-parametric
statistics, Leave-One-Session-Out (LOSO) & Leave-One-Area-Out (LOAO) universal 4-axis model
generalization, L5 burst-triggered apical CSD coupling, and NREM UP-state latencies.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr, wilcoxon
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

HERE = Path(__file__).resolve().parent

from common_lzc import roc_auc_mw, robust_z_engaged
from p01_extract_laminar_bridge import PILOT_PROBES, RESULTS

FAMILIES = {
    "Bistability (OFF/CV)": ["off_L5", "off_L23", "off_L6", "cv_L5", "cv_L23"],
    "RS Bursting (L5/L23/L6)": ["burst_frac_L5_RS", "burst_rate_L5_RS", "burst_frac_L23_RS", "burst_frac_L6_RS"],
    "E/I & Cell-Type Rates": ["rate_L5_RS", "rate_L5_FS", "rate_L23_RS", "rate_L23_FS", "ie_logratio_L5", "ie_logratio_all"],
    "Laminar Coupling & SpkLZC": ["csd_gamma_corr", "csd_delta_corr", "spk_corr_L23_L5", "spklzc_L5", "spklzc_L23"],
}

# Compact, non-redundant universal 4-axis feature set across granular & agranular cortex
UNIVERSAL_FAMILIES = {
    "Bistability (OFF/CV)": ["off_L5", "off_all", "cv_L5", "cv_all"],
    "RS Bursting": ["burst_frac_L5_RS", "burst_rate_L5_RS"],
    "E/I & Cell-Type Rates": ["rate_L5_RS", "rate_L5_FS", "ie_logratio_L5", "ie_logratio_all"],
    "Laminar Coupling & SpkLZC": ["csd_gamma_corr", "csd_delta_corr", "spk_corr_L23_L5", "spklzc_L5", "spklzc_all"],
}

ALL_CELL_FEATS = [
    "off_all", "off_L23", "off_L5", "off_L6",
    "cv_all", "cv_L23", "cv_L5", "cv_L6",
    "burst_frac_all_RS", "burst_rate_all_RS",
    "burst_frac_L5_RS", "burst_rate_L5_RS", "burst_frac_L23_RS", "burst_frac_L6_RS",
    "rate_all_RS", "rate_all_FS",
    "rate_L5_RS", "rate_L5_FS", "rate_L23_RS", "rate_L23_FS", "rate_L6_RS", "rate_L6_FS",
    "ie_logratio_all", "ie_logratio_L5", "ie_logratio_L23",
    "spklzc_all", "spklzc_L5", "spklzc_L23",
    "spk_corr_L23_L5", "csd_gamma_corr", "csd_delta_corr", "apical_gamma_csd", "l5_gamma_csd",
]


def broad_region(area: str) -> str:
    if area.startswith("VIS"):
        return "Visual"
    if area.startswith("SS"):
        return "Somatosensory"
    if area.startswith("MO"):
        return "Motor"
    if area.startswith("RSP"):
        return "Retrosplenial"
    return "Other"


def blocked_cv_r2(X: np.ndarray, y: np.ndarray, n_blocks: int = 5) -> float:
    """5-fold contiguous temporal-block CV R^2 using RidgeCV (prevents autocorrelation leakage)."""
    ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if ok.sum() < 80 or X.shape[1] == 0:
        return float("nan")
    Xv, yv = X[ok], y[ok]
    n = len(yv)
    idx = np.arange(n)
    blocks = np.array_split(idx, n_blocks)
    preds = np.full(n, np.nan)
    alphas = np.logspace(-2, 4, 25)
    for b in blocks:
        tr = np.ones(n, dtype=bool)
        tr[b] = False
        sc = StandardScaler()
        Xtr = sc.fit_transform(Xv[tr])
        Xte = sc.transform(Xv[b])
        mdl = RidgeCV(alphas=alphas)
        mdl.fit(Xtr, yv[tr])
        preds[b] = mdl.predict(Xte)
    return float(r2_score(yv, preds))


def build_feature_matrix(Z: dict, feat_list: list[str], mask: np.ndarray) -> np.ndarray:
    cols = []
    for f in feat_list:
        if f not in Z:
            continue
        v = np.asarray(Z[f], dtype=float)[mask]
        if np.isfinite(v).mean() >= 0.70 and np.nanstd(v) > 1e-9:
            med = float(np.nanmedian(v))
            v = np.where(np.isfinite(v), v, med)
            cols.append(v)
    return np.column_stack(cols) if cols else np.empty((int(mask.sum()), 0))


def standardize_session_unsupervised(Z: dict, feat_list: list[str], post: np.ndarray) -> np.ndarray:
    """Unsupervised within-session standardization over post-task epochs (ZERO sleep labels used).
    Removes between-probe neuron-count scaling on CV/OFF and insertion-angle offsets on CSD while
    preserving exact within-session dynamics. Missing layer features default to 0 (neutral z-score)."""
    n = len(Z["labels_argon"])
    cols = []
    for f in feat_list:
        if f not in Z:
            cols.append(np.zeros(n, dtype=float))
            continue
        v = np.asarray(Z[f], dtype=float)
        m = post & np.isfinite(v)
        if m.sum() >= 30 and np.nanstd(v[m]) > 1e-6:
            z = (v - float(np.nanmean(v[m]))) / float(np.nanstd(v[m]))
            z = np.clip(np.where(np.isfinite(z), z, 0.0), -5.0, 5.0)
        else:
            z = np.zeros(n, dtype=float)
        cols.append(z)
    return np.column_stack(cols)


def fit_predict_universal(
    X_list: list[np.ndarray],
    y_list: list[np.ndarray],
    train_idx: list[int],
    test_idx: int,
    alphas: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a single session-balanced RidgeCV model strictly on training sessions and predict
    the held-out unseen session with ZERO test-session calibration or re-fitting."""
    if alphas is None:
        alphas = np.logspace(0, 5, 25)
    X_tr = np.vstack([X_list[i] for i in train_idx])
    y_tr = np.concatenate([y_list[i] for i in train_idx])
    ok_tr = np.isfinite(y_tr)
    X_tr, y_tr = X_tr[ok_tr], y_tr[ok_tr]

    sess_w = []
    for i in train_idx:
        yi = y_list[i]
        n_i = max(int(np.isfinite(yi).sum()), 1)
        sess_w.append(np.full(n_i, 1.0 / n_i, dtype=float))
    sw = np.concatenate(sess_w)
    sw = sw * (len(sw) / sw.sum())

    mdl = RidgeCV(alphas=alphas)
    mdl.fit(X_tr, y_tr, sample_weight=sw)
    y_pred = mdl.predict(X_list[test_idx])
    return y_pred, mdl.coef_.copy()


def safe_wilcoxon(x: np.ndarray, y: np.ndarray | float = 0.0) -> dict:
    x = np.asarray(x, dtype=float)
    d = x - float(y) if np.ndim(y) == 0 else x - np.asarray(y, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 5 or np.all(d == 0):
        return dict(n=int(len(d)), med_diff=float(np.nanmedian(d)) if len(d) else np.nan, stat=np.nan, p=np.nan)
    res = wilcoxon(d, zero_method="wilcox", alternative="two-sided")
    return dict(n=int(len(d)), med_diff=float(np.median(d)), stat=float(res.statistic), p=float(res.pvalue))


def main():
    meta_df = pd.read_csv(RESULTS / "pilot_probes_meta.csv")
    meta_by_e8 = {str(r["eid8"]): dict(r) for _, r in meta_df.iterrows()}

    active_probes = []
    for e8, pid, area in PILOT_PROBES:
        f = RESULTS / f"bridge_{e8}_{pid[:8]}.npz"
        if f.exists():
            has_l5 = int(meta_by_e8.get(e8, {}).get("n_L5_RS", 0)) >= 5
            active_probes.append((e8, pid, area, broad_region(area), has_l5, f))
    print(f"Loaded {len(active_probes)}/{len(PILOT_PROBES)} extracted cortical columns "
          f"({sum(x[4] for x in active_probes)} with >=5 L5 RS units).")

    lam_rows, state_rows, corr_rows, vp_rows, csd_rows, up_rows = [], [], [], [], [], []
    sessions = []

    univ_all_feats = [f for fl in UNIVERSAL_FAMILIES.values() for f in fl]
    univ_fam_slices = {}
    cursor = 0
    for fname, flist in UNIVERSAL_FAMILIES.items():
        univ_fam_slices[fname] = list(range(cursor, cursor + len(flist)))
        cursor += len(flist)

    for e8, pid, area, region, has_l5, fpath in active_probes:
        Z = dict(np.load(fpath))
        t = Z["t"]
        post = t > float(Z["t_eng_end"])
        eng = Z["engaged"].astype(bool)
        mov = Z["moving"].astype(bool)
        lab = Z["labels_argon"]
        still = post & (~mov)
        qw = still & (lab == 1)
        nrem = post & (lab == 2)
        rem = post & (lab == 3)
        aw = eng | (post & mov & (lab == 1))

        depths = Z["depths"]
        d_norm = (depths - depths.min()) / max(depths.max() - depths.min(), 1.0)
        blayers = [str(x) for x in Z["blayers"]]
        sup_bi = int(Z["sup_bi"])
        l5_bi = int(Z["l5_bi"])

        # 1. Full laminar depth profile of macroscopic biomarkers
        for bi in range(len(depths)):
            for mname, mat in (
                ("LZC_hilb_12s", Z["depth_hilb_12s"]),
                ("LZC_hilb_4s", Z["depth_hilb_4s"]),
                ("LZC_raw_45", Z["depth_raw_45"]),
                ("slope_1_45", Z["depth_slope_1_45"]),
                ("slope_30_45", Z["depth_slope_30_45"]),
            ):
                x = mat[bi].astype(float)
                zx = robust_z_engaged(x, eng)
                lam_rows.append(dict(
                    eid8=e8, pid=pid[:8], area=area, region=region, has_l5=has_l5, bin_idx=bi,
                    depth_um=float(depths[bi]), depth_norm=float(d_norm[bi]),
                    layer=blayers[bi], metric=mname,
                    auc_nrem_qw=roc_auc_mw(x[qw], x[nrem]),
                    auc_rem_nrem=roc_auc_mw(x[rem], x[nrem]),
                    z_qw=float(np.nanmedian(zx[qw])) if qw.sum() >= 5 else np.nan,
                    z_nrem=float(np.nanmedian(zx[nrem])) if nrem.sum() >= 5 else np.nan,
                    z_rem=float(np.nanmedian(zx[rem])) if rem.sum() >= 5 else np.nan,
                ))

        # 2. State-by-state cellular & laminar coupling profiles
        for feat in ALL_CELL_FEATS:
            if feat not in Z:
                continue
            v = np.asarray(Z[feat], dtype=float)
            if np.isfinite(v[post]).sum() < 20:
                continue
            zv = robust_z_engaged(v, eng)
            state_rows.append(dict(
                eid8=e8, pid=pid[:8], area=area, region=region, has_l5=has_l5, feature=feat,
                val_AW=float(np.nanmedian(v[aw])) if aw.sum() >= 10 else np.nan,
                val_QW=float(np.nanmedian(v[qw])) if qw.sum() >= 10 else np.nan,
                val_NREM=float(np.nanmedian(v[nrem])) if nrem.sum() >= 10 else np.nan,
                val_REM=float(np.nanmedian(v[rem])) if rem.sum() >= 5 else np.nan,
                z_AW=float(np.nanmedian(zv[aw])) if aw.sum() >= 10 else np.nan,
                z_QW=float(np.nanmedian(zv[qw])) if qw.sum() >= 10 else np.nan,
                z_NREM=float(np.nanmedian(zv[nrem])) if nrem.sum() >= 10 else np.nan,
                z_REM=float(np.nanmedian(zv[rem])) if rem.sum() >= 5 else np.nan,
                auc_nrem_vs_qw=roc_auc_mw(v[nrem], v[qw]),
                auc_rem_vs_nrem=roc_auc_mw(v[rem], v[nrem]),
            ))

        # 3. Direct cellular correlates of EEG-proximal (superficial L1/L23) macroscopic targets
        targets = {
            "LZC_hilb_12s_sup": Z["depth_hilb_12s"][sup_bi].astype(float),
            "LZC_hilb_4s_sup": Z["depth_hilb_4s"][sup_bi].astype(float),
            "LZC_hilb_12s_L5": Z["depth_hilb_12s"][l5_bi].astype(float),
            "slope_1_45_sup": Z["depth_slope_1_45"][sup_bi].astype(float),
            "LZC_pnorm_sup": Z["sup_pnorm"].astype(float),
        }
        for tname, y in targets.items():
            for feat in ALL_CELL_FEATS:
                if feat not in Z:
                    continue
                x = np.asarray(Z[feat], dtype=float)
                for scope, smask in (("post_all", post), ("post_still", still), ("nrem_only", nrem)):
                    ok = smask & np.isfinite(x) & np.isfinite(y)
                    if ok.sum() < 25 or np.nanstd(x[ok]) < 1e-9 or np.nanstd(y[ok]) < 1e-9:
                        continue
                    corr_rows.append(dict(
                        eid8=e8, pid=pid[:8], area=area, region=region, has_l5=has_l5,
                        target=tname, feature=feat, scope=scope, n=int(ok.sum()),
                        rho=float(spearmanr(x[ok], y[ok])[0]),
                    ))

        # 4. Within-session 5-fold blocked-CV Variance Partitioning
        for scope, smask in (("post_all", post), ("post_still", still)):
            all_f = [f for fl in FAMILIES.values() for f in fl]
            X_full = build_feature_matrix(Z, all_f, smask)
            for tname in ("LZC_hilb_12s_sup", "LZC_hilb_4s_sup", "slope_1_45_sup", "LZC_pnorm_sup"):
                yv = targets[tname][smask]
                r2_full = blocked_cv_r2(X_full, yv)
                row = dict(eid8=e8, pid=pid[:8], area=area, region=region, has_l5=has_l5,
                           scope=scope, target=tname, r2_full=r2_full)
                for fname, flist in FAMILIES.items():
                    X_solo = build_feature_matrix(Z, flist, smask)
                    others = [f for k, fl in FAMILIES.items() if k != fname for f in fl]
                    X_drop = build_feature_matrix(Z, others, smask)
                    r2_solo = blocked_cv_r2(X_solo, yv)
                    r2_drop = blocked_cv_r2(X_drop, yv)
                    row[f"solo_{fname}"] = r2_solo
                    row[f"uniq_{fname}"] = r2_full - r2_drop if np.isfinite(r2_full) and np.isfinite(r2_drop) else np.nan
                vp_rows.append(row)

        # 5. L5 RS burst-triggered vs tonic-triggered laminar CSD
        sup_mask = np.isin(blayers, ["L1", "L23"])
        l5_mask = np.array([l == "L5" for l in blayers])
        for st_name in ("Wake", "NREM", "REM"):
            cb = Z[f"csd_burst_{st_name}"]
            ct = Z[f"csd_tonic_{st_name}"]
            nb, nt = int(Z[f"n_burst_{st_name}"]), int(Z[f"n_tonic_{st_name}"])
            if np.isfinite(cb).any() and np.isfinite(ct).any() and sup_mask.any() and l5_mask.any():
                diff = cb - ct
                csd_rows.append(dict(
                    eid8=e8, pid=pid[:8], area=area, region=region, state=st_name, n_burst=nb, n_tonic=nt,
                    apical_burst=float(np.nanmean(cb[sup_mask, 30:46])),
                    apical_tonic=float(np.nanmean(ct[sup_mask, 30:46])),
                    apical_diff=float(np.nanmean(diff[sup_mask, 30:46])),
                    apical_pre_diff=float(np.nanmean(diff[sup_mask, 25:38])),
                    l5_burst=float(np.nanmean(cb[l5_mask, 36:45])),
                    l5_tonic=float(np.nanmean(ct[l5_mask, 36:45])),
                    l5_diff=float(np.nanmean(diff[l5_mask, 36:45])),
                ))

        # 6. NREM UP-state onset latency per layer
        if "up_dt_ms" in Z and int(Z["n_up_onsets"]) >= 15:
            dt_ms = Z["up_dt_ms"]
            for lname in ("L23", "L4", "L5", "L6"):
                key = f"up_peth_{lname}"
                if key not in Z:
                    continue
                y = Z[key].astype(float)
                base = float(np.mean(y[dt_ms < -40]))
                post_m = (dt_ms >= -20) & (dt_ms <= 80)
                pk = float(np.max(y[post_m]))
                if pk <= base + 1e-6:
                    continue
                half = base + 0.5 * (pk - base)
                post_idx = np.flatnonzero(post_m)
                cross = post_idx[y[post_idx] >= half]
                lat_ms = float(dt_ms[cross[0]]) if len(cross) else np.nan
                up_rows.append(dict(
                    eid8=e8, pid=pid[:8], area=area, region=region,
                    n_up=int(Z["n_up_onsets"]), layer=lname, half_lat_ms=lat_ms, peak_fr=pk,
                ))

        # Bundle unsupervised within-session standardized predictors & targets for universal LOSO/LOAO
        X_univ = standardize_session_unsupervised(Z, univ_all_feats, post)
        y_zpost = {}
        for tname in ("LZC_hilb_12s_sup", "LZC_hilb_4s_sup", "slope_1_45_sup", "LZC_pnorm_sup"):
            raw_y = targets[tname]
            pm = post & np.isfinite(raw_y)
            y_zpost[tname] = (raw_y - float(np.nanmean(raw_y[pm]))) / max(float(np.nanstd(raw_y[pm])), 1e-9)

        sessions.append(dict(
            eid8=e8, pid=pid[:8], area=area, region=region, has_l5=has_l5,
            t=t, post=post, still=still, qw=qw, nrem=nrem, rem=rem, lab=lab,
            X_univ=X_univ, y_zpost=y_zpost,
        ))

    # =========================================================================
    # 7. UNIVERSAL 4-AXIS MODEL: LOSO & LEAVE-ONE-AREA-OUT (LOAO)
    # =========================================================================
    n_sess = len(sessions)
    loso_rows, loao_rows, weight_rows = [], [], []
    saved_preds = {}

    for tname in ("LZC_hilb_12s_sup", "LZC_hilb_4s_sup", "slope_1_45_sup", "LZC_pnorm_sup"):
        for scope_name in ("post_all", "post_still"):
            mk_key = "post" if scope_name == "post_all" else "still"
            X_sc = [s["X_univ"][s[mk_key]] for s in sessions]
            y_sc = [s["y_zpost"][tname][s[mk_key]] for s in sessions]

            fold_coefs = []
            for i, s in enumerate(sessions):
                tr_idx = [j for j in range(n_sess) if j != i]
                mask = s[mk_key]
                yt = y_sc[i]
                ok = np.isfinite(yt)

                yp, coef = fit_predict_universal(X_sc, y_sc, tr_idx, i)
                fold_coefs.append(coef)

                r2_loso = float(r2_score(yt[ok], yp[ok]))
                rho_loso = float(spearmanr(yt[ok], yp[ok])[0])
                pr_loso = float(pearsonr(yt[ok], yp[ok])[0])

                qw_m = s["qw"][mask]
                nrem_m = s["nrem"][mask]
                rem_m = s["rem"][mask]
                ok_nr = nrem_m & ok
                rho_nr = float(spearmanr(yt[ok_nr], yp[ok_nr])[0]) if ok_nr.sum() >= 25 else np.nan

                row = dict(
                    eid8=s["eid8"], pid=s["pid"], area=s["area"], region=s["region"], has_l5=s["has_l5"],
                    scope=scope_name, target=tname,
                    r2_loso=r2_loso, rho_loso=rho_loso, pearson_loso=pr_loso,
                    rho_loso_within_nrem=rho_nr,
                    auc_pred_nrem_qw=roc_auc_mw(yp[qw_m], yp[nrem_m]),
                    auc_true_nrem_qw=roc_auc_mw(yt[qw_m], yt[nrem_m]),
                    auc_pred_rem_nrem=roc_auc_mw(yp[rem_m], yp[nrem_m]),
                    auc_true_rem_nrem=roc_auc_mw(yt[rem_m], yt[nrem_m]),
                )

                # Solo-axis and drop-one-axis LOSO ablation
                for fname, cols_idx in univ_fam_slices.items():
                    X_solo = [x[:, cols_idx] for x in X_sc]
                    others_idx = [c for c in range(len(univ_all_feats)) if c not in cols_idx]
                    X_drop = [x[:, others_idx] for x in X_sc]
                    yp_s, _ = fit_predict_universal(X_solo, y_sc, tr_idx, i)
                    yp_d, _ = fit_predict_universal(X_drop, y_sc, tr_idx, i)
                    r2_s = float(r2_score(yt[ok], yp_s[ok]))
                    r2_d = float(r2_score(yt[ok], yp_d[ok]))
                    row[f"solo_r2_{fname}"] = r2_s
                    row[f"uniq_r2_{fname}"] = r2_loso - r2_d
                    row[f"solo_rho_{fname}"] = float(spearmanr(yt[ok], yp_s[ok])[0])

                loso_rows.append(row)

                # Save full-session LOSO & LOAO predicted traces for unseen-mouse plotting
                if scope_name == "post_all" and tname in ("LZC_hilb_12s_sup", "slope_1_45_sup"):
                    X_full_tr = [sj["X_univ"][sj["post"]] if j != i else sj["X_univ"] for j, sj in enumerate(sessions)]
                    yp_full, _ = fit_predict_universal(X_full_tr, y_sc, tr_idx, i)
                    saved_preds[f"{s['eid8']}_{tname}_true"] = s["y_zpost"][tname].astype(np.float32)
                    saved_preds[f"{s['eid8']}_{tname}_loso"] = yp_full.astype(np.float32)

                # Leave-One-Area-Out (LOAO): train strictly on OTHER cortical regions!
                tr_loao = [j for j in range(n_sess) if sessions[j]["region"] != s["region"]]
                if len(tr_loao) >= 4:
                    yp_a, _ = fit_predict_universal(X_sc, y_sc, tr_loao, i)
                    loao_rows.append(dict(
                        eid8=s["eid8"], pid=s["pid"], area=s["area"], region=s["region"], has_l5=s["has_l5"],
                        scope=scope_name, target=tname, n_train_sess=len(tr_loao),
                        r2_loao=float(r2_score(yt[ok], yp_a[ok])),
                        rho_loao=float(spearmanr(yt[ok], yp_a[ok])[0]),
                        pearson_loao=float(pearsonr(yt[ok], yp_a[ok])[0]),
                        auc_pred_nrem_qw=roc_auc_mw(yp_a[qw_m], yp_a[nrem_m]),
                        auc_pred_rem_nrem=roc_auc_mw(yp_a[rem_m], yp_a[nrem_m]),
                    ))
                    if scope_name == "post_all" and tname == "LZC_hilb_12s_sup":
                        X_full_tr_a = [sj["X_univ"][sj["post"]] if j != i else sj["X_univ"] for j, sj in enumerate(sessions)]
                        yp_full_a, _ = fit_predict_universal(X_full_tr_a, y_sc, tr_loao, i)
                        saved_preds[f"{s['eid8']}_{tname}_loao"] = yp_full_a.astype(np.float32)

            if scope_name in ("post_all", "post_still"):
                C = np.vstack(fold_coefs)
                for fi, fname in enumerate(univ_all_feats):
                    axis_lbl = next(k for k, fl in UNIVERSAL_FAMILIES.items() if fname in fl)
                    weight_rows.append(dict(
                        scope=scope_name, target=tname, feature=fname, axis=axis_lbl,
                        coef_mean=float(C[:, fi].mean()),
                        coef_sd=float(C[:, fi].std()),
                        coef_min=float(C[:, fi].min()),
                        coef_max=float(C[:, fi].max()),
                    ))

    df_lam = pd.DataFrame(lam_rows); df_lam.to_csv(RESULTS / "laminar_profiles.csv", index=False)
    df_st = pd.DataFrame(state_rows); df_st.to_csv(RESULTS / "cellular_by_state.csv", index=False)
    df_co = pd.DataFrame(corr_rows); df_co.to_csv(RESULTS / "cellular_correlates.csv", index=False)
    df_vp = pd.DataFrame(vp_rows); df_vp.to_csv(RESULTS / "varpart_results.csv", index=False)
    df_csd = pd.DataFrame(csd_rows); df_csd.to_csv(RESULTS / "apical_burst_csd_summary.csv", index=False)
    df_up = pd.DataFrame(up_rows); df_up.to_csv(RESULTS / "up_state_latencies.csv", index=False)
    df_loso = pd.DataFrame(loso_rows); df_loso.to_csv(RESULTS / "loso_results.csv", index=False)
    df_loao = pd.DataFrame(loao_rows); df_loao.to_csv(RESULTS / "loao_results.csv", index=False)
    df_w = pd.DataFrame(weight_rows); df_w.to_csv(RESULTS / "universal_model_weights.csv", index=False)
    np.savez_compressed(RESULTS / "loso_predictions.npz", **saved_preds)

    # =========================================================================
    # 8. PAIRED NON-PARAMETRIC STATISTICAL TESTS ACROSS ALL 15 SESSIONS
    # =========================================================================
    stats = {}

    for sc in ("post_still", "nrem_only"):
        sub = df_co[(df_co.scope == sc) & (df_co.target == "LZC_hilb_12s_sup")].pivot(index="eid8", columns="feature", values="rho")
        if "off_L5" in sub.columns and "off_L23" in sub.columns:
            both = sub[["off_L5", "off_L23"]].dropna()
            stats[f"offL5_vs_offL23_{sc}"] = safe_wilcoxon(both["off_L5"].abs(), both["off_L23"].abs())
        if "cv_L5" in sub.columns and "cv_L23" in sub.columns:
            both = sub[["cv_L5", "cv_L23"]].dropna()
            stats[f"cvL5_vs_cvL23_{sc}"] = safe_wilcoxon(both["cv_L5"].abs(), both["cv_L23"].abs())

    for feat in ("ie_logratio_L5", "ie_logratio_all"):
        sub = df_co[(df_co.scope == "nrem_only") & (df_co.feature == feat)].pivot(index="eid8", columns="target", values="rho")
        if "slope_1_45_sup" in sub.columns and "LZC_hilb_12s_sup" in sub.columns:
            both = sub[["slope_1_45_sup", "LZC_hilb_12s_sup"]].dropna()
            stats[f"{feat}_slope_vs_lzc_nrem"] = safe_wilcoxon(-both["slope_1_45_sup"], -both["LZC_hilb_12s_sup"])

    lam_lzc = df_lam[df_lam.metric == "LZC_hilb_12s"].groupby(["eid8", "layer"])["z_nrem"].median().unstack()
    for pole in ("L1", "L5", "L6"):
        if pole in lam_lzc.columns and "L4" in lam_lzc.columns:
            both = lam_lzc[[pole, "L4"]].dropna()
            stats[f"bimodal_{pole}_deeper_than_L4"] = safe_wilcoxon(both["L4"] - both[pole])

    bf = df_st[df_st.feature == "burst_frac_L5_RS"]
    stats["burst_frac_L5_NREM_vs_QW"] = safe_wilcoxon(bf["val_NREM"], bf["val_QW"])
    stats["burst_frac_L5_auc_vs_0.5"] = safe_wilcoxon(bf["auc_nrem_vs_qw"], 0.5)

    csd_l5 = df_csd.pivot(index="eid8", columns="state", values="l5_diff")
    csd_ap = df_csd.pivot(index="eid8", columns="state", values="apical_diff")
    if "NREM" in csd_l5.columns and "Wake" in csd_l5.columns:
        both = csd_l5[["NREM", "Wake"]].dropna()
        stats["csd_l5_sink_NREM_vs_Wake"] = safe_wilcoxon(both["NREM"], both["Wake"])
    if "NREM" in csd_ap.columns and "Wake" in csd_ap.columns:
        both = csd_ap[["NREM", "Wake"]].dropna()
        stats["csd_apical_source_NREM_vs_Wake"] = safe_wilcoxon(both["NREM"], both["Wake"])

    for sc_name in ("post_all", "post_still"):
        ls = df_loso[(df_loso.scope == sc_name) & (df_loso.target == "LZC_hilb_12s_sup")]
        la = df_loao[(df_loao.scope == sc_name) & (df_loao.target == "LZC_hilb_12s_sup")]
        stats[f"loso_{sc_name}_r2_vs_0"] = safe_wilcoxon(ls["r2_loso"], 0.0)
        stats[f"loso_{sc_name}_rho_vs_0"] = safe_wilcoxon(ls["rho_loso"], 0.0)
        stats[f"loso_{sc_name}_aucNQ_vs_0.5"] = safe_wilcoxon(ls["auc_pred_nrem_qw"], 0.5)
        stats[f"loao_{sc_name}_r2_vs_0"] = safe_wilcoxon(la["r2_loao"], 0.0)
        stats[f"loao_{sc_name}_rho_vs_0"] = safe_wilcoxon(la["rho_loao"], 0.0)
        stats[f"loso_vs_loao_{sc_name}_r2"] = safe_wilcoxon(ls["r2_loso"].values, la["r2_loao"].values)
        # Also test solo Bistability vs Full 4-axis LOSO R^2 (does adding axes 2-4 improve over Bistability alone?)
        stats[f"loso_{sc_name}_full_vs_bistab_r2"] = safe_wilcoxon(ls["r2_loso"], ls["solo_r2_Bistability (OFF/CV)"])

    (RESULTS / "stats_summary.json").write_text(json.dumps(stats, indent=2))

    # Print clean summary
    print(f"\n=== 1. UNIVERSAL 4-AXIS LOSO GENERALIZATION (MEDIANS ACROSS ALL {n_sess} SESSIONS) ===")
    lcols = ["r2_loso", "rho_loso", "pearson_loso", "rho_loso_within_nrem", "auc_pred_nrem_qw", "auc_true_nrem_qw", "auc_pred_rem_nrem", "auc_true_rem_nrem"]
    print(df_loso.groupby(["scope", "target"])[lcols].median().round(3).to_string())

    print(f"\n=== 2. LOSO 4-AXIS ABLATION (post_still, MEDIANS ACROSS {n_sess} SESSIONS) ===")
    ab_cols = ["r2_loso"] + [f"solo_r2_{k}" for k in UNIVERSAL_FAMILIES] + [f"uniq_r2_{k}" for k in UNIVERSAL_FAMILIES]
    print(df_loso[df_loso.scope == "post_still"].groupby("target")[ab_cols].median().round(3).to_string())

    print(f"\n=== 3. LEAVE-ONE-AREA-OUT (LOAO, LZC_hilb_12s_sup) BY CORTICAL REGION ===")
    la12 = df_loao[df_loao.target == "LZC_hilb_12s_sup"]
    print(la12.groupby(["scope", "region"])[["r2_loao", "rho_loao", "auc_pred_nrem_qw", "auc_pred_rem_nrem"]].median().round(3).to_string())

    print("\n=== 4. PAIRED WILCOXON STATISTICAL TESTS ===")
    for k, v in stats.items():
        print(f"  {k:36s}: n={v['n']:2d}, med_diff={v['med_diff']:+.3f}, p={v['p']:.3e}")


if __name__ == "__main__":
    main()
