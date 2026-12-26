"""Step 4 (revision): per-probe controls that need spikes or LFP. One results/ctrl_<eid8>.npz per probe.

  a. bipolar superficial LZC and 1/f slope (the common-average reference cancels in a difference)
  b. population CV / OFF with matched unit counts: L5 vs L2/3 (same n), and random yields without L5
  c. shot-noise-corrected population CV
  d. L5 RS burst fraction vs a spike-jitter null (+-50 ms; keeps slow rate changes, destroys short ISIs)
  e. L5 burst-minus-tonic CSD with tonic spikes matched on 0.5-4 Hz LFP phase and amplitude
  f. angle between the probe and the local cortical depth axis (Allen CCF)

usage: ../run.sh-style env;  python p04_controls_extract.py [n_workers]
"""
from __future__ import annotations
import sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import hilbert
from p01_extract_laminar_bridge import (PILOT_PROBES, RESULTS, LFPACK_FILE, EPOCH, FS, LFPackReader, ONE,
                                        load_cortical_units, parse_cortical_layer, compute_layer_off_and_cv)
from lzc_algorithms import compute_lzc_single_channel, compute_single_channel_spectral_features, bandpass_filter

N_DRAW = 20
YIELDS = (5, 10, 20, 32, 50, 100)


def pop_metrics(times, n_ep, t0):
    off, cv, _ = compute_layer_off_and_cv(times, n_ep, t0)
    return off, cv


def cv_corrected(times, n_ep, t0):
    """CV of 50-ms counts after subtracting the Poisson variance (mean)."""
    n = n_ep * 80
    i = np.floor((times - t0) / 0.05).astype(int)
    c = np.bincount(i[(i >= 0) & (i < n)], minlength=n)[:n].reshape(n_ep, 80).astype(float)
    m, v = c.mean(1), c.var(1)
    return np.where(m > 0, np.sign(v - m) * np.sqrt(np.abs(v - m)) / np.maximum(m, 1e-6), np.nan)


def draws(rng, sd, ids, k, n_ep, t0):
    O, C = [], []
    for _ in range(N_DRAW):
        st = np.concatenate([sd[c] for c in rng.choice(ids, k, replace=False)])
        o, c = pop_metrics(st, n_ep, t0)
        O.append(o); C.append(c)
    return np.array(O, np.float32), np.array(C, np.float32)


def burst_counts(t, ep, n_ep):
    isi = np.diff(t) <= 0.015
    b = np.zeros(len(t), bool)
    b[:-1] |= isi; b[1:] |= isi
    return np.bincount(ep[b], minlength=n_ep)


def probe_angle(xyz, acr):
    """Angle (deg) between the probe and the shortest path from its L5 (or mid-cortical) centre to layer 1."""
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(25)
    lay = np.array([parse_cortical_layer(a) for a in acr])
    ctx = np.isin(lay, ["L1", "L23", "L4", "L5", "L6"])
    c = xyz[lay == "L5"].mean(0) if (lay == "L5").sum() >= 3 else xyz[ctx].mean(0)
    u = np.linalg.svd(xyz[ctx] - xyz[ctx].mean(0), full_matrices=False)[2][0]
    r = 2.0e-3
    ax = [np.arange(-r, r, 25e-6)] * 3
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3) + c
    G = G[np.sign(G[:, 0]) == np.sign(c[0])]                    # same hemisphere
    lab = ba.get_labels(G, mode="clip")
    ul, inv = np.unique(lab, return_inverse=True)
    names = ba.regions.id2acronym(ul)
    cosmos = ba.regions.id2acronym(ul, mapping="Cosmos")
    is1 = np.array([co == "Isocortex" and parse_cortical_layer(a) == "L1" for a, co in zip(names, cosmos)])[inv]
    d = G[is1] - c
    dist = np.linalg.norm(d, axis=1)
    near = d[dist <= dist.min() + 50e-6].mean(0)                # average nearest voxels against grid noise
    near /= np.linalg.norm(near)
    return float(np.degrees(np.arccos(min(1.0, abs(near @ u)))))


def run(p):
    e8, pid, area = p
    f = RESULTS / f"ctrl_{e8}.npz"
    if f.exists() and "--force" not in sys.argv:
        return f"{e8} cached"
    tic = time.time()
    rng = np.random.default_rng(1)
    Z = dict(np.load(RESULTS / f"bridge_{e8}_{pid[:8]}.npz"))
    lab = Z["labels_argon"]; n_ep = len(lab)
    sr = LFPackReader(LFPACK_FILE, recording=pid)
    t0 = float(sr.t0)
    U = load_cortical_units(ONE(), pid, sr)
    sd, L, keep = U["spike_dict"], U["cl_layer"], U["keep_pop"]
    out = {}

    # f. geometry
    acr = np.asarray(sr.channels["acronym"], str)
    xyz = np.c_[sr.channels["x"], sr.channels["y"], sr.channels["z"]].astype(float)
    out["angle"] = probe_angle(xyz, acr)

    # LFP grid, same binning as p01
    layers = np.array([parse_cortical_layer(a) for a in acr], object)
    ax = np.asarray(sr.channels["axial_um"], float)
    idx = np.flatnonzero((np.asarray(sr.channels["labels"]) == 0) & np.isin(layers, ["L1", "L23", "L4", "L5", "L6"]))
    order = idx[np.argsort(-ax[idx])]
    x = sr.read_samples(0, int(n_ep * EPOCH * FS), channels=order)
    x = np.asarray(x[0] if isinstance(x, tuple) else x, np.float32) * 1e6
    a = ax[order]
    edges = np.arange(a.max() + 1.0, a.min() - 60.0, -60.0)
    grid, rep = [], []
    for i in range(len(edges) - 1):
        m = np.flatnonzero((a <= edges[i]) & (a > edges[i + 1]))
        if len(m):
            grid.append(x[:, m].mean(1)); rep.append(x[:, m[len(m) // 2]].astype(float))
    del x
    grid = np.array(grid); bl = Z["blayers"].astype(str); sup = int(Z["sup_bi"])
    assert len(grid) == len(bl)

    # a. bipolar superficial derivation, 120 um apart (two bins)
    j = sup + 2 if sup + 2 < len(rep) else sup - 2
    bip = rep[sup] - rep[j]
    for w in (4, 12):
        out[f"bip_lzc_{w}s"] = compute_lzc_single_channel(bip, FS, (0.5, 100.0), 250.0, EPOCH, float(w), "hilb_med")["lzc"][:n_ep].astype(np.float32)
    out["bip_slope"] = compute_single_channel_spectral_features(bip, FS, EPOCH)["slope_1_45"][:n_ep].astype(np.float32)

    # b. matched unit counts
    ids = {k: np.flatnonzero(keep & np.isin(L, v)) for k, v in
           dict(L23=["L1", "L23"], L5=["L5"], all=["L1", "L23", "L4", "L5", "L6"], noL5=["L1", "L23", "L4", "L6"]).items()}
    k = min(len(ids["L23"]), len(ids["L5"]))
    out["n_match"] = k
    if k >= 5:
        for g in ("L23", "L5"):
            out[f"off_match_{g}"], out[f"cv_match_{g}"] = draws(rng, sd, ids[g], k, n_ep, t0)
    for g in ("all", "noL5"):
        for n in YIELDS:
            if len(ids[g]) >= n:
                _, out[f"cv_yield_{g}_{n}"] = draws(rng, sd, ids[g], n, n_ep, t0)
    # c. shot-noise corrected CV, population rate
    st = np.concatenate([sd[c] for c in ids["all"]])
    out["cv_corr_all"] = cv_corrected(st, n_ep, t0).astype(np.float32)
    i = np.floor((st - t0) / EPOCH).astype(int)
    out["rate_all"] = (np.bincount(i[(i >= 0) & (i < n_ep)], minlength=n_ep) / EPOCH / len(ids["all"])).astype(np.float32)

    # d. bursts vs jitter null
    rs5 = np.flatnonzero((L == "L5") & U["is_RS"])
    tot, obs, nul = np.zeros(n_ep), np.zeros(n_ep), np.zeros(n_ep)
    for c in rs5:
        t = sd[c]; t = t[(t >= t0) & (t < t0 + n_ep * EPOCH)]
        if len(t) < 10: continue
        ep = np.clip(((t - t0) // EPOCH).astype(int), 0, n_ep - 1)
        tot += np.bincount(ep, minlength=n_ep); obs += burst_counts(t, ep, n_ep)
        for _ in range(10):
            tj = np.sort(t + rng.uniform(-0.05, 0.05, len(t)))
            nul += burst_counts(tj, np.clip(((tj - t0) // EPOCH).astype(int), 0, n_ep - 1), n_ep) / 10
    out.update(b_tot=tot, b_obs=obs, b_null=nul)

    # e. phase/amplitude-matched burst CSD (L5 mean, -8..+16 ms window as in p02; also full depth profile)
    V = gaussian_filter1d(grid, 1.0, axis=0, mode="nearest")
    csd = np.zeros_like(V); csd[1:-1] = -(V[:-2] - 2 * V[1:-1] + V[2:]) / 0.06 ** 2
    csd[0], csd[-1] = csd[1], csd[-2]
    l5 = bl == "L5"
    if l5.any() and len(rs5):
        an = hilbert(bandpass_filter(grid[l5].mean(0).astype(float), FS, 0.5, 4.0))
        ph = np.floor((np.angle(an) + np.pi) / (2 * np.pi) * 12).astype(int).clip(0, 11)
        am = np.abs(an); H = 40; T = csd.shape[1]
        for code, name in ((1, "Wake"), (2, "NREM")):
            B, Q = [], []
            for c in rs5:
                t = sd[c]
                if len(t) < 20: continue
                isi = np.diff(t); pre, post = np.r_[1.0, isi], np.r_[isi, 1.0]
                ep = np.floor((t - t0) / EPOCH).astype(int); ok = (ep >= 0) & (ep < n_ep)
                ok[ok] = lab[ep[ok]] == code
                B.append(t[ok & (post <= .015) & (pre >= .05)]); Q.append(t[ok & (post >= .05) & (pre >= .05)])
            s = [np.round((np.concatenate(v) - t0) * FS).astype(int) for v in (B, Q)]
            s = [v[(v >= H) & (v < T - H)] for v in s]
            if min(map(len, s)) < 100: continue
            q = np.quantile(am[np.concatenate(s)], [.2, .4, .6, .8])
            key = [ph[v] * 5 + np.digitize(am[v], q) for v in s]
            pb, pt = [], []
            for b in range(60):
                i0, i1 = s[0][key[0] == b], s[1][key[1] == b]
                n = min(len(i0), len(i1))
                if n: pb.append(rng.choice(i0, n, False)); pt.append(rng.choice(i1, n, False))
            pb, pt = np.concatenate(pb), np.concatenate(pt)
            if len(pb) > 6000:
                sel = rng.choice(len(pb), 6000, False); pb, pt = pb[sel], pt[sel]
            def avg(v):
                m = np.zeros((csd.shape[0], 2 * H + 1))
                for z in v: m += csd[:, z - H:z + H + 1]
                m /= len(v); return m - m[:, :15].mean(1, keepdims=True)
            d = avg(pb) - avg(pt)
            un = avg(rng.choice(s[0], min(6000, len(s[0])), False)) - avg(rng.choice(s[1], min(6000, len(s[1])), False))
            out[f"csd_match_{name}"] = d.astype(np.float32); out[f"csd_unmatch_{name}"] = un.astype(np.float32)
            out[f"csd_n_{name}"] = len(pb)
    np.savez_compressed(f, **out)
    return f"{e8} {area} angle {out['angle']:.0f} n_match {k} {time.time()-tic:.0f}s"


if __name__ == "__main__":
    nw = int(next((a for a in sys.argv[1:] if a.isdigit()), 4))
    P = [p for p in PILOT_PROBES if (RESULTS / f"bridge_{p[0]}_{p[1][:8]}.npz").exists()]
    with ProcessPoolExecutor(nw) as ex:
        futs = [(p[0], ex.submit(run, p)) for p in P]
        for e, fu in futs:
            try: print(fu.result(), flush=True)
            except Exception as x: print(e, "FAILED", repr(x), flush=True)
