"""Step 8: population CV and superficial LZC for recordings outside the discovery set (see replication/PROTOCOL.md).
usage: p08_replication_extract.py [n_workers] [--test]"""
import sys, time
from multiprocessing import get_context
import numpy as np, pandas as pd
from p01_extract_laminar_bridge import (HERE, RESULTS, LFPACK_FILE, SCORES_NEON, ARGON_SCORES, EPOCH, FS, LFPackReader, ONE, PILOT_PROBES,
                                        load_cortical_units, parse_cortical_layer, compute_layer_off_and_cv)
from lzc_algorithms import compute_lzc_single_channel as lz, compute_single_channel_spectral_features as spec
OUT = HERE / "replication" / "features"; OUT.mkdir(parents=True, exist_ok=True)


def run(pid):
    f = OUT / f"{pid}.npz"
    if f.exists(): return "cached"
    from iblatlas.regions import BrainRegions
    br = BrainRegions(); tic = time.time(); one = ONE()
    for k in range(4):                                   # the server refuses some calls at random
        try: eid, _ = one.pid2eid(pid); break
        except Exception:
            if k == 3: raise
            time.sleep(3)
    subject = one.eid2path(eid).parts[-3]
    sr = LFPackReader(LFPACK_FILE, recording=pid); N = np.load(SCORES_NEON / f"{pid}.npz"); A = np.load(ARGON_SCORES / f"{pid}.npz")
    n = min(int(sr.ns // int(EPOCH * FS)), len(N["labels"]), len(A["labels"])); t0 = float(sr.t0)
    c = sr.channels; iso = br.id2acronym(np.asarray(c["atlas_id"]), mapping="Cosmos") == "Isocortex"
    for k in range(4):
        try: U = load_cortical_units(one, pid, sr); break
        except Exception:
            if k == 3: raise
            time.sleep(3)
    ch = one.load_dataset(eid, "clusters.channels.npy", collection=U["col"])
    ids = np.flatnonzero(U["keep_pop"] & iso[np.clip(ch, 0, len(iso) - 1)])
    meta = dict(pid=pid, eid=str(eid), subject=subject, n_units=len(ids))
    if len(ids) < 30: np.savez(f, **meta); return f"{subject} only {len(ids)} units"
    off, cv, _ = compute_layer_off_and_cv(np.concatenate([U["spike_dict"][i] for i in ids]), n, t0)
    rate = np.zeros(n)
    for i in ids:
        q = np.floor((U["spike_dict"][i] - t0) / EPOCH).astype(int); rate += np.bincount(q[(q >= 0) & (q < n)], minlength=n)
    lay = np.array([parse_cortical_layer(a) for a in c["acronym"]], object); ax = np.asarray(c["axial_um"], float)
    g = np.flatnonzero((np.asarray(c["labels"]) == 0) & iso & np.isin(lay, ["L1", "L23", "L4", "L5", "L6"])); g = g[np.argsort(-ax[g])]
    a, l = ax[g], lay[g]; ed = np.arange(a.max() + 1, a.min() - 60, -60.); rep, bl = [], []
    for i in range(len(ed) - 1):
        m = np.flatnonzero((a <= ed[i]) & (a > ed[i + 1]))
        if len(m): u, k = np.unique(l[m].astype(str), return_counts=True); bl.append(u[k.argmax()]); rep.append(g[m[len(m) // 2]])
    sup = np.flatnonzero(np.isin(bl, ["L1", "L23"])); s = int(sup[len(sup) // 2]); j = s + 2 if s + 2 < len(rep) else s - 2
    x = sr.read_samples(0, int(n * EPOCH * FS), channels=np.array([rep[s], rep[j]])); x = np.asarray(x[0] if isinstance(x, tuple) else x, float) * 1e6
    L = lambda v, w, **k: lz(v, FS, (.5, 100.), 250., EPOCH, w, "hilb_med", **k); v = x[:, 0]
    np.savez_compressed(f, **meta, cv_all=cv, off_all=off, rate_all=rate, lzc12=L(v, 12.)["lzc"][:n], lzc4=L(v, 4.)["lzc"][:n], slope=spec(v, FS, EPOCH)["slope_1_45"][:n],
        pnorm=L(v, 4., n_surr=10, rng_seed=77)["lzc_phase_norm"][:n], bip12=L(v - x[:, 1], 12.)["lzc"][:n], area=str(c["acronym"][rep[s]]),
        post=N["t"][:n] > float(N["t_eng_end"]), moving=N["moving"][:n], labels=A["labels"][:n], t=N["t"][:n], pupil_z=N["pupil_z"][:n], dt=time.time() - tic)
    return f"{subject} {len(ids)} units {time.time()-tic:.0f}s"


def safe(pid):
    try: return pid, run(pid)
    except Exception as x: return pid, "FAILED " + repr(x)[:150]


if __name__ == "__main__":
    if "--test" in sys.argv:
        e, pid, _ = PILOT_PROBES[0]; print(run(pid)); R = np.load(OUT / f"{pid}.npz"); Z = np.load(RESULTS / f"bridge_{e}_{pid[:8]}.npz"); s = int(Z["sup_bi"])
        for a, b in (("cv_all", Z["cv_all"]), ("lzc12", Z["depth_hilb_12s"][s]), ("slope", Z["depth_slope_1_45"][s]), ("pnorm", Z["sup_pnorm"])): print(a, "max abs difference", np.nanmax(abs(R[a] - b)))
        (OUT / f"{pid}.npz").unlink(); sys.exit()
    d = pd.read_csv(HERE / "replication" / "inventory.csv"); d = d[(~d.used) & (d.n_ctx >= 40) & (d.n_sup >= 4) & (d.still >= 150)]
    print(len(d), "recordings", flush=True); nw = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    # multiprocessing.Pool, not ProcessPoolExecutor(max_tasks_per_child): the latter deadlocked once every worker had used up its quota
    with get_context("spawn").Pool(nw, maxtasksperchild=8) as ex:
        for i, (p, msg) in enumerate(ex.imap_unordered(safe, d.pid)): print(i + 1, p[:8], msg, flush=True)
