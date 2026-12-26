"""Pilot Step 1: Extract full laminar LFP/CSD biomarkers and layer/cell-type-resolved
Neuropixels single-unit microcircuit features across 5 flagship mouse cortical columns.

Probes (all spanning L2/3 -> L4 -> L5 -> L6, with Wake, NREM, and REM):
  1. dda5fc59 (69f42a9c): VISam/VISpm L1-L6  (Wake + NREM + REM)
  2. 0deb75fb (188fe7d5): SSp-tr      L2/3-L6 (Wake + NREM + REM)
  3. ebce500b (8c732bf2): SSp-tr      L2/3-L6 (Wake + NREM + REM)
  4. 15b69921 (7a620688): VISa        L1-L6  (Wake + NREM)
  5. 57b5ae8f (e88eb9f8): MOp         L1-L6  (Wake + NREM)

Computes per probe:
  - Full laminar depth profiles of LZC_hilb, LZC_raw, and 1/f spectral slope (L1 -> L6)
  - Per-4s-epoch laminar CSD coupling (apical L1/23 <-> somatic L5 in gamma 30-80 Hz & slow 0.5-4 Hz)
  - Layer x cell-type (RS pyramidal vs FS interneuron) firing rates, burst fractions (ISI <= 15 ms),
    OFF-period occupancy, population CV, E/I balance, spike-train LZC, and L23<->L5 spike correlation
  - L5 RS burst-triggered vs tonic-spike-triggered laminar CSD (testing apical-tuft coupling!)
  - NREM OFF->ON laminar UP-state onset propagation latency (L5 vs L2/3 vs L6)
"""
from __future__ import annotations
import re, sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import hilbert, butter, sosfiltfilt
from scipy.ndimage import gaussian_filter1d
from lfpack import LFPackReader
from one.api import ONE

HERE = Path(__file__).resolve().parent

from common_lzc import LFPACK_FILE, SCORES_NEON, ARGON_SCORES, EPOCH, FS
from lzc_algorithms import (
    compute_lzc_single_channel,
    compute_single_channel_spectral_features,
    lz76_batch,
    bandpass_filter,
    segment_epochs,
)

RESULTS = HERE / "results"

PILOT_PROBES = [
    # 16 full cortical-column sleep sessions across 4 cortical regions (5 with REM)
    ("dda5fc59", "69f42a9c-095d-4a25-bca8-61a9869871d3", "VISpm"),
    ("034e726f", "8fbfa285-d721-4a1a-8c18-f36652c17909", "VISrl"),
    ("51e53aff", "1a60a6e1-da99-4d4e-a734-39b1d4544fad", "VISa"),
    ("58b1e920", "1f555fc6-5067-428b-a284-da6fb0b6b3a0", "VISp"),
    ("15b69921", "7a620688-66cb-44d3-b79b-ccac1c8ba23e", "VISa"),
    ("ecb5520d", "f2ee886d-5b9c-4d06-a9be-ee7ae8381114", "VISa"),
    ("0deb75fb", "188fe7d5-fd1c-494f-88bc-672d77b9779e", "SSp-tr"),
    ("ebce500b", "8c732bf2-639d-496c-bf82-464bc9c2d54b", "SSp-tr"),
    ("821f1883", "88e1154c-bd92-446d-bd6d-550062666223", "SSs"),
    ("fc43390d", "3b729602-20d5-4be8-a10e-24bde8fc3092", "SSp-ul"),
    ("4aa1d525", "fddceb2e-82ba-493d-baba-c5d8af65981f", "MOp"),
    ("ff4187b5", "ebd18510-c263-4d5b-a736-a588862a6972", "MOs"),
    ("81a78eac", "03d2d8d1-a116-4763-8425-4ef7b1c1bd35", "MOp"),
    ("57b5ae8f", "e88eb9f8-fff3-469a-854d-d16adef19df0", "MOp"),
    ("537677fe", "e7080659-8319-48a6-b6fd-2e8ce8eeec49", "RSPv"),
    ("86b6ba67", "fcc167d6-cb53-4dc7-a58f-06a53cfabc84", "RSPd"),
]


def parse_cortical_layer(acronym: str) -> str:
    """Map Allen CCF cortical acronym (e.g., VISpm5, SSp-tr2/3, MOp6a) to L1/L23/L4/L5/L6."""
    a = str(acronym)
    if a.startswith("CA") or a in ("DG", "root", "void"):
        return "other"
    if re.search(r"2/3$", a):
        return "L23"
    if re.search(r"6[ab]?$", a):
        return "L6"
    if re.search(r"5$", a):
        return "L5"
    if re.search(r"4$", a):
        return "L4"
    if re.search(r"1$", a):
        return "L1"
    return "other"


def load_cortical_units(one: ONE, pid: str, sr: LFPackReader) -> dict:
    """Load spike-sorted cortical units with layer assignment and RS/FS waveform class."""
    eid, pname = one.pid2eid(pid)
    cols = [c for c in one.list_collections(eid) if c.startswith(f"alf/{pname}/")]
    col = next((c for k in ("iblsorter", "pykilosort") for c in cols if c.endswith(k)), cols[0])

    def _load(dset: str):
        try:
            return one.load_dataset(eid, dset, collection=col)
        except Exception as e:
            if "MultipleRevisions" in type(e).__name__ or "revisions" in str(e).lower():
                revs = sorted(one.list_revisions(eid, dset, collection=col))
                return one.load_dataset(eid, dset, collection=col, revision=revs[-1])
            raise

    st = np.asarray(_load("spikes.times.npy"), dtype=np.float64)
    sc = np.asarray(_load("spikes.clusters.npy"), dtype=np.int32)
    cch = np.asarray(_load("clusters.channels.npy"), dtype=np.int32)
    ptt = np.asarray(_load("clusters.peakToTrough.npy"), dtype=np.float64)
    met = _load("clusters.metrics.pqt")
    qlbl = np.asarray(met["label"].values, dtype=float) if "label" in met.columns else np.ones(len(cch))
    pres = np.asarray(met["presence_ratio"].values, dtype=float) if "presence_ratio" in met.columns else np.ones(len(cch))

    acr = np.asarray(sr.channels["acronym"], dtype=str)
    axial = np.asarray(sr.channels["axial_um"], dtype=float)
    n_ch = len(acr)
    cch_clip = np.clip(cch, 0, n_ch - 1)
    cl_layer = np.array([parse_cortical_layer(acr[ch]) for ch in cch_clip], dtype=object)
    cl_axial = axial[cch_clip]

    T_rec = float(st.max() - st.min()) if len(st) else 1.0
    counts = np.bincount(sc, minlength=len(cch))
    fr = counts / max(T_rec, 1.0)

    # Keep cortical units that pass presence & non-zero firing (and distinguish strict good vs all cortical)
    is_ctx = np.isin(cl_layer, ["L1", "L23", "L4", "L5", "L6"])
    keep_pop = is_ctx & (fr >= 0.1) & (pres >= 0.4) & (qlbl >= 0.33)
    # Cell-type classification requires somatic negative-trough waveform (ptt > 0.10 ms) & good/fair QC
    is_RS = keep_pop & (ptt >= 0.45) & (ptt <= 1.20)
    is_FS = keep_pop & (ptt >= 0.10) & (ptt <= 0.40)

    # Build fast per-cluster spike-time slices for kept cortical clusters
    kept_ids = np.flatnonzero(keep_pop)
    m_sp = np.isin(sc, kept_ids)
    st_k = st[m_sp]
    sc_k = sc[m_sp]
    order = np.argsort(sc_k, kind="mergesort")
    st_sorted = st_k[order]
    sc_sorted = sc_k[order]
    uniq_c, starts, cnts = np.unique(sc_sorted, return_index=True, return_counts=True)
    spike_dict = {int(u): np.sort(st_sorted[s : s + c]) for u, s, c in zip(uniq_c, starts, cnts)}

    return dict(
        spike_dict=spike_dict,
        cl_layer=cl_layer,
        cl_axial=cl_axial,
        ptt=ptt,
        qlbl=qlbl,
        fr=fr,
        keep_pop=keep_pop,
        is_RS=is_RS,
        is_FS=is_FS,
        col=col,
    )


def compute_layer_off_and_cv(spike_times: np.ndarray, n_ep: int, t0: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-4s-epoch OFF occupancy (>=50 ms <=10% mean), 50-ms count CV, and binary 10-ms spike-train LZC."""
    n_bins = int(round(n_ep * EPOCH / 0.01))
    if len(spike_times) < 200:
        nan = np.full(n_ep, np.nan)
        return nan, nan, nan
    idx = np.floor((spike_times - t0) / 0.01).astype(np.int64)
    idx = idx[(idx >= 0) & (idx < n_bins)]
    c10 = np.bincount(idx, minlength=n_bins)[:n_bins]

    # OFF periods: >= 5 consecutive 10-ms bins (50 ms) with <= 10% of recording mean
    silent = c10 <= 0.10 * max(c10.mean(), 1e-6)
    off = np.zeros_like(silent)
    edges = np.r_[0, np.flatnonzero(silent[1:] != silent[:-1]) + 1, len(silent)]
    for a, b in zip(edges[:-1], edges[1:]):
        if silent[a] and (b - a) >= 5:
            off[a:b] = True
    off_ep = off.reshape(n_ep, 400).mean(axis=1)

    # Synchrony: CV of 50-ms population spike counts inside each 4-s epoch
    c50 = c10.reshape(n_ep, 80, 5).sum(axis=2).astype(np.float64)
    cv_ep = c50.std(axis=1) / (c50.mean(axis=1) + 1e-6)

    # Microscopic spike-train LZ76 on 10-ms binary activity (c10 > median or > 0)
    b10 = (c10.reshape(n_ep, 400) > np.median(c10)).astype(np.uint8)
    spk_lzc = lz76_batch(b10, 2)
    return off_ep, cv_ep, spk_lzc


def compute_celltype_epoch_metrics(units: dict, n_ep: int, t0: float = 0.0) -> dict[str, np.ndarray]:
    """Compute per-4s-epoch RS burst fraction, burst rate, RS/FS rates, and L23<->L5 spike coupling."""
    T = n_ep * EPOCH
    sd = units["spike_dict"]
    cl_layer = units["cl_layer"]
    is_RS = units["is_RS"]
    is_FS = units["is_FS"]
    keep = units["keep_pop"]

    out: dict[str, np.ndarray] = {}
    layer_rates_25ms = {}

    for grp_name, mask in (
        ("all", keep),
        ("L23", keep & np.isin(cl_layer, ["L1", "L23"])),
        ("L4", keep & (cl_layer == "L4")),
        ("L5", keep & (cl_layer == "L5")),
        ("L6", keep & (cl_layer == "L6")),
    ):
        cids = np.flatnonzero(mask)
        if len(cids) >= 5:
            st_all = np.concatenate([sd[c] for c in cids if c in sd])
            off_e, cv_e, slzc_e = compute_layer_off_and_cv(st_all, n_ep, t0)
            out[f"off_{grp_name}"] = off_e
            out[f"cv_{grp_name}"] = cv_e
            out[f"spklzc_{grp_name}"] = slzc_e
            # 25-ms binned rate for cross-layer correlation (160 bins / 4-s epoch)
            n25 = n_ep * 160
            idx25 = np.floor((st_all - t0) / 0.025).astype(np.int64)
            idx25 = idx25[(idx25 >= 0) & (idx25 < n25)]
            layer_rates_25ms[grp_name] = np.bincount(idx25, minlength=n25).reshape(n_ep, 160).astype(np.float64)
        else:
            for pfx in ("off", "cv", "spklzc"):
                out[f"{pfx}_{grp_name}"] = np.full(n_ep, np.nan)

    # Cross-layer 25-ms firing correlation L23 <-> L5 per 4-s epoch
    if "L23" in layer_rates_25ms and "L5" in layer_rates_25ms:
        A = layer_rates_25ms["L23"]
        B = layer_rates_25ms["L5"]
        Ac = A - A.mean(axis=1, keepdims=True)
        Bc = B - B.mean(axis=1, keepdims=True)
        denom = np.sqrt((Ac ** 2).sum(1) * (Bc ** 2).sum(1)) + 1e-9
        out["spk_corr_L23_L5"] = (Ac * Bc).sum(1) / denom
    else:
        out["spk_corr_L23_L5"] = np.full(n_ep, np.nan)

    # Cell-type rates & single-unit burst fraction (ISI <= 15 ms, pooled per cell-type x layer)
    for layer_name, lmask in (
        ("L23", np.isin(cl_layer, ["L1", "L23"])),
        ("L5", cl_layer == "L5"),
        ("L6", cl_layer == "L6"),
        ("all", keep),
    ):
        for ct_name, cmask in (("RS", is_RS), ("FS", is_FS)):
            cids = np.flatnonzero(lmask & cmask)
            if len(cids) < 2:
                out[f"rate_{layer_name}_{ct_name}"] = np.full(n_ep, np.nan)
                if ct_name == "RS":
                    out[f"burst_frac_{layer_name}_RS"] = np.full(n_ep, np.nan)
                    out[f"burst_rate_{layer_name}_RS"] = np.full(n_ep, np.nan)
                continue
            tot_ep = np.zeros(n_ep, dtype=np.float64)
            bst_ep = np.zeros(n_ep, dtype=np.float64)
            bst_on_ep = np.zeros(n_ep, dtype=np.float64)
            for c in cids:
                if c not in sd:
                    continue
                t_c = sd[c]
                t_c = t_c[(t_c >= t0) & (t_c < t0 + T)]
                if len(t_c) < 10:
                    continue
                ep_i = np.floor((t_c - t0) / EPOCH).astype(np.int64)
                ep_i = np.clip(ep_i, 0, n_ep - 1)
                tot_ep += np.bincount(ep_i, minlength=n_ep)
                if ct_name == "RS":
                    isi = np.diff(t_c)
                    in_b = np.zeros(len(t_c), dtype=bool)
                    short = isi <= 0.015  # 15 ms -> >=67 Hz burst (Larkum / L5 Ca2+ burst)
                    in_b[:-1] |= short
                    in_b[1:] |= short
                    # Burst onsets: first spike of burst preceded by >=50 ms silence
                    pre_isi = np.r_[1.0, isi]
                    post_isi = np.r_[isi, 1.0]
                    onsets = (post_isi <= 0.015) & (pre_isi >= 0.050)
                    bst_ep += np.bincount(ep_i[in_b], minlength=n_ep)
                    bst_on_ep += np.bincount(ep_i[onsets], minlength=n_ep)
            out[f"rate_{layer_name}_{ct_name}"] = tot_ep / (EPOCH * len(cids))
            if ct_name == "RS":
                out[f"burst_frac_{layer_name}_RS"] = np.where(tot_ep >= 5, bst_ep / np.maximum(tot_ep, 1.0), np.nan)
                out[f"burst_rate_{layer_name}_RS"] = bst_on_ep / (EPOCH * len(cids))

    # E/I balance proxy (FS/RS log-ratio; Gao et al. 2017 predicts higher I/E -> steeper 1/f slope)
    for lname in ("all", "L5", "L23"):
        r_rs = out.get(f"rate_{lname}_RS", np.full(n_ep, np.nan))
        r_fs = out.get(f"rate_{lname}_FS", np.full(n_ep, np.nan))
        out[f"ie_logratio_{lname}"] = np.log10((r_fs + 0.5) / (r_rs + 0.5))

    return out


def compute_laminar_lfp_csd(sr: LFPackReader, n_ep: int) -> dict:
    """Build 60-um depth-binned laminar cortical LFP & 1D CSD, plus per-layer LZC & 1/f slope."""
    acr = np.asarray(sr.channels["acronym"], dtype=str)
    lbl = np.asarray(sr.channels["labels"], dtype=int)
    axial = np.asarray(sr.channels["axial_um"], dtype=float)
    layers = np.array([parse_cortical_layer(a) for a in acr], dtype=object)

    good_ctx = (lbl == 0) & np.isin(layers, ["L1", "L23", "L4", "L5", "L6"])
    ctx_idx = np.flatnonzero(good_ctx)
    # Sort dorsal (superficial/pia = highest axial_um) -> ventral (deep/L6 = lowest axial_um)
    order = ctx_idx[np.argsort(-axial[ctx_idx])]
    ax_s = axial[order]
    lay_s = layers[order]

    # Bin into uniform 60-um depth bins from pia (max axial_um) downward for clean 1D CSD
    ax_max, ax_min = float(ax_s.max()), float(ax_s.min())
    edges = np.arange(ax_max + 1.0, ax_min - 60.0, -60.0)  # descending from pia
    # Read all good cortical channels once
    x_raw = sr.read_samples(0, int(n_ep * EPOCH * FS), channels=order)
    x_raw = x_raw[0] if isinstance(x_raw, tuple) else x_raw
    x_uv = np.asarray(x_raw, dtype=np.float64) * 1e6  # (T, C_ctx)

    bin_lfp = []
    bin_depth_from_pia = []
    bin_layer = []
    bin_rep_ch = []  # representative single channel in each depth bin (for true single-channel LZC!)
    for i in range(len(edges) - 1):
        m = (ax_s <= edges[i]) & (ax_s > edges[i + 1])
        if m.sum() == 0:
            continue
        bin_lfp.append(x_uv[:, m].mean(axis=1))
        bin_depth_from_pia.append(ax_max - float(ax_s[m].mean()))
        # Majority layer in this 60-um bin
        vals, cnts = np.unique(lay_s[m], return_counts=True)
        bin_layer.append(str(vals[np.argmax(cnts)]))
        mid_local = np.flatnonzero(m)[m.sum() // 2]
        bin_rep_ch.append(x_uv[:, mid_local])

    LFP_grid = np.vstack(bin_lfp)  # (n_bins, T)
    depths = np.array(bin_depth_from_pia, dtype=float)
    blayers = np.array(bin_layer, dtype=object)

    # Compute 1D CSD = -d^2V/dz^2 (after mild spatial smoothing sigma=1 bin = 60 um)
    V_sm = gaussian_filter1d(LFP_grid, sigma=1.0, axis=0, mode="nearest")
    dz_mm = 0.06
    CSD = np.zeros_like(V_sm)
    CSD[1:-1] = -(V_sm[:-2] - 2.0 * V_sm[1:-1] + V_sm[2:]) / (dz_mm ** 2)
    CSD[0] = CSD[1]
    CSD[-1] = CSD[-2]

    # Single-channel LZC & 1/f slope at every depth bin (using the single representative channel!)
    n_bins = len(depths)
    depth_hilb_4s = np.empty((n_bins, n_ep), dtype=np.float32)
    depth_hilb_12s = np.empty((n_bins, n_ep), dtype=np.float32)
    depth_raw_45 = np.empty((n_bins, n_ep), dtype=np.float32)
    depth_slope_1_45 = np.empty((n_bins, n_ep), dtype=np.float32)
    depth_slope_30_45 = np.empty((n_bins, n_ep), dtype=np.float32)
    for bi in range(n_bins):
        sig = bin_rep_ch[bi]
        depth_hilb_4s[bi] = compute_lzc_single_channel(sig, FS, (0.5, 100.0), 250.0, EPOCH, 4.0, "hilb_med")["lzc"][:n_ep]
        depth_hilb_12s[bi] = compute_lzc_single_channel(sig, FS, (0.5, 100.0), 250.0, EPOCH, 12.0, "hilb_med")["lzc"][:n_ep]
        depth_raw_45[bi] = compute_lzc_single_channel(sig, FS, (0.5, 45.0), 250.0, EPOCH, 4.0, "raw_med")["lzc"][:n_ep]
        sp = compute_single_channel_spectral_features(sig, FS, EPOCH)
        depth_slope_1_45[bi] = sp["slope_1_45"][:n_ep]
        depth_slope_30_45[bi] = sp["slope_30_45"][:n_ep]

    # Also compute phase-normalized LZC (10 surrogates) on the EEG-proximal superficial bin (L1/L23)
    sup_bins = np.flatnonzero(np.isin(blayers, ["L1", "L23"]))
    l5_bins = np.flatnonzero(blayers == "L5")
    sup_bi = int(sup_bins[len(sup_bins) // 2]) if len(sup_bins) else 0
    l5_bi = int(l5_bins[len(l5_bins) // 2]) if len(l5_bins) else (n_bins // 2)

    sup_pnorm = compute_lzc_single_channel(
        bin_rep_ch[sup_bi], FS, (0.5, 100.0), 250.0, EPOCH, 4.0, "hilb_med", n_surr=10, rng_seed=77
    )["lzc_phase_norm"][:n_ep]

    # Apical (L1/L23) <-> Somatic (L5) CSD coupling per 4-s epoch
    csd_sup = CSD[sup_bins].mean(axis=0) if len(sup_bins) else CSD[0]
    csd_l5 = CSD[l5_bins].mean(axis=0) if len(l5_bins) else CSD[n_bins // 2]

    # 1. Slow/delta (0.5-4 Hz) CSD correlation (apical vs somatic dipole/coupling)
    s_sup = segment_epochs(bandpass_filter(csd_sup, FS, 0.5, 4.0), FS, EPOCH)
    s_l5 = segment_epochs(bandpass_filter(csd_l5, FS, 0.5, 4.0), FS, EPOCH)
    sc1, sc2 = s_sup - s_sup.mean(1, keepdims=True), s_l5 - s_l5.mean(1, keepdims=True)
    csd_delta_corr = (sc1 * sc2).sum(1) / (np.sqrt((sc1 ** 2).sum(1) * (sc2 ** 2).sum(1)) + 1e-9)

    # 2. Gamma (30-80 Hz) CSD amplitude envelope correlation (apical-tuft <-> L5 somatic fast coupling!)
    g_sup = np.abs(hilbert(bandpass_filter(csd_sup, FS, 30.0, 80.0)))
    g_l5 = np.abs(hilbert(bandpass_filter(csd_l5, FS, 30.0, 80.0)))
    eg1 = segment_epochs(g_sup, FS, EPOCH)
    eg2 = segment_epochs(g_l5, FS, EPOCH)
    gc1, gc2 = eg1 - eg1.mean(1, keepdims=True), eg2 - eg2.mean(1, keepdims=True)
    csd_gamma_corr = (gc1 * gc2).sum(1) / (np.sqrt((gc1 ** 2).sum(1) * (gc2 ** 2).sum(1)) + 1e-9)

    # 3. Apical CSD gamma power (L1/23 local fast synaptic input) & L5 CSD gamma power
    apical_gamma_csd = np.log10(np.maximum(eg1.mean(axis=1), 1e-9))
    l5_gamma_csd = np.log10(np.maximum(eg2.mean(axis=1), 1e-9))

    return dict(
        CSD=CSD,
        depths=depths,
        blayers=blayers,
        sup_bi=sup_bi,
        l5_bi=l5_bi,
        depth_hilb_4s=depth_hilb_4s,
        depth_hilb_12s=depth_hilb_12s,
        depth_raw_45=depth_raw_45,
        depth_slope_1_45=depth_slope_1_45,
        depth_slope_30_45=depth_slope_30_45,
        sup_pnorm=sup_pnorm.astype(np.float32),
        csd_delta_corr=csd_delta_corr[:n_ep].astype(np.float32),
        csd_gamma_corr=csd_gamma_corr[:n_ep].astype(np.float32),
        apical_gamma_csd=apical_gamma_csd[:n_ep].astype(np.float32),
        l5_gamma_csd=l5_gamma_csd[:n_ep].astype(np.float32),
    )


def compute_l5_burst_triggered_csd(
    units: dict, CSD: np.ndarray, labels: np.ndarray, t0: float = 0.0, half_samp: int = 40
) -> dict:
    """Compute laminar CSD triggered on L5 RS burst onsets vs L5 RS tonic isolated spikes
    separately in Wake (1), NREM (2), and REM (3).

    half_samp = 40 at 250 Hz -> [-160 ms, +160 ms].
    """
    n_bins, T_s = CSD.shape
    sd = units["spike_dict"]
    l5_rs = np.flatnonzero((units["cl_layer"] == "L5") & units["is_RS"])
    w = 2 * half_samp + 1
    out = {}

    for st_code, st_name in ((1, "Wake"), (2, "NREM"), (3, "REM")):
        b_times, t_times = [], []
        for c in l5_rs:
            if c not in sd:
                continue
            tc = sd[c]
            if len(tc) < 20:
                continue
            isi = np.diff(tc)
            pre = np.r_[1.0, isi]
            post = np.r_[isi, 1.0]
            ep = np.floor((tc - t0) / EPOCH).astype(np.int64)
            ok_ep = (ep >= 0) & (ep < len(labels))
            in_state = np.zeros(len(tc), dtype=bool)
            in_state[ok_ep] = labels[ep[ok_ep]] == st_code

            # Burst onset: next spike <=15 ms, preceded by >=50 ms silence
            is_b = in_state & (post <= 0.015) & (pre >= 0.050)
            # Tonic isolated spike: >=50 ms silence both before and after
            is_t = in_state & (post >= 0.050) & (pre >= 0.050)
            b_times.append(tc[is_b])
            t_times.append(tc[is_t])

        def _avg_csd(times_list, max_events=4000):
            if not times_list:
                return np.full((n_bins, w), np.nan), 0
            ts = np.concatenate(times_list)
            s_idx = np.round((ts - t0) * FS).astype(np.int64)
            s_idx = s_idx[(s_idx >= half_samp) & (s_idx < T_s - half_samp)]
            if len(s_idx) < 20:
                return np.full((n_bins, w), np.nan), len(s_idx)
            if len(s_idx) > max_events:
                rng = np.random.default_rng(42)
                s_idx = rng.choice(s_idx, size=max_events, replace=False)
            acc = np.zeros((n_bins, w), dtype=np.float64)
            for s in s_idx:
                acc += CSD[:, s - half_samp : s + half_samp + 1]
            acc /= len(s_idx)
            # Baseline-subtract [-160, -100 ms] (first 15 samples)
            acc -= acc[:, :15].mean(axis=1, keepdims=True)
            return acc.astype(np.float32), len(s_idx)

        cb, nb = _avg_csd(b_times)
        ct, nt = _avg_csd(t_times)
        out[f"csd_burst_{st_name}"] = cb
        out[f"csd_tonic_{st_name}"] = ct
        out[f"n_burst_{st_name}"] = np.int32(nb)
        out[f"n_tonic_{st_name}"] = np.int32(nt)
    return out


def compute_up_state_layer_latencies(units: dict, labels: np.ndarray, n_ep: int, t0: float = 0.0) -> dict:
    """Measure layer-specific firing onset latency at NREM OFF->ON transitions (5-ms bins)."""
    dt = 0.005
    n_bins = int(round(n_ep * EPOCH / dt))
    sd = units["spike_dict"]
    keep = units["keep_pop"]
    cl_layer = units["cl_layer"]

    all_c = np.flatnonzero(keep)
    if len(all_c) < 10:
        return {}
    st_all = np.concatenate([sd[c] for c in all_c if c in sd])
    idx = np.floor((st_all - t0) / dt).astype(np.int64)
    idx = idx[(idx >= 0) & (idx < n_bins)]
    c5 = np.bincount(idx, minlength=n_bins)[:n_bins]

    # Identify NREM OFF->ON transitions: >=16 consecutive 5-ms bins (80 ms) silent -> active >=4 bins
    silent = c5 <= 0.10 * max(c5.mean(), 1e-6)
    edges = np.r_[0, np.flatnonzero(silent[1:] != silent[:-1]) + 1, len(silent)]
    onsets = []
    for a, b in zip(edges[:-1], edges[1:]):
        if silent[a] and (b - a) >= 16 and b + 40 < n_bins and b - 40 >= 0:
            ep = int(b * dt // EPOCH)
            if ep < len(labels) and labels[ep] == 2:
                onsets.append(b)
    if len(onsets) < 15:
        return {"n_up_onsets": np.int32(len(onsets))}

    onsets = np.array(onsets, dtype=np.int64)
    hw = 30  # +/- 150 ms at 5 ms
    out = {"n_up_onsets": np.int32(len(onsets)), "up_dt_ms": (np.arange(-hw, hw + 1) * dt * 1000.0).astype(np.float32)}
    for lname, lmask in (
        ("L23", keep & np.isin(cl_layer, ["L1", "L23"])),
        ("L4", keep & (cl_layer == "L4")),
        ("L5", keep & (cl_layer == "L5")),
        ("L6", keep & (cl_layer == "L6")),
    ):
        cids = np.flatnonzero(lmask)
        if len(cids) < 3:
            continue
        stl = np.concatenate([sd[c] for c in cids if c in sd])
        il = np.floor((stl - t0) / dt).astype(np.int64)
        il = il[(il >= 0) & (il < n_bins)]
        cl5 = np.bincount(il, minlength=n_bins)[:n_bins].astype(np.float64) / (dt * len(cids))
        peth = np.mean([cl5[o - hw : o + hw + 1] for o in onsets], axis=0)
        out[f"up_peth_{lname}"] = peth.astype(np.float32)
    return out


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    force = "--force" in sys.argv
    one = ONE()
    meta_rows = []
    old_meta = {}
    if (RESULTS / "pilot_probes_meta.csv").exists():
        for _, r in pd.read_csv(RESULTS / "pilot_probes_meta.csv").iterrows():
            old_meta[str(r["pid"])] = dict(r)
    t0_all = time.time()

    for idx_p, (e8, pid, area) in enumerate(PILOT_PROBES, 1):
        out_f = RESULTS / f"bridge_{e8}_{pid[:8]}.npz"
        if out_f.exists() and not force and pid in old_meta:
            m = dict(old_meta[pid])
            m["area"] = area
            meta_rows.append(m)
            print(f"[{idx_p:2d}/{len(PILOT_PROBES)}] {e8} ({pid[:8]}, {area}) cached -> skipped", flush=True)
            continue
        t0 = time.time()
        print(f"[{idx_p:2d}/{len(PILOT_PROBES)}] Processing {e8} ({pid[:8]}, {area})...", flush=True)
        try:
            sr = LFPackReader(LFPACK_FILE, recording=pid)
            N = dict(np.load(SCORES_NEON / f"{pid}.npz"))
            A = dict(np.load(ARGON_SCORES / f"{pid}.npz"))
            n_ep = min(int(sr.ns // int(EPOCH * FS)), len(N["labels"]), len(A["labels"]))

            lab_argon = A["labels"][:n_ep]
            lab_neon = N["labels"][:n_ep]

            lam = compute_laminar_lfp_csd(sr, n_ep)
            units = load_cortical_units(one, pid, sr)
            cell = compute_celltype_epoch_metrics(units, n_ep, t0=float(sr.t0))
            sta_csd = compute_l5_burst_triggered_csd(units, lam["CSD"], lab_argon, t0=float(sr.t0))
            up_lat = compute_up_state_layer_latencies(units, lab_argon, n_ep, t0=float(sr.t0))
            sr.close()
        except Exception as exc:
            print(f"  FAILED {e8} ({pid[:8]}): {exc!r}", flush=True)
            continue

        # Unit counts summary
        cl_l = units["cl_layer"]
        meta = dict(
            eid8=e8, pid=pid, area=area, n_ep=n_ep, n_depth_bins=len(lam["depths"]),
            n_ctx_units=int(units["keep_pop"].sum()),
            n_L23_RS=int((np.isin(cl_l, ["L1", "L23"]) & units["is_RS"]).sum()),
            n_L23_FS=int((np.isin(cl_l, ["L1", "L23"]) & units["is_FS"]).sum()),
            n_L5_RS=int(((cl_l == "L5") & units["is_RS"]).sum()),
            n_L5_FS=int(((cl_l == "L5") & units["is_FS"]).sum()),
            n_L6_RS=int(((cl_l == "L6") & units["is_RS"]).sum()),
            n_L6_FS=int(((cl_l == "L6") & units["is_FS"]).sum()),
            n_nrem_argon=int((lab_argon == 2).sum()),
            n_rem_argon=int((lab_argon == 3).sum()),
            n_burst_wake=int(sta_csd["n_burst_Wake"]),
            n_burst_nrem=int(sta_csd["n_burst_NREM"]),
            n_burst_rem=int(sta_csd["n_burst_REM"]),
            n_up_onsets=int(up_lat.get("n_up_onsets", 0)),
        )
        meta_rows.append(meta)
        print(" ", meta, f"({time.time()-t0:.1f}s)", flush=True)

        # Save everything except the giant full-session CSD matrix
        save_d = {
            "t": N["t"][:n_ep],
            "t_eng_end": N["t_eng_end"],
            "engaged": N["engaged"][:n_ep],
            "moving": N["moving"][:n_ep],
            "pupil_z": N["pupil_z"][:n_ep],
            "labels_argon": lab_argon,
            "labels_neon": lab_neon,
            "substates_neon": N["substates"][:n_ep],
            "depths": lam["depths"],
            "blayers": lam["blayers"].astype(str),
            "sup_bi": np.int32(lam["sup_bi"]),
            "l5_bi": np.int32(lam["l5_bi"]),
            "depth_hilb_4s": lam["depth_hilb_4s"],
            "depth_hilb_12s": lam["depth_hilb_12s"],
            "depth_raw_45": lam["depth_raw_45"],
            "depth_slope_1_45": lam["depth_slope_1_45"],
            "depth_slope_30_45": lam["depth_slope_30_45"],
            "sup_pnorm": lam["sup_pnorm"],
            "csd_delta_corr": lam["csd_delta_corr"],
            "csd_gamma_corr": lam["csd_gamma_corr"],
            "apical_gamma_csd": lam["apical_gamma_csd"],
            "l5_gamma_csd": lam["l5_gamma_csd"],
            **{k: np.asarray(v, dtype=np.float32) for k, v in cell.items()},
            **sta_csd,
            **up_lat,
        }
        np.savez_compressed(RESULTS / f"bridge_{e8}_{pid[:8]}.npz", **save_d)

    pd.DataFrame(meta_rows).to_csv(RESULTS / "pilot_probes_meta.csv", index=False)
    print(f"\nExtracted all {len(PILOT_PROBES)} cortical columns in {time.time()-t0_all:.1f}s.")


if __name__ == "__main__":
    main()
