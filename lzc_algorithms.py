"""Fast, exact single-channel Lempel-Ziv complexity algorithms for mouse LFP sleep analysis.

Implements literature-grounded LZ76 complexity and binarization/symbolization pipelines:
  - Exact LZ76 (Lempel & Ziv 1976; Kaspar & Schuster 1987) with Numba JIT acceleration
  - Raw-voltage binarization (median / mean; Abasolo et al. 2015; Zhang et al. 2001)
  - Hilbert-envelope binarization (median / mean; Schartner et al. 2015, 2017;
    Schwartzman, Schartner et al. 2019; Aamodt et al. 2021; Hohn et al. 2024)
  - Permutation Lempel-Ziv Complexity (PLZC, m=3; Bai et al. 2015; Gonzalez et al. 2022)
  - Phase-randomized Fourier surrogate normalization (LZs_N; Schartner et al. 2015, 2017)
  - Single-channel 1/f spectral slope comparator (Lendner et al. 2020; Hohn et al. 2024;
    Rahimi et al. 2026)
"""
from __future__ import annotations
import math
import numpy as np
from numba import njit, prange
from scipy.signal import butter, sosfiltfilt, hilbert, welch, decimate


@njit(cache=True)
def lz76_count(seq: np.ndarray) -> int:
    """Exact Kaspar-Schuster (1987) LZ76 complexity count c(n) for an integer sequence.

    Matches the exhaustive Lempel-Ziv (1976) parsing used across EEG/LFP literature
    (Zhang et al. 2001; Aboy et al. 2006; Abasolo et al. 2015; Schartner et al. 2015, 2017).
    """
    n = seq.shape[0]
    if n <= 1:
        return n
    c = 1
    i = 0
    k = 1
    l = 1
    k_max = 1
    while True:
        if seq[i + k - 1] == seq[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i = 0
                k = 1
                k_max = 1
            else:
                k = 1
    return c


@njit(cache=True)
def lz76_norm_ks(seq: np.ndarray, alphabet_size: int = 2) -> float:
    """Kaspar-Schuster normalized LZ76: c(n) / (n / log_A(n))."""
    n = seq.shape[0]
    if n <= 1:
        return 0.0
    c = lz76_count(seq)
    b = n / (math.log(n) / math.log(alphabet_size))
    return c / b


@njit(parallel=True, cache=True)
def lz76_batch(seqs: np.ndarray, alphabet_size: int = 2) -> np.ndarray:
    """Batch Kaspar-Schuster normalized LZ76 over axis 0: (M, N) -> (M,)."""
    m = seqs.shape[0]
    out = np.empty(m, dtype=np.float64)
    for idx in prange(m):
        out[idx] = lz76_norm_ks(seqs[idx], alphabet_size)
    return out


@njit(cache=True)
def _ordinal_m3(x: np.ndarray, tau: int = 1) -> np.ndarray:
    """Encode 1D float signal into m=3 ordinal patterns (6 symbols: 0..5)."""
    n = x.shape[0] - 2 * tau
    out = np.empty(n, dtype=np.uint8)
    for i in range(n):
        a = x[i]
        b = x[i + tau]
        c = x[i + 2 * tau]
        if a <= b:
            if b <= c:
                out[i] = 0
            elif a <= c:
                out[i] = 1
            else:
                out[i] = 2
        else:
            if a <= c:
                out[i] = 3
            elif b <= c:
                out[i] = 4
            else:
                out[i] = 5
    return out


@njit(parallel=True, cache=True)
def plzc_batch(X: np.ndarray, tau: int = 1) -> np.ndarray:
    """Batch Permutation LZ76 Complexity (m=3, 6 symbols) over axis 0: (M, N) -> (M,)."""
    m = X.shape[0]
    out = np.empty(m, dtype=np.float64)
    for idx in prange(m):
        sym = _ordinal_m3(X[idx], tau)
        out[idx] = lz76_norm_ks(sym, 6)
    return out


def bandpass_filter(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    """Zero-phase Butterworth bandpass filter along axis 0 (time).

    Handles 1D (T,) or 2D (T, C) arrays cleanly; clamps hi strictly below Nyquist.
    """
    nyq = 0.5 * fs
    hi_eff = min(hi, nyq * 0.96)
    if lo <= 0.0:
        sos = butter(order, hi_eff / nyq, btype="lowpass", output="sos")
    else:
        sos = butter(order, [lo / nyq, hi_eff / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, x, axis=0).astype(np.float64)


def resample_signal(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    """Anti-aliased integer decimation along axis 0 (250 -> 125 or 50 Hz)."""
    if abs(fs_out - fs_in) < 1e-6:
        return np.asarray(x, dtype=np.float64)
    q = int(round(fs_in / fs_out))
    if abs(fs_in / q - fs_out) < 1e-6 and q >= 2:
        return decimate(x, q, ftype="iir", zero_phase=True, axis=0).astype(np.float64)
    # Fallback polyphase/FFT resample
    from scipy.signal import resample_poly
    from math import gcd
    up, down = int(round(fs_out)), int(round(fs_in))
    g = gcd(up, down)
    return resample_poly(x, up // g, down // g, axis=0).astype(np.float64)


def segment_epochs(x: np.ndarray, fs: float, epoch_s: float = 4.0, win_s: float | None = None) -> np.ndarray:
    """Slice 1D signal (T,) into epochs aligned to `epoch_s` centers with window width `win_s`.

    When win_s == epoch_s (or None), returns exact non-overlapping epochs (n_ep, n_win).
    When win_s > epoch_s (e.g., 8 s or 12 s centered on each 4-s epoch), uses symmetric
    centered windows clamped at recording boundaries so epoch index matches neon_scorer!
    """
    if win_s is None:
        win_s = epoch_s
    step = int(round(epoch_s * fs))
    wlen = int(round(win_s * fs))
    n_ep = len(x) // step
    if wlen == step:
        return x[: n_ep * step].reshape(n_ep, step).copy()
    half = wlen // 2
    out = np.empty((n_ep, wlen), dtype=np.float64)
    T = len(x)
    for i in range(n_ep):
        center = i * step + step // 2
        s0 = center - half
        s1 = s0 + wlen
        if s0 < 0:
            s0, s1 = 0, wlen
        elif s1 > T:
            s1 = T
            s0 = max(0, T - wlen)
        out[i] = x[s0:s1]
    return out


def detrend_epochs(X: np.ndarray) -> np.ndarray:
    """Fast vectorized linear detrend along axis 1 of (n_ep, n_win)."""
    n = X.shape[1]
    t = np.arange(n, dtype=np.float64)
    t = t - t.mean()
    denom = float(np.dot(t, t))
    xm = X.mean(axis=1, keepdims=True)
    Xc = X - xm
    slope = (Xc @ t) / denom
    return Xc - slope[:, None] * t[None, :]


def compute_lzc_single_channel(
    x_raw: np.ndarray,
    fs_in: float = 250.0,
    band: tuple[float, float] = (0.5, 45.0),
    fs_target: float = 250.0,
    epoch_s: float = 4.0,
    win_s: float | None = None,
    method: str = "raw_med",
    tau: int = 1,
    n_surr: int = 0,
    rng_seed: int = 0,
) -> dict[str, np.ndarray]:
    """Compute single-channel LZC trace across epochs aligned to 4-s `epoch_s`.

    Parameters
    ----------
    x_raw : 1D array, single-channel LFP at `fs_in`.
    band : (lo_hz, hi_hz) zero-phase Butterworth bandpass before segmentation.
    fs_target : target sampling rate (e.g., 250, 125, 50 Hz).
    epoch_s : epoch step in seconds (4.0 s to align 1-to-1 with neon_scorer).
    win_s : analysis window width in seconds (default = epoch_s; e.g., 2, 4, 8, 12 s).
    method :
        'raw_med'   : raw voltage > epoch median -> LZ76 (Abasolo/Zhang/Pascovich)
        'raw_mean'  : raw voltage > epoch mean   -> LZ76 (Abasolo 2015)
        'hilb_med'  : |Hilbert(x)| > epoch median -> LZ76 (Aamodt 2021 / Hohn 2024)
        'hilb_mean' : |Hilbert(x)| > epoch mean   -> LZ76 (Schartner 2015/2017/2019)
        'plzc'      : ordinal patterns (m=3, tau) -> LZ76 (Bai 2015 / Gonzalez 2022)
    n_surr : if > 0, also compute phase-randomized Fourier surrogate LZC (`lzc_surr`)
             and surrogate-normalized ratio `lzc_norm = lzc / lzc_surr`.
    """
    x = np.asarray(x_raw, dtype=np.float64)
    # 1. Resample first if target < input (with anti-aliasing), then bandpass
    if fs_target < fs_in - 1e-6:
        x = resample_signal(x, fs_in, fs_target)
        fs = fs_target
    else:
        fs = fs_in
    x_filt = bandpass_filter(x, fs, band[0], band[1], order=4)

    # 2. Segment and linear-detrend each epoch
    E = segment_epochs(x_filt, fs, epoch_s=epoch_s, win_s=win_s)
    E = detrend_epochs(E)

    def _score_matrix(M: np.ndarray) -> np.ndarray:
        if method == "raw_med":
            thr = np.median(M, axis=1, keepdims=True)
            B = (M > thr).astype(np.uint8)
            return lz76_batch(B, 2)
        elif method == "raw_mean":
            thr = np.mean(M, axis=1, keepdims=True)
            B = (M > thr).astype(np.uint8)
            return lz76_batch(B, 2)
        elif method == "hilb_med":
            env = np.abs(hilbert(M, axis=1))
            thr = np.median(env, axis=1, keepdims=True)
            B = (env > thr).astype(np.uint8)
            return lz76_batch(B, 2)
        elif method == "hilb_mean":
            env = np.abs(hilbert(M, axis=1))
            thr = np.mean(env, axis=1, keepdims=True)
            B = (env > thr).astype(np.uint8)
            return lz76_batch(B, 2)
        elif method == "plzc":
            return plzc_batch(M, tau=tau)
        else:
            raise ValueError(f"Unknown method: {method}")

    lzc = _score_matrix(E)
    res = {"lzc": lzc}

    if n_surr > 0:
        rng = np.random.default_rng(rng_seed)
        n_ep, n_w = E.shape
        F = np.fft.rfft(E, axis=1)
        mag = np.abs(F)
        surr_acc = np.zeros(n_ep, dtype=np.float64)
        n_freq = F.shape[1]
        for _ in range(n_surr):
            phases = rng.uniform(0.0, 2.0 * np.pi, size=(n_ep, n_freq))
            phases[:, 0] = 0.0
            if n_w % 2 == 0:
                phases[:, -1] = 0.0
            Fs = mag * np.exp(1j * phases)
            Es = np.fft.irfft(Fs, n=n_w, axis=1)
            surr_acc += _score_matrix(Es)
        lzc_surr = surr_acc / n_surr
        res["lzc_surr"] = lzc_surr
        res["lzc_phase_norm"] = lzc / np.maximum(lzc_surr, 1e-9)

    return res


def compute_single_channel_spectral_features(
    x_raw: np.ndarray,
    fs: float = 250.0,
    epoch_s: float = 4.0,
) -> dict[str, np.ndarray]:
    """Compute single-channel 1/f spectral slopes (1-45 Hz & 30-45 Hz) and delta/theta power.

    Direct single-channel comparators from Hohn et al. (2024), Lendner et al. (2020),
    and Rahimi et al. (2026).
    """
    x = np.asarray(x_raw, dtype=np.float64)
    E = segment_epochs(x, fs, epoch_s=epoch_s, win_s=epoch_s)
    E = detrend_epochs(E)
    nperseg = int(round(2.0 * fs))
    freqs, P = welch(E, fs=fs, window="hann", nperseg=nperseg, noverlap=nperseg // 2, axis=1)
    logP = np.log10(np.maximum(P, 1e-20))
    logF = np.log10(np.maximum(freqs, 1e-12))

    def _fit_slope(f_lo: float, f_hi: float) -> np.ndarray:
        m = (freqs >= f_lo) & (freqs <= f_hi)
        xf = logF[m]
        xc = xf - xf.mean()
        denom = float(np.dot(xc, xc))
        Y = logP[:, m]
        Yc = Y - Y.mean(axis=1, keepdims=True)
        return (Yc @ xc) / denom

    m_delta = (freqs >= 1.0) & (freqs <= 4.0)
    m_theta = (freqs >= 6.0) & (freqs <= 10.0)
    m_sigma = (freqs >= 10.0) & (freqs <= 16.0)
    m_gamma = (freqs >= 30.0) & (freqs <= 55.0)

    return {
        "slope_1_45": _fit_slope(1.0, 45.0),
        "slope_30_45": _fit_slope(30.0, 45.0),
        "log_delta": np.log10(np.maximum(P[:, m_delta].mean(axis=1), 1e-20)),
        "log_theta": np.log10(np.maximum(P[:, m_theta].mean(axis=1), 1e-20)),
        "log_sigma": np.log10(np.maximum(P[:, m_sigma].mean(axis=1), 1e-20)),
        "log_gamma": np.log10(np.maximum(P[:, m_gamma].mean(axis=1), 1e-20)),
        "slow_fast": (
            np.log10(np.maximum(P[:, m_delta].mean(axis=1), 1e-20))
            - np.log10(np.maximum(P[:, m_gamma].mean(axis=1), 1e-20))
        ),
    }


if __name__ == "__main__":
    # Sanity & speed self-test
    import time
    rng = np.random.default_rng(42)
    n_ep, fs = 1000, 250.0
    T = int(n_ep * 4 * fs)
    t = np.arange(T) / fs
    sine = np.sin(2 * np.pi * 2.0 * t)
    white = rng.standard_normal(T)
    pink = np.fft.irfft(np.fft.rfft(white) / np.maximum(np.fft.rfftfreq(T, 1 / fs), 0.1) ** 0.75, n=T)
    brown = np.fft.irfft(np.fft.rfft(white) / np.maximum(np.fft.rfftfreq(T, 1 / fs), 0.1) ** 1.5, n=T)
    for meth in ("raw_med", "raw_mean", "hilb_med", "hilb_mean", "plzc"):
        t0 = time.time()
        vals = {}
        for name, sig in (("2Hz_sine", sine), ("brown_1/f3", brown), ("pink_1/f1.5", pink), ("white", white)):
            vals[name] = float(np.mean(compute_lzc_single_channel(sig, fs_in=fs, method=meth)["lzc"]))
        dt = time.time() - t0
        print(f"{meth:10s} ({dt:.2f}s for 4x1000 ep): " + ", ".join(f"{k}={v:.4f}" for k, v in vals.items()))
