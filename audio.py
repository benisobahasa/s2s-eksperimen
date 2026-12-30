"""Controlled audio degradation and signal features (measured from audio only)."""
import numpy as np
from scipy.signal import butter, sosfilt, resample_poly, fftconvolve

SR = 16000


def _noise(x, snr_db, rng):
    n = rng.standard_normal(len(x))
    n = sosfilt(butter(1, 1000, "low", fs=SR, output="sos"), n) + 0.3 * n
    gain = np.sqrt(np.mean(x**2) / (np.mean(n**2) * 10 ** (snr_db / 10) + 1e-12))
    return x + gain * n


def _reverb(x, rt60, rng):
    n = int(rt60 * SR)
    h = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n)
    h *= 0.5 / np.sqrt(np.sum(h**2))
    h[0] = 1.0
    return fftconvolve(x, h)[: len(x)]


def _codec(x):
    """8 kHz + 8-bit mu-law (telephone-like)."""
    y = resample_poly(x, 1, 2)
    y = np.clip(y, -1, 1)
    c = np.sign(y) * np.log1p(255 * np.abs(y)) / np.log(256)
    c = np.round(c * 127) / 127
    y = np.sign(c) * (np.power(256, np.abs(c)) - 1) / 255
    return resample_poly(y, 2, 1)[: len(x)]


def _clip(x, frac):
    t = frac * np.max(np.abs(x))
    return np.clip(x, -t, t) / (frac + 1e-9)


CONDITIONS = {
    "clean": lambda x, r: x,
    "noise15": lambda x, r: _noise(x, 15, r),
    "noise5": lambda x, r: _noise(x, 5, r),
    "noise0": lambda x, r: _noise(x, 0, r),
    "reverb04": lambda x, r: _reverb(x, 0.4, r),
    "reverb09": lambda x, r: _reverb(x, 0.9, r),
    "codec": lambda x, r: _codec(x),
    "clip": lambda x, r: _clip(x, 0.15),
}


def degrade(x, name, seed):
    y = CONDITIONS[name](x, np.random.default_rng(seed))
    peak = np.max(np.abs(y)) + 1e-9
    return (y / max(1.0, peak)).astype(np.float32)


def signal_features(x):
    frame, hop = 400, 160
    x = np.pad(x, (0, max(0, frame - len(x))))
    F = np.lib.stride_tricks.sliding_window_view(x, frame)[::hop]
    e = 10 * np.log10(np.mean(F**2, axis=1) + 1e-10)
    P = np.abs(np.fft.rfft(F * np.hanning(frame), axis=1)) ** 2 + 1e-12
    avg = P.mean(axis=0)
    cum = np.cumsum(avg) / avg.sum()
    loud = P[e > np.percentile(e, 50)]
    d = np.diff(e)
    peak = np.max(np.abs(x)) + 1e-9
    return {
        "sig_snr": float(np.percentile(e, 95) - np.percentile(e, 10)),
        "sig_clip": float(np.mean(np.abs(x) > 0.98 * peak)),
        "sig_rolloff": float(np.searchsorted(cum, 0.99) * SR / frame),
        "sig_flatness": float(np.mean(np.exp(np.mean(np.log(loud), 1)) / np.mean(loud, 1))),
        "sig_decay": float(-np.mean(d[d < 0])) if np.any(d < 0) else 0.0,
        "sig_rms": float(10 * np.log10(np.mean(x**2) + 1e-10)),
        "sig_dur": len(x) / SR,
    }
