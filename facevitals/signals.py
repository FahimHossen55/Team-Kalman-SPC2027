"""Face-pipeline cache -> block signals, reference labels on the video time axis, ITA, classic baselines."""
import math

import numpy as np
import pandas as pd
from scipy import signal as sps

from .config import FPS_TARGET, HR_BAND_BPM, SKIN_MIN_PIX, WIN


def fill_nan_time(x):
    """Interpolate NaNs along time for every column (missed detections)."""
    shp = x.shape
    x2 = x.reshape(shp[0], -1).astype(np.float64)
    t = np.arange(shp[0])
    for j in range(x2.shape[1]):
        v = np.isfinite(x2[:, j])
        if v.all():
            continue
        x2[:, j] = np.interp(t, t[v], x2[v, j]) if v.any() else 0.0
    return x2.reshape(shp).astype(np.float32)


def blocks_rgb(c):
    """(N,25,3) block means: skin-masked where a block is usually skin, plain mean otherwise."""
    msum, mcnt, umean = c["msum"], c["mcnt"], c["umean"]
    with np.errstate(invalid="ignore", divide="ignore"):
        masked = msum / mcnt[..., None]
    good = mcnt >= SKIN_MIN_PIX
    usual = (good.mean(0, keepdims=True) >= 0.5)[..., None]
    out = np.where(usual, masked, umean)
    out[(~good)[..., None].repeat(3, -1) & usual] = np.nan
    return fill_nan_time(out)


# ---------------------------------------------------------------- reference labels
def clean_hr_series(hr):
    """-> (HR with holes interpolated, ok mask). Invalid = NaN, below 40 or above 200 bpm."""
    hr = np.asarray(hr, float).copy()
    ok = np.isfinite(hr) & (hr >= 40) & (hr <= 200)
    if ok.sum() < 2:
        return None, ok
    idx = np.arange(len(hr))
    hr[~ok] = np.interp(idx[~ok], idx[ok], hr[ok])
    return hr, ok


def load_ubfc_gt(path):
    """-> (t seconds, HR, SpO2 or None, PPG)."""
    if str(path).endswith(".xmp"):                      # Dataset 1: time(ms), HR, SpO2, PPG
        a = pd.read_csv(path, header=None).apply(pd.to_numeric, errors="coerce").values
        t = (a[:, 0] - a[0, 0]) / 1000.0
        hr, spo2, ppg = a[:, 1], (a[:, 2] if a.shape[1] > 3 else None), a[:, -1]
    else:                                               # Dataset 2: PPG / HR / time(s) as three rows
        a = np.loadtxt(path)
        ppg, hr, t = a[0], a[1], a[2] - a[2, 0]
        spo2 = None
    return t, hr.astype(float), None if spo2 is None else spo2.astype(float), ppg.astype(float)


def build_label(src, n, fps):
    """src: {'kind': 'spot'|'ubfc'|'physdrive', ...}; n, fps describe the processed video."""
    if src["kind"] == "spot":
        t, hr, ok = np.array([0.0, 1e6]), np.array([src["hr"]] * 2), np.array([1.0, 1.0])
        extra = {"mode": "spot (1 value per video)"}
    elif src["kind"] == "ubfc":
        t_gt, hr_raw, spo2, ppg = load_ubfc_gt(src["path"])
        hr, okb = clean_hr_series(hr_raw)
        vdur, gdur = n / fps, float(t_gt[-1])
        if abs(gdur - vdur) / vdur < 0.05:
            t, mode = t_gt, f"time-aligned (video {vdur:.1f}s, labels {gdur:.1f}s)"
        else:
            t, mode = np.linspace(0, (n - 1) / fps, len(t_gt)), f"proportional (video {vdur:.1f}s vs labels {gdur:.1f}s)"
        ok = okb.astype(float)
        extra = {"mode": mode, "spo2": spo2, "ppg": ppg, "t_ppg": t}
    else:                                               # one HR value per video frame
        d = pd.read_csv(src["path"])
        hr, okb = clean_hr_series(d["HR"].values)
        t, ok = np.arange(len(d)) / src["fps"], okb.astype(float)
        extra = {"mode": f"per frame ({len(d)} labels for {n} frames)", "spo2": d["SPO2"].values,
                 "ppg": d["BVP"].values, "t_ppg": t}
    if hr is None:
        return None
    return {"t": t, "hr": hr, "ok": ok, **extra}


def labels_on(L, times):
    hr = np.interp(times, L["t"], L["hr"])
    ok = np.interp(times, L["t"], L["ok"]) >= 0.999
    ok &= (times >= L["t"][0] - 0.1) & (times <= L["t"][-1] + 0.1)
    return hr.astype(np.float32), ok


# ---------------------------------------------------------------- one processed video
def load_video(cache_path, label_src=None, use_ppg=False):
    """npz written by the face pipeline -> dict on the 30 fps grid. Without label_src the HR fields are zeros."""
    c = dict(np.load(cache_path, allow_pickle=True))
    n, fps = len(c["detected"]), float(c["fps"])
    det = c["detected"].astype(bool)
    rgb, cnt = blocks_rgb(c), c["mcnt"].astype(np.float32)
    valid = ((cnt >= SKIN_MIN_PIX) & det[:, None]).astype(np.float32)
    face = fill_nan_time(c["face_rgb"])
    bright = fill_nan_time(c["bright"][:, None])[:, 0]
    skin = fill_nan_time(c["skin_frac"][:, None])[:, 0]
    L = None
    if label_src is not None:
        L = build_label(label_src, n, fps)
        if L is None:
            return None
    if abs(fps - FPS_TARGET) > 0.5:                     # low frame-rate video: resample to the 30 fps grid
        t_old, t_new = np.arange(n) / fps, np.arange(0, (n - 1) / fps + 1e-9, 1.0 / FPS_TARGET)

        def rs(a):
            flat = a.reshape(n, -1)
            out = np.stack([np.interp(t_new, t_old, flat[:, j]) for j in range(flat.shape[1])], 1)
            return out.reshape((len(t_new),) + a.shape[1:]).astype(np.float32)

        rgb, valid, cnt, face = rs(rgb), rs(valid), rs(cnt), rs(face)
        bright, skin = rs(bright[:, None])[:, 0], rs(skin[:, None])[:, 0]
        det = np.interp(t_new, t_old, det.astype(float)) > 0.5
        n = len(t_new)
    times = np.arange(n) / FPS_TARGET
    if L is None:
        hr, okm = np.zeros(n, np.float32), np.zeros(n, bool)
    else:
        hr, okm = labels_on(L, times)
    ppg, pok = np.zeros(n, np.float32), np.zeros(n, np.float32)
    if L is not None and use_ppg and L.get("ppg") is not None and n > 60:
        pp = np.interp(times, L["t_ppg"], np.nan_to_num(np.asarray(L["ppg"], float)))
        b, a = sps.butter(2, [0.7, 3.0], btype="band", fs=FPS_TARGET)
        pp = sps.filtfilt(b, a, pp)
        ppg = ((pp - pp.mean()) / (pp.std() + 1e-8)).astype(np.float32)
        pok = ((times >= L["t_ppg"][0]) & (times <= L["t_ppg"][-1])).astype(np.float32)
    return {"n": n, "src_fps": float(c["fps"]), "rgb": rgb, "valid": valid, "cnt": cnt, "ppg": ppg, "pok": pok,
            "face_rgb": face, "bright": bright, "skin_frac": skin, "detected": det, "hr": hr,
            "ok": okm.astype(np.float32), "landmarks": c["landmarks"], "label": L}


# ---------------------------------------------------------------- skin tone (ITA, estimated from video pixels)
ITA_EDGES = [55, 41, 28, 10, -30]
ITA_NAMES = ["I very light", "II light", "III intermediate", "IV tan", "V brown", "VI dark"]


def rgb_to_lab(rgb):
    c = np.clip(np.asarray(rgb, float) / 255.0, 0, 1)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def ita_of(face_rgb_median):
    L, _, b = rgb_to_lab(face_rgb_median)
    ita = math.degrees(math.atan2(L - 50.0, b))
    stratum = next((i for i, e in enumerate(ITA_EDGES) if ita > e), 5)
    return ita, stratum


# ---------------------------------------------------------------- classic baselines
def fft_hr(x, fps, band=HR_BAND_BPM, nfft=4096):
    x = sps.detrend(np.asarray(x, float))
    x = x * np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x, n=nfft))
    f = np.fft.rfftfreq(nfft, d=1.0 / fps) * 60
    m = (f >= band[0]) & (f <= band[1])
    return f[m][np.argmax(spec[m])]


def bandpass(x, fps, lo=0.7, hi=3.0, order=2):
    b, a = sps.butter(order, [lo, hi], btype="band", fs=fps)
    return sps.filtfilt(b, a, x, axis=0)


def chrom_sig(rgb, fps):
    n = rgb / (rgb.mean(0, keepdims=True) + 1e-9)
    xs, ys = 3 * n[:, 0] - 2 * n[:, 1], 1.5 * n[:, 0] + n[:, 1] - 1.5 * n[:, 2]
    xf, yf = bandpass(xs, fps), bandpass(ys, fps)
    return xf - (xf.std() / (yf.std() + 1e-9)) * yf


def pos_sig(rgb, fps, win_s=1.6):
    N, l = len(rgb), int(win_s * fps)
    H = np.zeros(N)
    Pm = np.array([[0, 1, -1], [-2, 1, 1]])
    for t in range(0, N - l + 1):
        C = rgb[t:t + l]
        S = (C / (C.mean(0, keepdims=True) + 1e-9)) @ Pm.T
        h = S[:, 0] + (S[:, 0].std() / (S[:, 1].std() + 1e-9)) * S[:, 1]
        H[t:t + l] += h - h.mean()
    return bandpass(H, fps)


def classic_hr_track(v, method, starts):
    fn = {"POS": pos_sig, "CHROM": chrom_sig}[method]
    return np.array([fft_hr(fn(v["face_rgb"][a:a + WIN].astype(float), FPS_TARGET), FPS_TARGET) for a in starts])
