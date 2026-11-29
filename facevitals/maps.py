"""Block signals -> network input maps, and the training / stress-test degradations (signal level)."""
import math

import torch
import torch.nn.functional as F

from .config import (BIN_HI, BIN_LO, BIN_W, COLOR_SPACE, FPS_TARGET, HR_BAND_BPM, KE, LABEL_SIGMA, N_GRID,
                     NB, READ, SIG0, SKIN_MIN_PIX)

NBLK = N_GRID * N_GRID
YUV_T = torch.tensor([[0.299, 0.587, 0.114], [-0.169, -0.331, 0.5], [0.5, -0.419, -0.081]])
MASK_RGB = torch.tensor([150., 190., 215.])                  # surgical-mask colour


# ---------------------------------------------------------------- HR bins
def bin_centres(device):
    return torch.arange(BIN_LO, BIN_HI + 1, BIN_W, device=device).float()


def soft_label(y):
    """bpm (...,) -> Gaussian distribution over the HR bins (...,NB)."""
    d = (y.unsqueeze(-1) - bin_centres(y.device)) ** 2
    p = torch.exp(-d / (2 * LABEL_SIGMA ** 2))
    return p / p.sum(-1, keepdim=True).clamp(min=1e-8)


def decode_bins(logits, half=3):
    """logits (...,NB) -> (HR by local soft-argmax around the peak, probability mass within +-6 bpm)."""
    p = F.softmax(logits.float(), -1)
    k = p.argmax(-1, keepdim=True)
    idx = torch.arange(NB, device=p.device).view(*([1] * (p.dim() - 1)), NB)
    m = ((idx - k).abs() <= half).float()
    c = bin_centres(p.device)
    return (p * m * c).sum(-1) / (p * m).sum(-1).clamp(min=1e-8), (p * m).sum(-1)


# ---------------------------------------------------------------- input maps
def rgb_to_cs(x, cs=COLOR_SPACE):
    if cs == "RGB":
        return x
    if cs == "YUV":
        return x @ YUV_T.to(x.device).T + torch.tensor([0., 128., 128.], device=x.device)
    raise ValueError(cs)


def snr_weights(y):
    """y (B,K,25,W) rows in [0,1] -> relative spectral-SNR weights (B,K,25) in [0.2, 1]."""
    Wd = y.shape[-1]
    y = y - y.mean(-1, keepdim=True)
    y = y * torch.hann_window(Wd, device=y.device)
    spec = torch.fft.rfft(y.float(), n=1024).abs() ** 2
    f = torch.fft.rfftfreq(1024, d=1.0 / FPS_TARGET).to(y.device) * 60
    band = (f >= HR_BAND_BPM[0]) & (f <= HR_BAND_BPM[1])
    S = spec[..., band]
    nb = S.shape[-1]
    pk = S.argmax(-1, keepdim=True)
    idx = torch.arange(nb, device=y.device).view(*([1] * (S.dim() - 1)), nb)
    near = ((idx - pk).abs() <= 3).float()
    sig = (S * near).sum(-1)
    noise = (S * (1 - near)).sum(-1) / (nb - near.sum(-1)).clamp(min=1)
    snr = sig / (noise * near.sum(-1) + 1e-9)
    w = (snr / snr.amax(-1, keepdim=True).clamp(min=1e-9)).sqrt()
    return w.clamp(0.2, 1.0), snr


def to_maps(rgb, valid, snr_on=True):
    """rgb (B,K,W,25,3), valid (B,K,W,25) -> maps (B,K,3,25,W) in [0,1] and block weights.
    Every row is min-max scaled, then flattened towards 0.5 according to its spectral SNR and validity."""
    x = rgb_to_cs(rgb).permute(0, 1, 4, 3, 2)
    mn, mx = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    x = (x - mn) / (mx - mn + 1e-6)
    vw = ((valid.mean(2) - 0.2) / 0.6).clamp(0, 1)                    # (B,K,25)
    w = snr_weights(x[:, :, 0])[0] if snr_on else torch.ones_like(vw)
    w = w * vw
    x = 0.5 + (x - 0.5) * w[:, :, None, :, None]
    return x, {"w": w, "vw": vw}


# ---------------------------------------------------------------- degradations
DEG_P = {"light": 0.45, "res": 0.35, "fps": 0.30, "occ": 0.25, "gop": 0.20, "wrinkle": 0.15}
PRESETS = {"clean": {}, "lowlight": {"gain": 0.17}, "lowlight_dark": {"gain": 0.08}, "vga": {"rho": 0.64},
           "qvga": {"rho": 0.16}, "fps15": {"kdec": 2}, "fps10": {"kdec": 3},
           "lowbw": {"rho": 0.36, "kdec": 3, "gop": 0.8}, "mask": {"occ_r0": 3}, "wrinkle": {"wr_amp": 0.03},
           "combo": {"gain": 0.17, "rho": 0.16, "kdec": 3}}
STRESS = ["lowlight", "qvga", "fps10", "lowbw", "mask", "wrinkle", "combo"]


def draw_spec_narrow(B, device, g=None, p=None):
    p = p or DEG_P
    r = lambda: torch.rand(B, device=device, generator=g)
    gain = torch.where(r() < p["light"], torch.exp(math.log(0.07) + r() * (math.log(0.6) - math.log(0.07))),
                       torch.ones(B, device=device))
    rho_choices = torch.tensor([0.64, 0.36, 0.16, 0.08], device=device)
    rho = torch.where(r() < p["res"], rho_choices[(r() * 4).long().clamp(max=3)], torch.ones(B, device=device))
    kdec = torch.where(r() < p["fps"], 2 + (r() < 0.5).long(), torch.ones(B, device=device, dtype=torch.long))
    occ_r0 = torch.where(r() < p["occ"], 3 - (r() < 0.3).long(), torch.full((B,), 5, device=device, dtype=torch.long))
    gop = torch.where(r() < p["gop"], 0.3 + 1.0 * r(), torch.zeros(B, device=device))
    wr = torch.where(r() < p["wrinkle"], 0.01 + 0.03 * r(), torch.zeros(B, device=device))
    return {"gain": gain, "rho": rho, "kdec": kdec, "occ_r0": occ_r0, "gop": gop, "wr_amp": wr}


def draw_spec_wide(B, device, scale, g=None, p=None):
    """The wide library. `scale` multiplies the base probabilities (0.25 for F25, 0.50 for F50)."""
    p = p or DEG_P
    r = lambda: torch.rand(B, device=device, generator=g)
    pr = lambda k: min(1.0, float(p[k]) * scale)
    one = torch.ones(B, device=device)
    gain = torch.where(r() < pr("light"), torch.exp(math.log(0.03) + r() * (math.log(0.8) - math.log(0.03))), one)
    rho_choices = torch.tensor([0.64, 0.36, 0.16, 0.08, 0.04], device=device)
    rho = torch.where(r() < pr("res"), rho_choices[(r() * 5).long().clamp(max=4)], one)
    kd_choices = torch.tensor([2, 3, 4, 6], device=device)
    kdec = torch.where(r() < pr("fps"), kd_choices[(r() * 4).long().clamp(max=3)], torch.ones(B, device=device, dtype=torch.long))
    occ_on = r() < pr("occ")
    occ_r0 = torch.where(occ_on, 2 + (r() * 3).long().clamp(max=2), torch.full((B,), 5, device=device, dtype=torch.long))
    part = occ_on & (r() < 0.4)                                     # partial-width mask in 40 % of masked clips
    occ_c0 = torch.where(part, (r() * 2).long().clamp(max=1), torch.zeros(B, device=device, dtype=torch.long))
    occ_c1 = torch.where(part, 3 + (r() * 2).long().clamp(max=1), torch.full((B,), N_GRID - 1, device=device, dtype=torch.long))
    gop = torch.where(r() < pr("gop"), 0.2 + 2.3 * r(), torch.zeros(B, device=device))
    wr = torch.where(r() < pr("wrinkle"), 0.01 + 0.05 * r(), torch.zeros(B, device=device))
    wb_on = (r() < min(1.0, 0.5 * scale)).float().view(B, 1)
    wb = 1.0 + (torch.rand(B, 3, device=device, generator=g) - 0.5) * 0.3 * wb_on
    gamma = torch.where(r() < min(1.0, 0.4 * scale), 0.75 + 0.6 * r(), one)
    blur = (r() < min(1.0, 0.3 * scale)).float()
    return {"gain": gain, "rho": rho, "kdec": kdec, "occ_r0": occ_r0, "gop": gop, "wr_amp": wr,
            "occ_c0": occ_c0, "occ_c1": occ_c1, "wb": wb, "gamma": gamma, "blur": blur}


def preset_spec(name, B, device):
    d = PRESETS[name]
    f = lambda k, default, dt=torch.float32: torch.full((B,), d.get(k, default), device=device, dtype=dt)
    return {"gain": f("gain", 1.0), "rho": f("rho", 1.0), "kdec": f("kdec", 1, torch.long),
            "occ_r0": f("occ_r0", 5, torch.long), "gop": f("gop", 0.0), "wr_amp": f("wr_amp", 0.0)}


def _degrade_base(rgb, valid, cnt, spec, g=None):
    device = rgb.device
    B, K, W = rgb.shape[:3]
    v5 = lambda t: t.view(B, 1, 1, 1, 1)
    randn = lambda *s: torch.randn(*s, device=device, generator=g)
    x = rgb
    if (spec["wr_amp"] > 0).any():                        # wrinkle-like texture modulated by slow head motion
        n = W // 30 + 2
        m = F.interpolate(randn(B * K, 1, n), size=W, mode="linear", align_corners=False).view(B, K, W, 1, 1)
        tex = randn(B, K, 1, NBLK, 1)
        x = x * (1 + v5(spec["wr_amp"]) * m * tex * 3.0)
    gain = v5(spec["gain"])
    x = x * gain
    cntc = cnt.unsqueeze(-1).clamp(min=SKIN_MIN_PIX)
    var_light = (x.clamp(min=0) / KE + READ ** 2) * (gain < 1).float()         # Poisson shot + Gaussian read noise
    var_res = SIG0 ** 2 * (1.0 / v5(spec["rho"]) - 1.0)                          # fewer pixels per block
    x = x + randn(*x.shape) * torch.sqrt((var_light + var_res) / cntc)
    if (spec["gop"] > 0).any():                           # compression: brightness offset changing every 12 frames
        L = 12
        nG = W // L + 2
        off = randn(B, K, nG, NBLK) * spec["gop"].view(B, 1, 1, 1)
        phase = torch.randint(0, L, (B, K, 1), device=device, generator=g)
        gi = ((torch.arange(W, device=device).view(1, 1, W) + phase) // L).long()
        x = x + torch.gather(off, 2, gi.unsqueeze(-1).expand(B, K, W, NBLK)).unsqueeze(-1)
    occ = (torch.arange(NBLK, device=device) // N_GRID).view(1, 1, 1, -1) >= spec["occ_r0"].view(B, 1, 1, 1)
    if occ.any():
        mcol = MASK_RGB.to(device) * gain + randn(*x.shape) * 1.5
        x = torch.where(occ.unsqueeze(-1), mcol, x)
        valid = valid * (~occ).float()
        cnt = torch.where(occ, torch.full_like(cnt, 2.0), cnt)
    return x.clamp(0, 255), valid, cnt


def apply_degrade(rgb, valid, cnt, spec, g=None):
    """rgb (B,K,W,25,3) 0..255, valid/cnt (B,K,W,25). Frame-rate decimation is done earlier, when clips are gathered.
    Wide-library keys (white balance, gamma, grid blur, partial mask) are applied first when present."""
    if not ("wb" in spec or "occ_c0" in spec):
        return _degrade_base(rgb, valid, cnt, spec, g)
    spec = dict(spec)
    device = rgb.device
    B, K, W = rgb.shape[:3]
    x = rgb
    if "wb" in spec:
        x = x * spec["wb"].view(B, 1, 1, 1, 3)
    if "gamma" in spec:
        x = 255.0 * (x.clamp(min=0, max=255) / 255.0) ** spec["gamma"].view(B, 1, 1, 1, 1)
    if "blur" in spec and bool((spec["blur"] > 0).any()):
        z = x.permute(0, 1, 2, 4, 3).reshape(-1, 3, N_GRID, N_GRID)
        ker = torch.ones(3, 1, 3, 3, device=device) / 9.0
        zb = F.conv2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), ker, groups=3)
        zb = zb.reshape(B, K, W, 3, NBLK).permute(0, 1, 2, 4, 3)
        m = spec["blur"].view(B, 1, 1, 1, 1)
        x = x * (1 - m) + zb * m
    if "occ_c0" in spec:
        rows = (torch.arange(NBLK, device=device) // N_GRID).view(1, 1, 1, -1)
        cols = (torch.arange(NBLK, device=device) % N_GRID).view(1, 1, 1, -1)
        r0, c0, c1 = spec["occ_r0"].view(B, 1, 1, 1), spec["occ_c0"].view(B, 1, 1, 1), spec["occ_c1"].view(B, 1, 1, 1)
        partial = (c0 > 0) | (c1 < N_GRID - 1)
        occp = (rows >= r0) & (cols >= c0) & (cols <= c1) & partial
        if bool(occp.any()):
            gain = spec["gain"].view(B, 1, 1, 1, 1)
            mcol = MASK_RGB.to(device) * gain + torch.randn(*x.shape, device=device) * 1.5
            x = torch.where(occp.unsqueeze(-1), mcol, x)
            valid = valid * (~occp).float()
            cnt = torch.where(occp, torch.full_like(cnt, 2.0), cnt)
            spec["occ_r0"] = torch.where(partial.view(B), torch.full_like(spec["occ_r0"], N_GRID), spec["occ_r0"])
    return _degrade_base(x, valid, cnt, spec, g)
