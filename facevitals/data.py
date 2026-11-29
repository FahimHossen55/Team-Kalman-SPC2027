"""All processed videos held on the device; draws training sequences and evaluation clips."""
import numpy as np
import pandas as pd
import torch

from .config import BALANCE_ALPHA, FPS_TARGET, MIN_LABEL_OK, SPEED_AUG, STEP, WIN
from .maps import DEG_P, apply_degrade, draw_spec_narrow, preset_spec, to_maps


class GPUData:
    def __init__(self, keys, vids, rec=None, device="cpu", balance=BALANCE_ALPHA):
        """rec (DataFrame with key, dataset, stratum) is needed only for training sampling."""
        self.device = torch.device(device)
        self.keys = list(keys)
        self.lens = torch.tensor([vids[k]["n"] for k in self.keys], device=self.device)
        self.offs = torch.cumsum(torch.cat([torch.zeros(1, device=self.device, dtype=torch.long), self.lens[:-1]]), 0)
        for f in ("rgb", "valid", "cnt", "hr", "ok", "ppg", "pok"):
            setattr(self, f, torch.from_numpy(np.concatenate([vids[k][f] for k in self.keys])).float().to(self.device))
        self.step = STEP
        if rec is not None:
            r = rec.set_index("key").loc[self.keys]
            self.gid = torch.tensor(r["stratum"].values, device=self.device).long()
            lens_np = self.lens.cpu().numpy().astype(float)
            cell = pd.Series([f"{d}|{s}" for d, s in zip(r["dataset"], r["stratum"])])
            size = pd.Series(lens_np).groupby(cell).transform("sum").values
            p = lens_np / size * size ** (1 - balance)
            self.p = torch.tensor(p / p.sum(), device=self.device).float()

    def _gather(self, vid, pos, fields):
        last = (self.lens[vid] - 1).view(-1, *[1] * (pos.dim() - 1))
        pos = pos.clamp(min=0).minimum(last.float())
        i0 = pos.floor().long()
        i1 = torch.minimum(i0 + 1, last)
        w = pos - i0.float()
        base = self.offs[vid].view(-1, *[1] * (pos.dim() - 1))
        g0, g1 = i0 + base, i1 + base
        out = {}
        for f in fields:
            a = getattr(self, f)
            if f in ("ok", "pok"):
                out[f] = a[g0] * a[g1]
            else:
                ww = w.view(*w.shape, *[1] * (a.dim() - 1))
                out[f] = a[g0] * (1 - ww) + a[g1] * ww
        return out

    def windows(self, vid, start, speed, n_clips, spec=None):
        """Raw windows and, if spec is given, degraded windows for the same clips."""
        B = vid.shape[0]
        k = torch.arange(n_clips, device=self.device).view(1, -1, 1) * self.step
        j = torch.arange(WIN, device=self.device).view(1, 1, -1)
        pos = start.view(-1, 1, 1) + speed.view(-1, 1, 1) * (k + j).float()
        d = self._gather(vid, pos, ("rgb", "valid", "cnt", "hr", "ok", "ppg", "pok"))
        out = {"rgb": d["rgb"], "valid": d["valid"], "cnt": d["cnt"], "y": d["hr"].mean(-1) * speed.view(-1, 1),
               "ok": d["ok"].mean(-1) >= MIN_LABEL_OK, "vid": vid, "ppg": d["ppg"], "pok": d["pok"].mean(-1) >= 0.99}
        if spec is not None:
            base = {"rgb": d["rgb"], "valid": d["valid"], "cnt": d["cnt"]}
            if (spec["kdec"] > 1).any():                # frame-rate decimation: keep every k-th frame, interpolate
                kd = spec["kdec"].view(-1, 1, 1).float()
                lo = torch.floor(pos / kd) * kd
                a = self._gather(vid, lo, ("rgb", "valid", "cnt"))
                b = self._gather(vid, lo + kd, ("rgb", "valid", "cnt"))
                w = (pos - lo) / kd
                dec = spec["kdec"] > 1
                for name in base:
                    ww = w.view(*w.shape, *[1] * (a[name].dim() - 3))
                    mixed = a[name] * (1 - ww) + b[name] * ww
                    base[name] = torch.where(dec.view(B, *[1] * (a[name].dim() - 1)), mixed, base[name])
            out["rgb_d"], out["valid_d"], out["cnt_d"] = apply_degrade(base["rgb"], base["valid"], base["cnt"], spec)
        return out

    def sample(self, batch, n_clips, spec_fn=None):
        vid = torch.multinomial(self.p, batch, replacement=True)
        speed = torch.empty(batch, device=self.device).uniform_(*SPEED_AUG)
        span = speed * ((n_clips - 1) * self.step + WIN - 1)
        room = (self.lens[vid].float() - 1 - span).clamp(min=0)
        start = torch.rand(batch, device=self.device) * room
        w = self.windows(vid, start, speed, n_clips, spec_fn(batch) if spec_fn else None)
        w["gid"] = self.gid[vid]
        return w

    def eval_windows(self, i, preset=None, seed=123, snr_on=True):
        """All 10 s clips (0.5 s step) of video i. 'mix' = fixed random mixture from the narrow library."""
        n = int(self.lens[i])
        starts = torch.arange(0, n - WIN + 1, self.step, device=self.device).float()
        M = len(starts)
        vid = torch.full((M,), i, device=self.device, dtype=torch.long)
        spec = None
        if preset is not None and preset != "clean":
            if preset == "mix":
                g = torch.Generator(device=self.device)
                g.manual_seed(seed + i)
                spec = draw_spec_narrow(M, self.device, g, {k: 0.7 for k in DEG_P})
            else:
                spec = preset_spec(preset, M, self.device)
        w = self.windows(vid, starts, torch.ones_like(starts), 1, spec)
        sfx = "" if spec is None else "_d"
        x, ex = to_maps(w["rgb" + sfx], w["valid" + sfx], snr_on)
        return {"x": x[:, 0], "y": w["y"][:, 0], "ok": w["ok"][:, 0],
                "t": (starts.cpu().numpy() + WIN / 2) / FPS_TARGET, "vw": ex["vw"][:, 0]}
