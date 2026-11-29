"""BlockFormer: block-attention rPPG network (0.712 M parameters).
Parameter names are identical to the G3 training run, so its checkpoints load with strict=True."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BIN_HI, BIN_LO, BIN_W, FPS_TARGET, N_GRID, NB, WAVE_NFFT


class TemporalHead(nn.Module):
    """GRU over the features of consecutive clips."""

    def __init__(self, D, H=128):
        super().__init__()
        self.norm = nn.LayerNorm(D)
        self.core, self.out_dim = nn.GRU(D, H, batch_first=True), H

    def forward(self, f):
        return self.core(self.norm(f))[0]


class BlockFormer(nn.Module):
    """1. every one of the 25 face blocks runs through the SAME small 1D temporal CNN;
    2. a transformer across the 25 block tokens (invalid blocks switched off) scores how much each block can be trusted;
    3. the trusted blocks are fused in time -> a PPG waveform (and its spectrum) and a clip feature;
    4. a GRU over 6 consecutive clips gives the HR and a distribution over HR bins.

    forward(x, vw): x (B,L,3,25,W) in [0,1], vw (B,L,25) block validity.
    Outputs per clip: reg_cnn, reg_seq (bpm), bin_cnn, bin_seq (logits), wave, wave_logits, attn."""

    def __init__(self, hr_mean=80.0, hr_std=20.0, C=128, hidden=128, n_layers=2):
        super().__init__()
        self.C = C
        gn = lambda c: nn.GroupNorm(8 if c >= 64 else 4, c)
        self.enc = nn.Sequential(
            nn.Conv1d(3, 32, 7, 1, 3), gn(32), nn.GELU(),
            nn.Conv1d(32, 64, 5, 2, 2), gn(64), nn.GELU(),
            nn.Conv1d(64, C, 5, 2, 2), gn(C), nn.GELU(),
            nn.Conv1d(C, C, 3, 1, 1), gn(C), nn.GELU())
        self.pos = nn.Parameter(torch.zeros(1, N_GRID * N_GRID, C))
        layer = nn.TransformerEncoderLayer(C, 4, 2 * C, 0.1, batch_first=True, norm_first=True)
        self.xblock = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.score = nn.Linear(C, 1)
        self.tcn = nn.Sequential(nn.Conv1d(C, C, 5, 1, 2), gn(C), nn.GELU(), nn.Conv1d(C, C, 5, 1, 2), gn(C), nn.GELU())
        self.wave = nn.Conv1d(C, 1, 1)
        self.dim = 2 * C
        self.fc_cnn, self.bin_cnn = nn.Linear(self.dim, 1), nn.Linear(self.dim, NB)
        self.temporal = TemporalHead(self.dim, hidden)
        self.fc, self.bin_seq = nn.Linear(hidden, 1), nn.Linear(hidden, NB)
        f_bpm = torch.fft.rfftfreq(WAVE_NFFT, d=1.0 / FPS_TARGET) * 60
        cen = torch.arange(BIN_LO, BIN_HI + 1, BIN_W).float()
        self.register_buffer("A_bins", ((f_bpm.view(-1, 1) > cen.view(1, -1) - BIN_W / 2) &
                                        (f_bpm.view(-1, 1) <= cen.view(1, -1) + BIN_W / 2)).float())
        self.register_buffer("hr_mean", torch.tensor(float(hr_mean)))
        self.register_buffer("hr_std", torch.tensor(float(hr_std)))

    def wave_logits(self, w):
        """waveform (N,W) -> log power inside every HR bin (N,NB)."""
        with torch.autocast(device_type=w.device.type, enabled=False):
            w = w.float()
            w = w - w.mean(-1, keepdim=True)
            w = w * torch.hann_window(w.shape[-1], device=w.device)
            P = (torch.fft.rfft(w, n=WAVE_NFFT).abs() ** 2) @ self.A_bins
            return torch.log(P + 1e-6 * P.sum(-1, keepdim=True) + 1e-12)

    def forward(self, x, vw=None):
        B, L = x.shape[:2]
        N = B * L
        Wd = x.shape[-1]
        nb = N_GRID * N_GRID
        z = (x.flatten(0, 1) - 0.5) / 0.25                                    # (N,3,25,W)
        z = z.permute(0, 2, 1, 3).reshape(N * nb, 3, Wd)                      # every block is its own signal
        f = self.enc(z)
        T = f.shape[-1]
        f = f.view(N, nb, self.C, T)
        e = f.mean(-1) + self.pos
        invalid = torch.zeros(N, nb, dtype=torch.bool, device=x.device) if vw is None else (vw.flatten(0, 1) < 0.05)
        invalid = invalid & ~invalid.all(1, keepdim=True)
        ctx = self.xblock(e, src_key_padding_mask=invalid)
        a = F.softmax(self.score(ctx).squeeze(-1).float().masked_fill(invalid, -1e4), -1)    # (N,25) block weights
        Fz = (a.view(N, nb, 1, 1).to(f.dtype) * f).sum(1)                     # fused signal (N,C,T)
        Fz = Fz + self.tcn(Fz)
        w = F.interpolate(self.wave(Fz), size=Wd, mode="linear", align_corners=False).squeeze(1)    # (N,W)
        g = torch.cat([Fz.mean(-1), Fz.amax(-1)], -1)
        gs = self.temporal(g.view(B, L, -1))
        return {"reg_cnn": self.fc_cnn(g).view(B, L) * self.hr_std + self.hr_mean,
                "reg_seq": self.fc(gs).squeeze(-1) * self.hr_std + self.hr_mean,
                "bin_cnn": self.bin_cnn(g).view(B, L, NB), "bin_seq": self.bin_seq(gs),
                "wave": w.view(B, L, Wd), "wave_logits": self.wave_logits(w).view(B, L, NB),
                "attn": a.view(B, L, nb)}


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def load_model(path, device="cpu"):
    """Load one checkpoint (the HR mean / std of the training set are stored inside it)."""
    m = BlockFormer()
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    return m.to(device).eval()
