"""Per-clip prediction, Viterbi fusion and ensembling."""
import numpy as np
import torch
import torch.nn.functional as F

from .config import BIN_LO, BIN_W, N_GRID, NB, SEQ_LEN
from .maps import decode_bins


@torch.no_grad()
def predict_clips(model, x, vw, chunk=SEQ_LEN, batch=64):
    """x (M,3,25,W) consecutive clips of one video, vw (M,25) -> per-clip predictions (numpy).
    Clips are fed to the GRU in consecutive groups of 6, as in the G3 evaluation."""
    model.eval()
    device = x.device
    M, Wd = x.shape[0], x.shape[-1]
    res = {k: torch.empty(M, device=device) for k in ("reg_cnn", "reg_seq", "bin_seq", "conf", "wave")}
    res["pbin"] = torch.empty(M, NB, device=device)
    res["attn"] = torch.zeros(M, N_GRID * N_GRID, device=device)
    res["waveform"] = torch.zeros(M, Wd, device=device)

    def put(sl, out):
        res["reg_cnn"][sl] = out["reg_cnn"].float().reshape(-1)
        res["reg_seq"][sl] = out["reg_seq"].float().reshape(-1)
        hb, cb = decode_bins(out["bin_seq"])
        res["bin_seq"][sl], res["conf"][sl] = hb.reshape(-1), cb.reshape(-1)
        res["pbin"][sl] = F.softmax(out["bin_seq"].float(), -1).reshape(-1, NB)
        res["wave"][sl] = decode_bins(out["wave_logits"])[0].reshape(-1)
        res["attn"][sl] = out["attn"].float().reshape(-1, N_GRID * N_GRID)
        res["waveform"][sl] = out["wave"].float().reshape(-1, Wd)

    nfull = M // chunk
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        for i in range(0, nfull, batch):
            j = min(i + batch, nfull)
            put(slice(i * chunk, j * chunk), model(x[i * chunk:j * chunk].reshape(j - i, chunk, *x.shape[1:]).float(),
                                                   vw[i * chunk:j * chunk].reshape(j - i, chunk, -1).float()))
        if M > nfull * chunk:
            put(slice(nfull * chunk, M), model(x[nfull * chunk:][None].float(), vw[nfull * chunk:][None].float()))
    r = {k: v.cpu().numpy() for k, v in res.items()}
    r["reg"], r["bin"] = r["reg_seq"], r["bin_seq"]
    r["fuse"] = 0.5 * (r["reg_seq"] + r["bin_seq"])
    r["fuse3"] = (r["reg_seq"] + r["bin_seq"] + r["wave"]) / 3.0
    return r


def viterbi_hr(pbin, sigma=3.0):
    """pbin (M,NB) posteriors of consecutive clips -> HR path under a slowly-changing-HR prior.
    Uses the whole sequence (backtracking), so it is an OFFLINE step."""
    M = len(pbin)
    L = np.log(np.asarray(pbin, np.float64) + 1e-6)
    idx = np.arange(NB)
    Tm = -(((idx[:, None] - idx[None, :]) * BIN_W) ** 2) / (2 * sigma ** 2)
    score, back = L[0].copy(), np.zeros((M, NB), np.int32)
    for t in range(1, M):
        cand = score[:, None] + Tm
        back[t] = cand.argmax(0)
        score = cand.max(0) + L[t]
    path = np.zeros(M, int)
    path[-1] = score.argmax()
    for t in range(M - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return (BIN_LO + path * BIN_W).astype(np.float32)


def add_vit(e):
    e["vit"] = viterbi_hr(e["pbin"]) if len(e["pbin"]) > 1 else e["fuse"].copy()
    return e


def eval_video(model, clips):
    """clips: output of GPUData.eval_windows -> predictions with every output head."""
    p = predict_clips(model, clips["x"], clips["vw"])
    p["pbin"] = p["pbin"].astype(np.float16)             # same precision as the G3 evaluation
    p.update({"t": clips["t"], "y": clips["y"].cpu().numpy(), "ok": clips["ok"].cpu().numpy()})
    return add_vit(p)


def ensemble(preds):
    """Average several models' per-clip outputs; Viterbi is recomputed on the averaged bin posteriors."""
    e = {k: preds[0][k] for k in ("t", "y", "ok")}
    for h in ("reg", "bin", "fuse", "wave", "fuse3", "reg_cnn", "conf", "waveform", "attn"):
        e[h] = np.mean([p[h] for p in preds], 0)
    e["pbin"] = np.mean([p["pbin"].astype(np.float32) for p in preds], 0).astype(np.float16)
    return add_vit(e)


def predict_video(models, clips):
    """One model -> its 'fuse3' head. Several models -> ensemble + Viterbi (offline).
    Returns (predictions, name of the head to report)."""
    preds = [eval_video(m, clips) for m in models]
    if len(preds) == 1:
        return preds[0], "fuse3"
    return ensemble(preds), "vit"
