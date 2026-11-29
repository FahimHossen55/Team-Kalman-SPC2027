"""Train the BlockFormer ensemble members (G3 rungs F25 and F50, seeds 42-44). Use a GPU.

    python train.py --data /path/to/datasets --out runs

Training uses CLEAN training videos with random signal-level degradations."""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from facevitals import config as C
from facevitals.data import GPUData
from facevitals.datasets import prepare
from facevitals.infer import ensemble, eval_video, predict_clips
from facevitals.maps import bin_centres, draw_spec_narrow, draw_spec_wide, soft_label, to_maps
from facevitals.metrics import hr_metrics
from facevitals.model import BlockFormer, n_params

RUNGS = {"F25": 0.25, "F50": 0.50}
HEADS = ["reg", "bin", "fuse", "wave", "fuse3"]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def gt_loss(out, y, okc):
    """HR L1 on both heads + cross-entropy on the HR bins; also returns the smoothness term."""
    m = okc.float()
    loss = (out["reg_cnn"] - y).abs() + (out["reg_seq"] - y).abs()
    soft = soft_label(y.clamp(C.BIN_LO, C.BIN_HI))
    ce = lambda lg: -(soft * F.log_softmax(lg, -1)).sum(-1)
    loss = loss + C.W_BIN * (ce(out["bin_seq"]) + 0.5 * ce(out["bin_cnn"]))
    loss = (loss * m).sum(1) / m.sum(1).clamp(min=1)
    smooth = (out["reg_seq"] - out["reg_seq"].mean(1, keepdim=True)).abs().mean(1)
    return loss, smooth


def high_pass(w, k=45):
    sh = w.shape
    z = w.reshape(-1, 1, sh[-1])
    return (z - F.avg_pool1d(F.pad(z, (k // 2, k // 2), mode="replicate"), k, 1)).reshape(sh)


def wave_losses(out, y, okc, ppg, pok):
    """negative Pearson (lag within +-0.4 s) where a PPG label exists, and the share of waveform power near the HR."""
    norm = lambda a: (a - a.mean(-1, keepdim=True)) / (a.std(-1, keepdim=True) + 1e-6)
    w, p = norm(high_pass(out["wave"].float())), norm(high_pass(ppg.float()))
    cs = torch.stack([(w * torch.roll(p, s, -1)).mean(-1) for s in range(-12, 13, 3)], 0).amax(0)
    l_p = ((1 - cs) * pok.float()).sum(1) / pok.float().sum(1).clamp(min=1)
    pw = F.softmax(out["wave_logits"].float(), -1)
    near = ((bin_centres(y.device).view(1, 1, -1) - y.unsqueeze(-1)).abs() <= 6.0).float()
    mass = (pw * near).sum(-1).clamp(min=1e-4)
    l_c = (-(torch.log(mass)) * okc.float()).sum(1) / okc.float().sum(1).clamp(min=1)
    return l_p, l_c


def mae(preds, head):
    y = np.concatenate([e["y"][e["ok"]] for e in preds])
    p = np.concatenate([e[head][e["ok"]] for e in preds])
    return hr_metrics(p, y)["MAE"]


def validate(model, val_clips):
    """val_clips: {'clean': [...], 'mix': [...]} -> {name: list of predictions}."""
    out = {}
    for name, clips in val_clips.items():
        out[name] = []
        for c in clips:
            p = predict_clips(model, c["x"], c["vw"])
            p.update({"y": c["y"].cpu().numpy(), "ok": c["ok"].cpu().numpy()})
            out[name].append(p)
    return out


def train_one(tag, seed, TR, val_clips, device, out_dir, epochs=C.EPOCHS):
    seed_all(seed)
    ys = TR.hr[TR.ok > 0]
    model = BlockFormer(float(ys.mean()), max(float(ys.std()), 5.0)).to(device)
    use_amp = device.type == "cuda"
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * C.ITERS_PER_EPOCH)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    spec_fn = lambda B: draw_spec_wide(B, device, RUNGS[tag])
    best, t0 = {"score": 1e9, "epoch": 0, "state": None}, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        total = 0.0
        for it in range(C.ITERS_PER_EPOCH):
            w = TR.sample(C.BATCH_SEQ, C.SEQ_LEN, spec_fn)
            x, ex = to_maps(w["rgb_d"], w["valid_d"], True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x, ex["vw"])
            out = {k: v.float() for k, v in out.items()}
            lam = C.LAMBDA_SMOOTH * min(1.0, (ep - 1 + it / C.ITERS_PER_EPOCH) / max(C.SMOOTH_WARMUP * epochs, 1e-9))
            g, s = gt_loss(out, w["y"], w["ok"])
            l_p, l_c = wave_losses(out, w["y"], w["ok"], w["ppg"], w["pok"])
            loss = (C.W_GT * (g + lam * s) + C.W_WAVE * l_p + C.W_CONC * l_c).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), C.GRAD_CLIP)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item()
        pv = validate(model, val_clips)
        score = 0.5 * (mae(pv["clean"], "fuse3") + mae(pv["mix"], "fuse3"))       # best epoch: validation only
        if score < best["score"]:
            best = {"score": score, "epoch": ep, "state": {k: v.detach().clone() for k, v in model.state_dict().items()}}
        if ep == 1 or ep % 5 == 0 or ep == epochs:
            print(f"[{tag} s{seed}] epoch {ep:2d} loss {total / C.ITERS_PER_EPOCH:.2f} val {score:.2f} "
                  f"best {best['epoch']} ({time.time() - t0:.0f}s)", flush=True)
    model.load_state_dict(best["state"])
    pv = validate(model, val_clips)
    per_head = {h: 0.5 * (mae(pv["clean"], h) + mae(pv["mix"], h)) for h in HEADS}
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out_dir / f"{tag}_s{seed}.pt")
    return model.eval(), {"best_epoch": best["epoch"], "final_head": min(per_head, key=per_head.get),
                          "val_score": min(per_head.values()), "params": n_params(model)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder holding the datasets")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    REC, vids, keys = prepare(args.data, out / "cache", args.workers)
    print({k: len(v) for k, v in keys.items()})
    TR, VA, TE = (GPUData(keys[s], vids, REC, device) for s in ("train", "val", "test"))

    val_clips = {"clean": [VA.eval_windows(i) for i in range(len(VA.keys))],
                 "mix": [VA.eval_windows(i, "mix") for i in range(len(VA.keys))]}
    for clips in val_clips.values():
        for c in clips:
            c["x"] = c["x"].half()

    info, models = {}, []
    for tag in RUNGS:
        for seed in C.SEEDS:
            model, info[f"{tag}_s{seed}"] = train_one(tag, seed, TR, val_clips, device, out)
            models.append(model)

    # test: ensemble + Viterbi over the six models
    ys, ps = [], []
    for i in range(len(TE.keys)):
        clips = TE.eval_windows(i)
        e = ensemble([eval_video(m, clips) for m in models])
        ys.append(e["y"][e["ok"]])
        ps.append(e["vit"][e["ok"]])
    info["ensemble_test"] = hr_metrics(np.concatenate(ps), np.concatenate(ys))
    (out / "training_summary.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info["ensemble_test"], indent=2))


if __name__ == "__main__":
    main()
