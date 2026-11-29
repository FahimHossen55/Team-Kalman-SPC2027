"""SP Cup 2027 FaceVitals, Round 1: heart rate from RGB face video with BlockFormer.

Pipeline: face detection (YuNet) -> eye-aligned ROI + YCrCb skin mask -> 5x5 blocks -> 10 s block maps
          -> BlockFormer (ensemble + Viterbi, offline; or one model) -> HR every 0.5 s.

Baseline (writes Round1_Baseline_None.mat, target_video.mp4, reference_signal.csv, processed_output.csv):
    python process_round1.py --video /data/10-gt/vid.avi --gt /data/10-gt/gtdump.xmp --subject UBFC1_10-gt

Simulated constraint (writes Round1_LowLight_C1.mat and processed_output_LowLight_C1.csv):
    python process_round1.py ... --condition lowlight

Metadata that was not measured stays "not recorded". Pass --lux, --distance-cm, --fitzpatrick, --age only for
values that were really recorded."""
import argparse
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import savemat

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import torch  # noqa: E402

from facevitals import config as C  # noqa: E402
from facevitals import face_worker as fw  # noqa: E402
from facevitals.data import GPUData  # noqa: E402
from facevitals.extraction import CONDITIONS, extract, ffmpeg_exe, get_yunet  # noqa: E402
from facevitals.infer import predict_video  # noqa: E402
from facevitals.metrics import hr_metrics, video_hr  # noqa: E402
from facevitals.model import load_model, n_params  # noqa: E402
from facevitals.signals import ita_of, load_ubfc_gt, load_video  # noqa: E402

NAMES = {"clean": ("Baseline", "None"), "lowlight": ("LowLight", "C1"), "lowlight_dark": ("VeryLowLight", "C1"),
         "vga": ("LowResolutionVGA", "C4"), "qvga": ("LowResolution", "C4"), "lowbw": ("LowBandwidth", "C5"),
         "mask": ("Masked", "C7")}
DESCRIBE = {"clean": "no added degradation",
            "lowlight": "SIMULATED low light: gain 0.17, Poisson shot noise (3 e-/DN), Gaussian read noise (2 DN)",
            "lowlight_dark": "SIMULATED very low light: gain 0.08, Poisson shot noise, Gaussian read noise",
            "vga": "SIMULATED low resolution: long side 640 px", "qvga": "SIMULATED low resolution: long side 320 px",
            "lowbw": "SIMULATED low bandwidth: 640 px, 10 fps, 500 kbps H.264",
            "mask": "SIMULATED mask: colour patch over the lower part of the face box"}


def to_mp4(src, dst):
    """High-bitrate H.264 copy of the recording; the pipeline runs on this file so that all files match."""
    if Path(src).resolve() == Path(dst).resolve():
        return
    if str(src).lower().endswith(".mp4"):
        shutil.copy(src, dst)
        return
    subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", str(src), "-c:v", "libx264", "-preset", "slow", "-b:v", "20M",
                    "-pix_fmt", "yuv420p", "-an", str(dst)], check=True)


def native_long_side(video):
    """Long side of the video as FFmpeg decodes it."""
    r = subprocess.run([ffmpeg_exe(), "-v", "error", "-i", str(video), "-frames:v", "1", "-f", "image2pipe", "-c:v", "bmp", "-"],
                       capture_output=True, check=True).stdout
    return max(int.from_bytes(r[18:22], "little"), abs(int.from_bytes(r[22:26], "little", signed=True)))


def read_frames(video, cache, condition, subject, rot):
    """-> (facial_video H x W x 3 x N uint8 RGB, scale from processing pixels to facial_video pixels).
    Clean: native resolution on the same frame grid as the signals. Constraint: exactly the degraded frames
    the pipeline saw (same noise seed, same mask positions)."""
    params = {**C.FACE_PARAMS, **CONDITIONS[condition]["params"]}
    proc_long = params["LONG_SIDE"]
    if condition == "clean":
        params["LONG_SIDE"] = native_long_side(video)
    fw.P.update(params)
    deg = CONDITIONS[condition]["extras"].get("degrade", {})
    rng = np.random.default_rng(zlib.crc32(f"{subject}__{condition}".encode()))
    lms = np.load(cache, allow_pickle=True)["landmarks"]
    _, gen = fw.open_reader(str(video), "ffmpeg", rot)
    frames = []
    for i, f in enumerate(gen):
        if i >= len(lms):
            break
        if deg.get("gain") is not None:
            f = fw.degrade_frame(f, deg, rng, i)
        if "mask" in deg and np.isfinite(lms[i]).all():
            f = fw.paint_mask(np.array(f), lms[i], {})
        frames.append(f[..., ::-1].copy())
    gen.close()
    if len(frames) != len(lms):
        raise RuntimeError(f"frame count mismatch: {len(frames)} frames, {len(lms)} signal rows")
    size = frames[0].nbytes * len(frames)
    if size >= 2 ** 31:
        raise RuntimeError(f"facial_video would be {size / 1e9:.1f} GB, above the 2 GB MATLAB v5 limit. Use --max-frames.")
    scale = params["LONG_SIDE"] / proc_long if condition == "clean" else 1.0
    return np.stack(frames, axis=3), scale


def roi_geometry(landmarks, scale):
    """Corner coordinates (N,4,2), in facial_video pixels, of the whole ROI and of the nominal forehead / cheek blocks.
    Regions are (first col, last col + 1, first row, last row + 1) of the 5x5 grid; left / right are IMAGE sides."""
    regions = {"roi": (0, 5, 0, 5), "forehead": (1, 4, 0, 1), "image_left_cheek": (0, 2, 2, 3),
               "image_right_cheek": (3, 5, 2, 3)}
    out = {k: np.full((len(landmarks), 4, 2), np.nan) for k in regions}
    for i, lm in enumerate(landmarks):
        if not np.isfinite(lm).all():
            continue
        pl, pr = lm[0:2], lm[2:4]
        c = (pl + pr) / 2
        d = max(float(np.hypot(*(pr - pl))), 8.0)
        a = np.arctan2(pr[1] - pl[1], pr[0] - pl[0])
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        u = -C.ROI_W * d / 2 + np.arange(6) * C.ROI_W * d / 5
        v = -C.ROI_TOP * d + np.arange(6) * (C.ROI_TOP + C.ROI_BOT) * d / 5
        for name, (c0, c1, r0, r1) in regions.items():
            pts = np.array([[u[c0], v[r0]], [u[c1], v[r0]], [u[c1], v[r1]], [u[c0], v[r1]]])
            out[name][i] = (c + pts @ R.T) * scale
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--gt", help="UBFC gtdump.xmp or ground_truth.txt; omit if there is no reference")
    ap.add_argument("--subject", required=True, help="anonymous subject ID")
    ap.add_argument("--dataset", default="UBFC-rPPG Dataset 1")
    ap.add_argument("--condition", default="clean", choices=list(NAMES))
    ap.add_argument("--mode", default="ensemble", choices=["ensemble", "single"])
    ap.add_argument("--weights", default=str(HERE.parent / "weights"))
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--max-frames", type=int)
    ap.add_argument("--lux", default="not recorded")
    ap.add_argument("--distance-cm", default="not recorded")
    ap.add_argument("--fitzpatrick", default="not recorded")
    ap.add_argument("--age", default="not recorded")
    ap.add_argument("--no-frames", action="store_true", help="leave facial_video out (for tests only)")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cond_name, tag = NAMES[a.condition]
    stem = f"Round1_{cond_name}_{tag}"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    target = out / "target_video.mp4"
    to_mp4(a.video, target)

    with tempfile.TemporaryDirectory() as tmp:
        cache, faces = Path(tmp) / "blocks.npz", Path(tmp) / "faces.npy"
        res, used = extract(target, cache, a.subject, a.condition, faces_path=faces, max_frames=a.max_frames, yunet=get_yunet(a.weights))
        print(f"face found in {100 * res['det_rate']:.1f} % of {res['n']} frames")

        src = {"kind": "ubfc", "path": a.gt} if a.gt else None
        v = load_video(cache, src)
        if v is None or v["n"] < C.WIN + 1:
            raise RuntimeError("video shorter than one 10 s clip, or the reference file has no valid HR")

        names = C.ENSEMBLE if a.mode == "ensemble" else C.SINGLE
        models = [load_model(Path(a.weights) / f"{n}.pt", device) for n in names]
        data = GPUData([a.subject], {a.subject: v}, device=device)
        pred, head = predict_video(models, data.eval_windows(0))
        hr = pred[head]
        ok = pred["ok"] if a.gt else np.zeros(len(hr), bool)
        hr_video = video_hr(hr, pred["conf"], ok if ok.any() else None)

        # ---------- CSV files ----------
        table = pd.DataFrame({"time_s": pred["t"], "hr_estimated_bpm": np.round(hr, 2), "confidence": np.round(pred["conf"], 3),
                              "hr_reference_bpm": np.where(ok, np.round(pred["y"], 2), np.nan), "reference_valid": ok.astype(int)})
        suffix = "" if a.condition == "clean" else f"_{cond_name}_{tag}"
        table.to_csv(out / f"processed_output{suffix}.csv", index=False)

        reference = {"source": "no reference recorded"}
        if a.gt:
            t, h, spo2, ppg = load_ubfc_gt(a.gt)
            reference = {"source": f"{a.dataset}: pulse oximeter file supplied with the dataset", "time_s": t, "hr_bpm": h, "ppg": ppg}
            cols = {"time_s": t, "hr_bpm": h, "ppg": ppg}
            if spo2 is not None:
                reference["spo2_percent"], cols["spo2_percent"] = spo2, spo2
            if a.condition == "clean":
                pd.DataFrame(cols).to_csv(out / "reference_signal.csv", index=False)

        # ---------- metrics ----------
        metrics = {"note": "no reference: metrics not computed"}
        if ok.any():
            m = hr_metrics(hr[ok], pred["y"][ok])
            metrics = {"level": "10 s clips every 0.5 s of THIS video only (clips overlap, so they are not independent)",
                       "MAE_bpm": m["MAE"], "RMSE_bpm": m["RMSE"], "pearson_r": m["r"], "bland_altman_bias_bpm": m["bias"],
                       "bland_altman_loa_low_bpm": m["LoA_lo"], "bland_altman_loa_high_bpm": m["LoA_hi"], "n_clips": m["N"],
                       "video_hr_estimated_bpm": hr_video, "video_hr_reference_bpm": float(pred["y"][ok].mean()),
                       "video_abs_error_bpm": abs(hr_video - float(pred["y"][ok].mean()))}

        # ---------- .mat ----------
        cache_data = dict(np.load(cache, allow_pickle=True))      # read fully so the temp file can be deleted
        src_fps = float(cache_data["fps"])
        facial, scale = np.zeros((0, 0, 3, 0), np.uint8), 1.0
        if not a.no_frames:
            facial, scale = read_frames(used, cache, a.condition, a.subject, res["rot"])
        lms = cache_data["landmarks"].astype(np.float64)
        face_crops = np.load(faces)
        roi = {f"{k}_corners_xy": c for k, c in roi_geometry(lms, scale).items()}
        roi.update({"eyes_and_face_box": lms * scale, "face_detected": cache_data["detected"].astype(np.uint8),
                    "skin_mask": np.moveaxis(face_crops[..., 3], 0, 2), "block_skin_pixels": cache_data["mcnt"],
                    "block_valid": ((cache_data["mcnt"] >= C.SKIN_MIN_PIX) & cache_data["detected"][:, None]).astype(np.uint8),
                    "description": "Coordinates are in facial_video pixels. eyes_and_face_box = [eyeL x y, eyeR x y, box x y w h]. "
                                   "skin_mask is 48x48 per frame in the eye-aligned ROI (eyes removed). Blocks are the 5x5 ROI grid, row-major. "
                                   "Forehead and cheek corners are nominal grid regions; the model weights all 25 blocks itself."})

        face_med = np.median(v["face_rgb"][v["detected"]] if v["detected"].any() else v["face_rgb"], 0)
        params = {"subject_id": a.subject, "dataset": a.dataset, "condition": DESCRIBE[a.condition], "constraints_applied": tag,
                  "simulated_constraint": int(a.condition != "clean"),
                  "facial_video_resolution_wh": np.array([facial.shape[1], facial.shape[0]]), "frame_rate_fps": src_fps,
                  "illuminance_lux": a.lux, "camera_subject_distance_cm": a.distance_cm,
                  "fitzpatrick_type": a.fitzpatrick, "age": a.age,
                  "ita_estimate_deg_from_video_pixels": ita_of(face_med)[0],
                  "model": f"BlockFormer {a.mode}: {', '.join(names)}; {sum(n_params(m) for m in models)} parameters",
                  "offline_only": int(a.mode == "ensemble")}

        savemat(out / f"{stem}.mat", {
            "facial_video": facial, "roi_data": roi, "reference_signal": reference,
            "processed_signal": {"time_s": pred["t"], "hr_bpm": hr, "confidence": pred["conf"], "video_hr_bpm": hr_video,
                                 "ppg_waveform_per_clip": pred["waveform"], "block_attention": pred["attn"],
                                 "method": "ensemble + Viterbi (offline)" if head == "vit" else "single model, fuse3 head"},
            "metrics": metrics, "params": params}, do_compression=True, long_field_names=True)

    print(f"HR for the whole video: {hr_video:.1f} bpm")
    for k, val in metrics.items():
        print(f"  {k}: {val}")
    print("written to", out / f"{stem}.mat")


if __name__ == "__main__":
    main()
