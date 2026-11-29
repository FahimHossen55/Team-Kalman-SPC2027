"""Runs the face pipeline (face_worker.py) on a video, one separate process per video."""
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

from .config import FACE_PARAMS, FACE_SZ, YUNET_NAME

PKG = Path(__file__).resolve().parent
WORKER = PKG / "face_worker.py"
YUNET_URLS = [f"https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/{YUNET_NAME}",
              f"https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/{YUNET_NAME}"]

# Constraint conditions applied to the VIDEO PIXELS (same settings as the G3 evaluation)
CONDITIONS = {
    "clean": {"extras": {}, "params": {}},
    "lowlight": {"extras": {"degrade": {"gain": 0.17, "K": 3.0, "read": 2.0}}, "params": {}},
    "lowlight_dark": {"extras": {"degrade": {"gain": 0.08, "K": 3.0, "read": 2.0}}, "params": {}},
    "vga": {"extras": {}, "params": {"LONG_SIDE": 640}},
    "qvga": {"extras": {}, "params": {"LONG_SIDE": 320}},
    "lowbw": {"extras": {}, "params": {"LONG_SIDE": 640, "FPS_TARGET": 10}, "encode": True},
    "mask": {"extras": {"degrade": {"mask": {}}}, "params": {}},
}


def get_yunet(folder=None):
    """Path of the YuNet face detector model; downloaded from the OpenCV model zoo if missing."""
    path = Path(folder or PKG.parent / "weights") / YUNET_NAME
    if path.exists() and path.stat().st_size > 100_000:
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for url in YUNET_URLS:
        try:
            urllib.request.urlretrieve(url, path)
            if path.stat().st_size > 100_000:
                return str(path)
        except Exception as e:
            print("YuNet download failed:", url, "->", e)
    raise RuntimeError(f"Put {YUNET_NAME} into {path.parent} by hand (OpenCV model zoo).")


def run_worker(task, timeout=None):
    r = subprocess.run([sys.executable, str(WORKER), json.dumps(task)], capture_output=True, text=True, timeout=timeout)
    for line in r.stdout.splitlines()[::-1]:
        if line.startswith("RESULT "):
            return True, json.loads(line[7:])
    err = [l.strip() for l in (r.stderr or "").splitlines() if l.strip()][-3:]
    return False, f"exit code {r.returncode}; " + " | ".join(err)


def ffmpeg_exe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def reencode_lowbw(src, dst, secs=None):
    """C5: 640 px long side, 10 fps, 500 kbps H.264."""
    vf = "scale='if(gt(iw,ih),640,-2)':'if(gt(iw,ih),-2,640)',fps=10"
    cut = ["-t", f"{secs:.1f}"] if secs else []
    r = subprocess.run([ffmpeg_exe(), "-y", "-v", "error", *cut, "-i", str(src), "-vf", vf, "-c:v", "libx264", "-b:v", "500k",
                        "-maxrate", "500k", "-bufsize", "1000k", "-preset", "veryfast", "-an", str(dst)],
                       capture_output=True, text=True)
    if r.returncode or not os.path.exists(dst):
        raise RuntimeError("low-bandwidth re-encode failed: " + r.stderr[-300:])


def extract(video, cache_path, subject, condition="clean", faces_path=None, max_frames=None, yunet=None):
    """video -> npz with per-frame, per-block skin statistics (and optionally 48x48 face crops + skin masks).
    `subject` seeds the synthetic noise. Returns (worker result, the video that was actually processed)."""
    cd = CONDITIONS[condition]
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cd.get("encode"):
        enc = cache_path.with_suffix(".lowbw.mp4")
        reencode_lowbw(video, enc, max_frames / 30 if max_frames else None)
        video, max_frames = enc, None
    task = {"stage": "full", "subject": f"{subject}__{condition}", "video": str(video), "cache": str(cache_path),
            "reader": "ffmpeg", "params": {**FACE_PARAMS, **cd["params"]}, "detector": yunet or get_yunet(),
            "safe": False, "max_frames": max_frames, **cd["extras"]}
    if faces_path:
        task["frames_out"], task["face_size"] = str(faces_path), FACE_SZ
    ok, res = run_worker(task)
    if not ok:
        raise RuntimeError(f"face pipeline failed on {video}: {res}")
    return res, str(video)
