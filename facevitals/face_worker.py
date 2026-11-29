"""Per-video face processing (extended): synthetic degradations, mask overlay and Kalman multi-face tracking.
Run as a separate program: python face_worker.py '<json task>'  -> prints 'RESULT <json>'.
Each video runs in its own process, so a crash inside OpenCV/FFmpeg cannot kill the notebook."""
import os, sys, json, time, zlib
from collections import deque
import numpy as np

P = {}   # DET_WIDTH, SMOOTH_N, ROI_W, ROI_TOP, ROI_BOT, N_GRID, DEBUG_FRAME, LONG_SIDE, FPS_TARGET (from the notebook)
_LAST = {}   # eye-aligned ROI (BGR uint8) and skin mask (uint8, 255 = skin) of the most recent extract_blocks_* call


def _cv2():
    import cv2
    cv2.setNumThreads(1)
    return cv2


# ---------------------------------------------------------------- video readers
def _ffexe():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def vf_chain(rot):
    """FFmpeg filter chain: optional manual rotation, downscale to LONG_SIDE, constant FPS_TARGET frame rate.
    (FFmpeg already applies the rotation flag stored by phones; `rot` is only a fallback.)"""
    c = []
    if rot == 1: c.append("transpose=1")
    elif rot == 2: c.append("transpose=2")
    elif rot == 3: c.append("hflip,vflip")
    c.append("scale='if(gt(iw,ih),%d,-2)':'if(gt(iw,ih),-2,%d)'" % (P["LONG_SIDE"], P["LONG_SIDE"]))
    c.append("fps=%d" % P["FPS_TARGET"])
    return ",".join(c)


def open_reader(path, reader="ffmpeg", rot=0):
    """-> (fps, generator of BGR uint8 frames, already rotated, downscaled and re-timed)."""
    import subprocess
    ff, vf = _ffexe(), vf_chain(rot)
    head = subprocess.run([ff, "-v", "error", "-i", path, "-map", "0:v:0", "-vf", vf, "-frames:v", "1",
                           "-f", "image2pipe", "-c:v", "bmp", "-"], capture_output=True).stdout
    if len(head) < 30:
        raise IOError("FFmpeg cannot decode " + path)
    w, h = int.from_bytes(head[18:22], "little"), abs(int.from_bytes(head[22:26], "little", signed=True))
    proc = subprocess.Popen([ff, "-v", "error", "-threads", "2", "-i", path, "-map", "0:v:0", "-vf", vf,
                             "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    nbytes = w * h * 3

    def gen():
        try:
            while True:
                b = proc.stdout.read(nbytes)
                if len(b) < nbytes:
                    break
                yield np.frombuffer(b, np.uint8).reshape(h, w, 3)
        finally:
            proc.kill()
            proc.wait()
    return float(P["FPS_TARGET"]), gen()


# ---------------------------------------------------------------- face detection + smoothing
class FaceTracker:
    """Smoothed (left_eye, right_eye, box) in full-frame pixels."""
    def __init__(self, frame_w, frame_h, yunet_path, safe):
        cv2 = _cv2()
        self.cv2, self.safe = cv2, safe
        self.scale = P["DET_WIDTH"] / frame_w if frame_w > P["DET_WIDTH"] else 1.0
        self.size = (int(round(frame_w * self.scale)), int(round(frame_h * self.scale)))
        # nearest-neighbour index maps for the numpy resize used in safe mode
        self.ri = np.minimum((np.arange(self.size[1]) / self.scale).astype(int), frame_h - 1)
        self.ci = np.minimum((np.arange(self.size[0]) / self.scale).astype(int), frame_w - 1)
        if yunet_path:
            self.det = cv2.FaceDetectorYN.create(yunet_path, "", self.size, 0.6, 0.3, 5000)
            self.kind = "yunet"
        else:
            if not hasattr(cv2, "CascadeClassifier"):
                raise RuntimeError("This OpenCV build has no Haar cascade.")
            self.det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            self.kind = "haar"
        self.hist = deque(maxlen=P["SMOOTH_N"])

    def _small(self, frame):
        if self.scale == 1.0:
            small = np.ascontiguousarray(frame)
        elif self.safe:
            small = np.ascontiguousarray(frame[self.ri][:, self.ci])
        else:
            small = self.cv2.resize(frame, self.size, interpolation=self.cv2.INTER_AREA)
        # low-light helper for the DETECTOR ONLY (like a phone's auto-exposure): stretch a dark frame to a normal brightness and
        # smooth the sensor noise. The ROI pixels used for the pulse signal are never touched.
        if P.get("AGC", 1) and small.mean() < 70:
            g = min(110.0 / max(float(small.mean()), 1.0), 20.0)
            small = np.clip(small.astype(np.float32) * g, 0, 255).astype(np.uint8)
            if not self.safe:
                small = self.cv2.GaussianBlur(small, (5, 5), 0)
        return small

    def detect(self, frame):
        small, s = self._small(frame), self.scale
        if self.kind == "yunet":
            _, faces = self.det.detect(small)
            if faces is None or len(faces) == 0:
                return None
            f = faces[np.argmax(faces[:, 2] * faces[:, 3] * faces[:, -1])] / s
            pl, pr = f[4:6], f[6:8]
            if pl[0] > pr[0]:
                pl, pr = pr, pl
            return np.r_[pl, pr, f[:4]]
        gray = (small @ np.array([0.114, 0.587, 0.299])).astype(np.uint8)
        faces = self.det.detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
        if len(faces) == 0:
            return None
        x, y, w, h = faces[np.argmax(faces[:, 2] * faces[:, 3])] / s
        return np.array([x + 0.3 * w, y + 0.38 * h, x + 0.7 * w, y + 0.38 * h, x, y, w, h])

    def detect_all(self, frame):
        """All faces in the frame as (n, 9) rows: left-eye xy, right-eye xy, box xywh, score (full-frame pixels)."""
        small, s = self._small(frame), self.scale
        out = []
        if self.kind == "yunet":
            _, faces = self.det.detect(small)
            for f in ([] if faces is None else faces):
                f = f / s
                pl, pr = f[4:6], f[6:8]
                if pl[0] > pr[0]:
                    pl, pr = pr, pl
                out.append(np.r_[pl, pr, f[:4], f[-1] * s])
        else:
            gray = (small @ np.array([0.114, 0.587, 0.299])).astype(np.uint8)
            for (x, y, w, h) in self.det.detectMultiScale(gray, 1.1, 5, minSize=(40, 40)):
                x, y, w, h = np.array([x, y, w, h]) / s
                out.append(np.array([x + 0.3 * w, y + 0.38 * h, x + 0.7 * w, y + 0.38 * h, x, y, w, h, 1.0]))
        return np.array(out) if out else np.zeros((0, 9))

    def __call__(self, frame):
        r = self.detect(frame)
        if r is not None:
            self.hist.append(r)
        if not self.hist:
            return None, False
        return np.mean(self.hist, axis=0), r is not None


# ---------------------------------------------------------------- multi-face target tracking (Kalman + Hungarian)
class _KF:
    """Constant-velocity Kalman filter on a face-box centre (state cx, cy, vx, vy)."""
    def __init__(self, c):
        self.x = np.array([c[0], c[1], 0.0, 0.0])
        self.Pm = np.diag([25.0, 25.0, 100.0, 100.0])
        self.F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        self.Q = np.diag([1.0, 1.0, 4.0, 4.0])
        self.R = np.diag([9.0, 9.0])

    def predict(self):
        self.x = self.F @ self.x
        self.Pm = self.F @ self.Pm @ self.F.T + self.Q
        return self.x[:2].copy()

    def update(self, z):
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        S = H @ self.Pm @ H.T + self.R
        K = self.Pm @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.asarray(z, float) - H @ self.x)
        self.Pm = (np.eye(4) - K @ H) @ self.Pm


class TargetTracker(FaceTracker):
    """Follows ONE designated face and ignores bystanders.
    Every detected face gets a Kalman track; detections are assigned to tracks with the Hungarian algorithm
    (scipy linear_sum_assignment, the same idea as MATLAB assignDetectionsToTracks). The target track is chosen on
    the first frame with a face ('left' / 'right' / 'largest') and the identity never switches afterwards."""
    def __init__(self, frame_w, frame_h, yunet_path, safe, side="left", max_miss=20):
        super().__init__(frame_w, frame_h, yunet_path, safe)
        self.side, self.max_miss = side, max_miss
        self.tracks, self.next_id, self.target_id = [], 0, None
        self.last_dets = np.zeros((0, 9))

    def _new_track(self, d):
        c = np.array([d[4] + d[6] / 2, d[5] + d[7] / 2])
        self.tracks.append({"id": self.next_id, "kf": _KF(c), "miss": 0, "det": d, "hits": 1})
        self.next_id += 1

    def __call__(self, frame):
        from scipy.optimize import linear_sum_assignment
        dets = self.detect_all(frame)
        self.last_dets = dets
        preds = [t["kf"].predict() for t in self.tracks]
        matched_t, matched_d = set(), set()
        if len(self.tracks) and len(dets):
            cen = np.stack([dets[:, 4] + dets[:, 6] / 2, dets[:, 5] + dets[:, 7] / 2], 1)
            cost = np.linalg.norm(np.array(preds)[:, None, :] - cen[None], axis=2)
            ri, ci = linear_sum_assignment(cost)
            for r, c in zip(ri, ci):
                gate = 1.5 * max(self.tracks[r]["det"][6], 20.0)          # association gate: 1.5 face widths
                if cost[r, c] <= gate:
                    t = self.tracks[r]
                    t["kf"].update(cen[c])
                    t["det"], t["miss"], t["hits"] = dets[c], 0, t["hits"] + 1
                    matched_t.add(r)
                    matched_d.add(c)
        for r, t in enumerate(self.tracks):
            if r not in matched_t:
                t["miss"] += 1
        for c in range(len(dets)):
            if c not in matched_d:
                self._new_track(dets[c])
        self.tracks = [t for t in self.tracks if t["miss"] <= self.max_miss]
        if self.target_id is None and len(self.tracks):
            vis = [t for t in self.tracks if t["miss"] == 0]
            if self.side == "left":
                pick = min(vis, key=lambda t: t["det"][4] + t["det"][6] / 2)
            elif self.side == "right":
                pick = max(vis, key=lambda t: t["det"][4] + t["det"][6] / 2)
            else:
                pick = max(vis, key=lambda t: t["det"][6] * t["det"][7])
            self.target_id = pick["id"]
        tgt = next((t for t in self.tracks if t["id"] == self.target_id), None)
        got = tgt is not None and tgt["miss"] == 0
        if got:
            self.hist.append(tgt["det"][:8])
        if not self.hist:
            return None, False
        return np.mean(self.hist, axis=0), got


# ---------------------------------------------------------------- synthetic degradations (applied to full frames)
def degrade_frame(frame, spec, rng, t=0):
    """frame uint8 BGR. spec keys: gain (0-1, light level vs a well-lit baseline), K (electrons per DN), read (DN),
    wrinkle (amplitude of a motion-modulated edge texture, DN). Poisson shot noise + Gaussian read noise after a
    multiplicative gain, as in the SP Cup document (im2double * gain, imnoise 'poisson', imnoise 'gaussian')."""
    if not spec:
        return frame
    f = frame.astype(np.float32)
    amp = spec.get("wrinkle", 0.0)
    if amp:
        g = f.mean(2)
        edge = np.abs(4 * g - np.roll(g, 1, 0) - np.roll(g, -1, 0) - np.roll(g, 1, 1) - np.roll(g, -1, 1))
        mod = 0.5 + 0.5 * np.sin(2 * np.pi * spec.get("wrinkle_hz", 0.35) * t / 30.0)       # slow head-motion modulation
        f = f - amp * mod * edge[..., None] / 4.0
    gain = spec.get("gain")
    if gain is not None and gain < 1.0:
        K = float(spec.get("K", 3.0))
        f = rng.poisson(np.maximum(f * gain * K, 0)).astype(np.float32) / K
        f = f + rng.normal(0.0, float(spec.get("read", 2.0)), f.shape).astype(np.float32)
    return np.clip(np.rint(f), 0, 255).astype(np.uint8)


def paint_mask(frame, lm, spec):
    """Synthetic surgical mask over the lower face (insertShape in the SP Cup document): covers the part of the
    face box below ~52% of its height (nose tip, mouth, chin), i.e. about 45% of the face."""
    x, y, w, h = lm[4:8]
    x0, x1 = int(max(x - 0.03 * w, 0)), int(min(x + 1.03 * w, frame.shape[1]))
    y0, y1 = int(max(y + spec.get("top", 0.52) * h, 0)), int(min(y + 1.05 * h, frame.shape[0]))
    if x1 > x0 and y1 > y0:
        col = np.array(spec.get("color_bgr", (215, 190, 150)), np.float32)
        patch = col + np.random.default_rng(int(x0 + y0)).normal(0, 3, (y1 - y0, x1 - x0, 3))
        frame[y0:y1, x0:x1] = np.clip(patch, 0, 255).astype(np.uint8)
    return frame


# ---------------------------------------------------------------- ROI, skin mask, 5x5 block statistics
def _geometry(lm):
    pl, pr = lm[0:2], lm[2:4]
    c = (pl + pr) / 2.0
    dx, dy = pr - pl
    d = max(float(np.hypot(dx, dy)), 8.0)
    return c, d, float(np.degrees(np.arctan2(dy, dx)))


def _block_stats(rgb, m, y_chan):
    """rgb float32 (H,W,3), m float32 skin mask (H,W), y_chan luminance."""
    H, W = m.shape
    n = P["N_GRID"]
    re_ = np.linspace(0, H, n + 1).astype(int)
    ce_ = np.linspace(0, W, n + 1).astype(int)
    bsum = lambda a: np.add.reduceat(np.add.reduceat(a, re_[:-1], axis=0), ce_[:-1], axis=1)
    msum = bsum(rgb * m[..., None]).reshape(-1, 3)
    mcnt = bsum(m).reshape(-1)
    area = np.outer(np.diff(re_), np.diff(ce_)).reshape(-1, 1)
    umean = bsum(rgb).reshape(-1, 3) / area
    tot = m.sum()
    face_rgb = (rgb * m[..., None]).sum((0, 1)) / tot if tot > 0 else np.full(3, np.nan, np.float32)
    bright = float(y_chan[m > 0].mean()) if tot > 0 else np.nan
    return msum, mcnt, umean, face_rgb, bright, float(tot / (W * H))


def extract_blocks_cv2(frame, lm, debug=False):
    """Paper-style: rotate so the eyes are level, crop ROI without resizing, YCrCb skin mask."""
    cv2 = _cv2()
    c, d, ang = _geometry(lm)
    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, 1.0)
    W, H = int(round(P["ROI_W"] * d)), int(round((P["ROI_TOP"] + P["ROI_BOT"]) * d))
    x0, y0 = c[0] - P["ROI_W"] * d / 2.0, c[1] - P["ROI_TOP"] * d
    M[0, 2] -= x0
    M[1, 2] -= y0
    roi = cv2.warpAffine(np.ascontiguousarray(frame), M, (W, H), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    ycc = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycc, (20, 133, 77), (255, 173, 127))
    ex, ey, r = P["ROI_W"] * d / 2.0, P["ROI_TOP"] * d, max(int(0.3 * d), 1)
    for cx in (ex - d / 2.0, ex + d / 2.0):
        cv2.ellipse(mask, (int(cx), int(ey)), (r, max(int(0.6 * r), 1)), 0, 0, 360, 0, -1)
    _LAST["roi"], _LAST["mask"] = roi, mask
    rgb = roi[..., ::-1].astype(np.float32)
    out = _block_stats(rgb, (mask > 0).astype(np.float32), ycc[..., 0])
    if debug:
        return out, {"roi": rgb.astype(np.uint8), "mask": mask, "M": M, "d": d, "angle": ang}
    return out


def extract_blocks_np(frame, lm, debug=False):
    """Safe mode: same ROI and skin rule in pure NumPy (no rotation, no OpenCV calls)."""
    c, d, _ = _geometry(lm)
    W, H = int(round(P["ROI_W"] * d)), int(round((P["ROI_TOP"] + P["ROI_BOT"]) * d))
    x0, y0 = int(round(c[0] - P["ROI_W"] * d / 2.0)), int(round(c[1] - P["ROI_TOP"] * d))
    fh, fw = frame.shape[:2]
    roi = np.zeros((H, W, 3), np.uint8)
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + W, fw), min(y0 + H, fh)
    if xb > xa and yb > ya:
        roi[ya - y0:yb - y0, xa - x0:xb - x0] = frame[ya:yb, xa:xb]
    rgb = roi[..., ::-1].astype(np.float32)
    R, G, B = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cr, Cb = (R - Y) * 0.713 + 128, (B - Y) * 0.564 + 128
    mask = (Y >= 20) & (Cr >= 133) & (Cr <= 173) & (Cb >= 77) & (Cb <= 127)
    yy, xx = np.mgrid[0:H, 0:W]
    ex, ey, r = P["ROI_W"] * d / 2.0, P["ROI_TOP"] * d, max(0.3 * d, 1.0)
    for cx in (ex - d / 2.0, ex + d / 2.0):
        mask &= ((xx - cx) / r) ** 2 + ((yy - ey) / (0.6 * r)) ** 2 > 1
    _LAST["roi"], _LAST["mask"] = roi, mask.astype(np.uint8) * 255
    out = _block_stats(rgb, mask.astype(np.float32), Y)
    if debug:
        return out, {"roi": rgb.astype(np.uint8), "mask": mask.astype(np.uint8) * 255, "M": None, "d": d, "angle": 0.0}
    return out


# ---------------------------------------------------------------- one video
def pick_rotation(task, probe_frame=45):
    """0 unless no face is found upright but one is found after a manual rotation."""
    for rot in (0, 1, 2, 3):
        try:
            _, frames = open_reader(task["video"], task["reader"], rot)
            fr = None
            for k, f in enumerate(frames):
                if k >= probe_frame:
                    fr = f
                    break
            frames.close()
            if fr is None:
                continue
            tr = FaceTracker(fr.shape[1], fr.shape[0], task["detector"], task["safe"])
            if tr.detect(fr) is not None:
                return rot
        except Exception:
            continue
    return 0


def process_video(task):
    t0 = time.time()
    rot = pick_rotation(task) if task.get("stage") == "full" and task.get("max_frames") is None else 0
    fps, frames = open_reader(task["video"], task["reader"], rot)
    extract = extract_blocks_np if task["safe"] else extract_blocks_cv2
    max_frames = task.get("max_frames")
    n = P["N_GRID"] ** 2
    MS, MC, UM, FR, BR, SF, DET, LM = [], [], [], [], [], [], [], []
    FACES = []                                       # per frame: (S, S, 4) uint8 = RGB of the eye-aligned ROI + skin mask (eyes cut out)
    S_ = int(task.get("face_size", 48)) if task.get("frames_out") else 0
    dbg, tracker, i = {}, None, 0
    deg = task.get("degrade") or {}
    rng = np.random.default_rng(zlib.crc32(str(task.get("subject", "x")).encode()))
    for frame in frames:
        if max_frames is not None and i >= max_frames:
            break
        if tracker is None:
            if task.get("track") == "kalman":
                tracker = TargetTracker(frame.shape[1], frame.shape[0], task["detector"], task["safe"], task.get("target_side", "left"))
            else:
                tracker = FaceTracker(frame.shape[1], frame.shape[0], task["detector"], task["safe"])
        if deg.get("gain") is not None or deg.get("wrinkle"):
            frame = degrade_frame(frame, deg, rng, i)
        lm, detected = tracker(frame)
        if deg.get("mask") and lm is not None:
            frame = paint_mask(np.ascontiguousarray(frame), lm, deg["mask"] if isinstance(deg["mask"], dict) else {})
        DET.append(detected)
        if lm is None:
            MS.append(np.full((n, 3), np.nan, np.float32)); MC.append(np.zeros(n, np.float32))
            UM.append(np.full((n, 3), np.nan, np.float32)); FR.append(np.full(3, np.nan, np.float32))
            BR.append(np.nan); SF.append(np.nan); LM.append(np.full(8, np.nan))
            if S_:
                FACES.append(np.zeros((S_, S_, 4), np.uint8))
        else:
            want_dbg = (i == P["DEBUG_FRAME"]) or (i < P["DEBUG_FRAME"] and not dbg)
            res = extract(frame, lm, debug=want_dbg)
            if want_dbg:
                res, info = res
                dbg = {"frame": frame[..., ::-1].copy(), "lm": lm, "idx": i, **info}
            ms, mc, um, fr, br, sf = res
            MS.append(ms); MC.append(mc); UM.append(um); FR.append(fr); BR.append(br); SF.append(sf); LM.append(lm)
            if S_:
                cv2 = _cv2()
                rgb_s = cv2.resize(_LAST["roi"][..., ::-1], (S_, S_), interpolation=cv2.INTER_AREA)
                msk_s = cv2.resize(_LAST["mask"], (S_, S_), interpolation=cv2.INTER_NEAREST)
                FACES.append(np.concatenate([rgb_s, msk_s[..., None]], -1).astype(np.uint8))
            if task.get("no_dbg"):
                dbg = {}                                  # hospital videos: never keep a full frame with a face
        i += 1
    result = {"subject": task.get("subject", "?"), "n": i, "fps": fps,
              "det_rate": float(np.mean(DET)) if DET else 0.0, "sec": time.time() - t0,
              "detector": tracker.kind if tracker else None, "rot": rot}
    fo = task.get("frames_out")
    if fo and i > 0 and FACES:
        tmpf = fo + ".tmp.npy"
        np.save(tmpf, np.stack(FACES))
        for _try in range(8):
            try:
                os.replace(tmpf, fo)
                break
            except PermissionError:
                time.sleep(0.5)
    cache = task.get("cache")
    if cache and i > 0:
        tmp = cache + ".tmp.npz"
        np.savez_compressed(tmp, msum=np.array(MS, np.float32), mcnt=np.array(MC, np.float32),
                            umean=np.array(UM, np.float32), face_rgb=np.array(FR, np.float32),
                            bright=np.array(BR, np.float32), skin_frac=np.array(SF, np.float32),
                            detected=np.array(DET), landmarks=np.array(LM, np.float32), fps=fps,
                            dbg_frame=dbg.get("frame"), dbg_roi=dbg.get("roi"), dbg_mask=dbg.get("mask"),
                            dbg_lm=dbg.get("lm"), dbg_M=dbg.get("M"), dbg_d=dbg.get("d"),
                            dbg_angle=dbg.get("angle"), dbg_idx=dbg.get("idx"), detector=result["detector"],
                            safe_mode=task["safe"], reader=task["reader"])
        for _try in range(8):                       # Windows virus scanners can hold the new file for a moment
            try:
                os.replace(tmp, cache)
                break
            except PermissionError:
                time.sleep(0.5)
    return result


def read_test(task):
    t0 = time.time()
    fps, frames = open_reader(task["video"], task["reader"])
    n, shape, mean = 0, None, 0.0
    for fr in frames:
        if n >= task.get("max_frames", 90):
            break
        n, shape, mean = n + 1, fr.shape, mean + float(fr.mean())
    return {"n": n, "fps": fps, "w": shape[1] if shape else 0, "h": shape[0] if shape else 0,
            "mean": mean / max(n, 1), "sec": time.time() - t0}


if __name__ == "__main__":
    task = json.loads(sys.argv[1])
    P.update(task.get("params", {}))
    res = read_test(task) if task["stage"] == "read" else process_video(task)
    print("RESULT " + json.dumps(res), flush=True)
