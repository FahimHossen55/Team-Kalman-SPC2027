"""Check that this packaged code reproduces the original G3 predictions on the UBFC-1 test videos.

    python tools/verify_parity.py --data /path/to/UBFC1 --export /path/to/eval_export.pkl

eval_export.pkl is in the Output of the G3 run (ts_out/). It is a pickle: load only your own file.
Small differences are expected between GPU (fp16) and CPU, and between OpenCV / FFmpeg versions."""
import argparse
import pickle
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from facevitals import config as C  # noqa: E402
from facevitals.data import GPUData  # noqa: E402
from facevitals.datasets import find_ubfc  # noqa: E402
from facevitals.extraction import extract  # noqa: E402
from facevitals.infer import predict_video  # noqa: E402
from facevitals.model import load_model  # noqa: E402
from facevitals.signals import load_video  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--export", required=True)
    ap.add_argument("--tolerance", type=float, default=0.5, help="allowed mean |difference| in bpm per video")
    a = ap.parse_args()
    export = pickle.load(open(a.export, "rb"))["models"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    systems = {"ENS": [load_model(ROOT / "weights" / f"{n}.pt", device) for n in C.ENSEMBLE],
               "F50": [load_model(ROOT / "weights" / f"{n}.pt", device) for n in C.SINGLE]}
    worst, checked = 0.0, 0
    with tempfile.TemporaryDirectory() as tmp:
        for r in find_ubfc(a.data):
            key = f"UBFC1_{r['subject']}"
            if not r["gt"].endswith(".xmp") or key not in export["ENS"]["test"]:
                continue
            npz = Path(tmp) / f"{key}.npz"
            extract(r["video"], npz, key, "clean")
            v = load_video(npz, {"kind": "ubfc", "path": r["gt"]})
            clips = GPUData([key], {key: v}, device=device).eval_windows(0)
            for tag, models in systems.items():
                pred, head = predict_video(models, clips)
                old = export[tag]["test"][key]
                if len(old["pred"]) != len(pred[head]):
                    raise SystemExit(f"FAIL {key} {tag}: {len(pred[head])} clips, original has {len(old['pred'])}")
                diff = float(np.mean(np.abs(pred[head] - old["pred"])))
                mae_new = float(np.mean(np.abs(pred[head] - pred["y"])[pred["ok"]]))
                mae_old = float(np.mean(np.abs(old["pred"] - old["y"])[old["ok"]]))
                print(f"{key:24s} {tag}: mean |new - original| {diff:.3f} bpm | MAE new {mae_new:.2f}, original {mae_old:.2f}")
                worst, checked = max(worst, diff), checked + 1
    if not checked:
        raise SystemExit("FAIL: no matching UBFC-1 video found")
    print(("PASS" if worst <= a.tolerance else "FAIL") + f": {checked} checks, worst mean difference {worst:.3f} bpm")
    sys.exit(0 if worst <= a.tolerance else 1)


if __name__ == "__main__":
    main()
