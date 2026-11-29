"""Finds the four training datasets under a data root, processes them and makes the subject-grouped split.
No dataset is shipped with this code."""
import glob
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .config import FPS_TARGET, MIN_DET_RATE, MIN_LABEL_OK, WIN
from .extraction import extract, get_yunet
from .signals import ita_of, load_video


def find_ubfc(root):
    found = {}
    for vp in sorted(glob.glob(os.path.join(root, "**", "*.avi"), recursive=True)):
        base, folder = os.path.basename(vp), os.path.dirname(vp)
        if "__" in base:                                # flattened upload: "5-gt__vid.avi"
            subj = base.split("__")[0]
            cands = [os.path.join(folder, f"{subj}__gtdump.xmp"), os.path.join(folder, f"{subj}__ground_truth.txt")]
        else:
            subj = os.path.basename(folder)
            cands = [os.path.join(folder, "gtdump.xmp"), os.path.join(folder, "ground_truth.txt")]
        gt = next((c for c in cands if os.path.exists(c)), None)
        if gt and (subj, gt.endswith(".xmp")) not in found:
            found[(subj, gt.endswith(".xmp"))] = {"subject": subj, "video": vp, "gt": gt}
    return list(found.values())


def find_physdrive(root):
    out = []
    for idx in glob.glob(os.path.join(root, "**", "index.csv"), recursive=True):
        df = pd.read_csv(idx, dtype={"id": str})
        if not {"video_frames", "fps", "subject"} <= set(df.columns):
            continue
        base = os.path.dirname(idx)
        for r in df.itertuples():
            v, l = os.path.join(base, "videos", f"{r.id}.mp4"), os.path.join(base, "labels", f"{r.id}.csv")
            if os.path.exists(v) and os.path.exists(l):
                out.append({"id": r.id, "subject": r.subject, "category": r.category, "video": v, "label": l,
                            "fps": float(r.fps)})
    return out


def find_mmhe(root):
    """-> list of dicts for the hospital phone-video set (needs all_records.csv)."""
    csvs = glob.glob(os.path.join(root, "**", "all_records.csv"), recursive=True)
    if not csvs:
        return []
    rec = pd.read_csv(csvs[0], encoding="utf-8-sig")
    files = {}
    for p in glob.glob(os.path.join(root, "**", "*"), recursive=True):
        if p.lower().endswith((".mov", ".mp4")) and "physdrive" not in p.lower():
            files.setdefault(os.path.basename(p).lower(), p)
    rec = rec[rec["Video File"].notna()].drop_duplicates("Video File", keep="first").reset_index(drop=True)
    rec["path"] = rec["Video File"].str.lower().map(files)
    rec["hr"] = pd.to_numeric(rec["PR"], errors="coerce")
    name = rec["NAME"].fillna("").str.lower().str.replace(r"[^a-z]", "", regex=True)
    sid = rec["ID"].str.extract(r"(S_(?:N|AB)\d+)")[0].fillna(rec["Video File"])
    rec["group"] = np.where(name != "", "MM_" + name, "MM_" + sid)      # grouping key only; never written to disk
    bad = rec["path"].isna() | rec["hr"].isna() | (rec["hr"] < 35) | (rec["hr"] > 200)
    out = []
    for r in rec[~bad].to_dict("records"):
        key = "MMHE_" + re.sub(r"\.(mov|mp4)$", "", os.path.basename(r["path"]), flags=re.I).replace(" ", "")
        out.append({"key": key, "video": r["path"], "group": r["group"], "hr": float(r["hr"])})
    return out


def list_records(root):
    """-> list of {key, dataset, video, group, label} in the order used by the G3 run."""
    rows = []
    for r in find_ubfc(root):
        ds = "UBFC1" if r["gt"].endswith(".xmp") else "UBFC2"
        key = f"{ds}_{r['subject']}"
        rows.append({"key": key, "dataset": ds, "video": r["video"], "group": key, "label": {"kind": "ubfc", "path": r["gt"]}})
    for r in find_physdrive(root):
        key = f"PhysDrive_{r['id']}_{r['category']}"
        rows.append({"key": key, "dataset": "PhysDrive", "video": r["video"], "group": f"PD_{r['subject']}",
                     "label": {"kind": "physdrive", "path": r["label"], "fps": r["fps"]}})
    for r in find_mmhe(root):
        rows.append({"key": r["key"], "dataset": "MMHE", "video": r["video"], "group": r["group"],
                     "label": {"kind": "spot", "hr": r["hr"]}})
    seen, out = set(), []
    for r in rows:
        if r["key"] not in seen:
            seen.add(r["key"])
            out.append(r)
    return out


def label_ok_fraction(v):
    if v["n"] < WIN + 1:
        return 0.0
    cs = np.cumsum(np.r_[0, v["ok"]])
    return float((((cs[WIN:] - cs[:-WIN]) / WIN) >= MIN_LABEL_OK).mean())


def make_split(REC, seed=2026, frac=(0.70, 0.10, 0.20)):
    """UBFC-1: test only. UBFC-2 and MM-HE: by person, 7/1/2. PhysDrive (one person): by recording."""
    rng = np.random.default_rng(seed)
    split = {}
    for ds, d in REC.groupby("dataset"):
        if ds == "UBFC1":
            for k in d.key:
                split[k] = "test"
        elif ds == "PhysDrive":
            order = list(d.sort_values("key").key)
            n = len(order)
            for i, k in enumerate(order):
                split[k] = "train" if i < max(1, n - 2) else ("val" if i == n - 2 else "test")
        else:
            gl = d.groupby("group")["hr_mean"].mean().sort_values().index.tolist()
            pattern = ["train"] * 7 + ["val"] + ["test"] * 2
            gsplit = {}
            for i in range(0, len(gl), 10):
                block = gl[i:i + 10]
                labs = list(rng.permutation(pattern))[:len(block)] if len(block) == 10 else list(
                    rng.choice(["train", "val", "test"], len(block), p=list(frac)))
                for gg, l in zip(block, labs):
                    gsplit[gg] = l
            for k, gg in zip(d.key, d.group):
                split[k] = gsplit[gg]
    return split


def prepare(data_root, cache_dir, workers=4):
    """Run the face pipeline on every video -> (REC table, {key: processed video}, {split: keys})."""
    records = list_records(data_root)
    if not records:
        raise RuntimeError(f"no datasets found under {data_root}")
    cache_dir = Path(cache_dir)
    yunet = get_yunet()

    def one(r):
        npz = cache_dir / f"{r['key']}__clean.npz"
        if not npz.exists():
            try:
                extract(r["video"], npz, r["key"], "clean", yunet=yunet)
            except Exception as e:
                print("skip", r["key"], e)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(one, records))

    rows, vids = [], {}
    for r in records:
        npz = cache_dir / f"{r['key']}__clean.npz"
        if not npz.exists():
            continue
        v = load_video(npz, r["label"], use_ppg=r["dataset"] in ("UBFC2", "PhysDrive"))
        if v is None:
            continue
        fr = v["face_rgb"][v["detected"][:len(v["face_rgb"])]] if v["detected"].any() else v["face_rgb"]
        ok_frac = label_ok_fraction(v)
        if v["detected"].mean() < MIN_DET_RATE or v["n"] < WIN + 1 or ok_frac < 0.2:
            continue
        vids[r["key"]] = v
        rows.append({"key": r["key"], "dataset": r["dataset"], "group": r["group"], "stratum": ita_of(np.median(fr, 0))[1],
                     "hr_mean": float(v["hr"][v["ok"] > 0].mean()), "dur_s": v["n"] / FPS_TARGET})
    REC = pd.DataFrame(rows)
    REC["split"] = REC.key.map(make_split(REC))
    keys = {s: list(REC[REC.split == s].key) for s in ("train", "val", "test")}
    shared = set(REC[REC.split == "train"].group) & set(REC[REC.split == "test"].group)
    leak = [g for g in shared if not str(g).startswith("PD_")]
    assert not leak, f"{len(leak)} people are in both train and test"
    return REC, vids, keys
