"""Builds Train_4D_ST_HKA_Real_Dataset.ipynb (v3.4: 5-Class + 2023 Baselines + Tier-2 Reviewer Audit Suite)."""
import json
from pathlib import Path

HERE = Path(__file__).parent
LIB = (HERE / "fourd_sthka.py").read_text(encoding="utf-8")


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


cells = [
    md(r"""
# 4D-ST-HKA v3.3: Primary 5-Class Benchmark + Modern 2023 Baselines (`HD-GCN [24]` & `SKP [27]`, Google Colab)

**Paper:** *Four-Dimensional Spatio-Temporal Hierarchical Keypoint Aggregation for Single-Person Martial Arts Action Recognition* (Tandri Wibowo, Setiawan Joddy, Devi Fitrianah, Binus University)

This notebook automatically **reuses all 8 already-trained `v3.2` checkpoints** in `OUT_DIR/eval_5cls/runs/` (zero video downloads, zero MediaPipe re-extraction, zero retraining of `B_img2D_flat`, `A0`–`A5`, or `B_STGCN_3D`) and trains ONLY the two newly added 2023 3D skeleton SOTA baselines on the **exact same 5-fold `StratifiedGroupKFold` (`N = 759`, `seed = 0`) splits** (~2–4 min total on Colab T4 GPU!):
1. **`B_HDGCN_3D` (HD-GCN, Lee et al., ICCV 2023 `[24]`):** Center-of-mass hierarchically decomposed 3-subset graph + adaptive attention-weighted edges + multi-scale temporal convolution.
2. **`B_SKP_3D` (SKP, Hachiuma et al., CVPR 2023 `[27]`):** PointNet-style unordered 3D keypoint point-cloud encoder with semantic joint embeddings, local-to-global frame refinement, and structured max+avg pooling.
3. **Optional 6-Class Toggle (`RUN_6CLS = False`):** Set `RUN_6CLS = True` only if you also want to add `B_HDGCN_3D` and `B_SKP_3D` to the archived 6-class split; by default it skips 6-class training for a 2-minute turnaround and exports `results_5cls.json` + all refreshed figures inside `4D_ST_HKA_results.zip`.
"""),
    md("## 0. Setup"),
    code(r"""
!nvidia-smi -L || echo "No GPU found: Runtime > Change runtime type > T4 GPU"
!pip -q install mediapipe yt-dlp
!apt-get -qq install -y unrar > /dev/null
from google.colab import drive
drive.mount('/content/drive')
"""),
    code(r"""
import os

DRIVE_ROOT = "/content/drive/MyDrive/4D_ST_HKA"
DATA_ROOT = f"{DRIVE_ROOT}/videos"        # one sub-folder per class
CACHE_DIR = f"{DRIVE_ROOT}/pose_cache"    # per-clip MediaPipe output (REUSED instantly!)
OUT_DIR = f"{DRIVE_ROOT}/experiment"      # checkpoints, predictions, results
OUT_5CLS = f"{OUT_DIR}/eval_5cls"
OUT_6CLS = f"{OUT_DIR}/eval_6cls"

CLASSES_6 = ["PunchingBag", "SpeedBag", "TaiChi", "HighKick", "SideKick", "Capoeira"]
CLASSES_5 = ["PunchingBag", "SpeedBag", "TaiChi", "Kicking", "Capoeira"]
MAP_6_TO_5 = [0, 1, 2, 3, 3, 4]  # merges HighKick (3) + SideKick (4) -> Kicking (3)

# Data sources (automatically skipped when Drive videos already exist)
USE_UCF101 = True
UCF101_MAP = {"PunchingBag": ["BoxingPunchingBag"], "SpeedBag": ["BoxingSpeedBag"], "TaiChi": ["TaiChi"]}
USE_KINETICS = True
KINETICS_MAP = {
    "HighKick": ["high kick"],
    "SideKick": ["side kick"],
    "Capoeira": ["capoeira"],
    "PunchingBag": ["punching bag"],
    "TaiChi": ["tai chi"],
}
KINETICS_TARGET = {"HighKick": 250, "SideKick": 250, "Capoeira": 310, "PunchingBag": 240, "TaiChi": 150}
YTDLP_COOKIES = None

# Pose extraction & QC
POSE_MODEL = "full"
TEMPORAL_MODE = "uniform"
QC_MIN_DETECT = 0.5
QC_MAX_MULTI = 0.2
QC_MIN_LEG_VIS = 0.0

# Evaluation protocol (100% leak-free 5-fold StratifiedGroupKFold)
PROTOCOL = "kfold"
N_FOLDS = 5
SEEDS = [0]
EPOCHS, BATCH, LR, PATIENCE, AUGMENT = 120, 16, 1.5e-3, 25, True
RUN_6CLS = False  # Primary paper uses the 5-class benchmark; set True only if you also want 6-class updated
RUN_VARIANTS = [
    "B_img2D_flat",
    "A0_2D_flat",
    "A1_3D_flat",
    "A2_3D_P5",
    "A3_3D_P5_VG",
    "A4_4D_STHKA_full",
    "A5_4D_STHKA_MS",
    "B_STGCN_3D",
    "B_HDGCN_3D",
    "B_SKP_3D",
]

for d in (DATA_ROOT, CACHE_DIR, OUT_DIR, OUT_5CLS, OUT_6CLS, f"{OUT_5CLS}/figures", f"{OUT_6CLS}/figures"):
    os.makedirs(d, exist_ok=True)
"""),
    md("## 1. Library (4D-ST-HKA v3.2 chest-facing degrees, front/back, 1-DoF/3-DoF joint angles, 5-stream ensemble)"),
    code("%%writefile /content/fourd_sthka.py\n" + LIB),
    code(r"""
import sys, importlib, json, collections, shutil
import numpy as np
import torch
sys.path.insert(0, "/content")
import fourd_sthka as fs
importlib.reload(fs)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, "| torch", torch.__version__)
print("5-class primary:", CLASSES_5)
print("6-class fine-grained:", CLASSES_6)
print("A5_4D_STHKA_MS members:", fs.VARIANTS["A5_4D_STHKA_MS"]["members"])
"""),
    md("## 2. Data: UCF101 (`PunchingBag`, `SpeedBag`, `TaiChi`)"),
    code(r"""
import glob, subprocess

def sh(cmd):
    print("$", cmd)
    subprocess.run(cmd, shell=True, check=False)

if USE_UCF101:
    have = {c: len(glob.glob(f"{DATA_ROOT}/{c}/*.avi")) for c in UCF101_MAP}
    missing_ucf = {c: names for c, names in UCF101_MAP.items() if not have[c]}
    if missing_ucf:
        rar = "/content/UCF101.rar"
        if not os.path.exists(rar):
            sh(f"wget -q --show-progress --no-check-certificate -O {rar} https://www.crcv.ucf.edu/data/UCF101/UCF101.rar")
        os.makedirs("/content/ucf_extract", exist_ok=True)
        masks = " ".join(f'"*v_{u}_g*"' for names in missing_ucf.values() for u in names)
        sh(f"unrar e -o+ -inul {rar} {masks} /content/ucf_extract/")
        for cls, names in missing_ucf.items():
            os.makedirs(f"{DATA_ROOT}/{cls}", exist_ok=True)
            for u in names:
                for f in glob.glob(f"/content/ucf_extract/v_{u}_g*.avi"):
                    dst = f"{DATA_ROOT}/{cls}/{os.path.basename(f)}"
                    if not os.path.exists(dst):
                        shutil.copy(f, dst)
    for cls in UCF101_MAP:
        print(f"{cls:12s} {len(glob.glob(f'{DATA_ROOT}/{cls}/*.avi'))} UCF101 clips")
"""),
    md("## 3. Data: Kinetics (`HighKick`, `SideKick`, `Capoeira`, `PunchingBag`, `TaiChi`)"),
    code(r"""
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

ANNOTATIONS = [
    ("k400", "https://s3.amazonaws.com/kinetics/400/annotations/train.csv"),
    ("k400", "https://s3.amazonaws.com/kinetics/400/annotations/val.csv"),
    ("k700", "https://s3.amazonaws.com/kinetics/700_2020/annotations/train.csv"),
    ("k700", "https://s3.amazonaws.com/kinetics/700_2020/annotations/val.csv"),
]

def load_annotations():
    dfs = []
    for src, url in ANNOTATIONS:
        try:
            df = pd.read_csv(url)
            df["source"] = src
            dfs.append(df)
        except Exception as exc:
            print("could not load", url, exc)
    return pd.concat(dfs, ignore_index=True)

def yt_clip(ytid, t0, t1, out_path):
    cmd = ["yt-dlp", "-q", "--no-warnings", "-f", "mp4[height<=480]/best[height<=480]/best",
           "--download-sections", f"*{t0}-{t1}", "--force-keyframes-at-cuts", "-o", out_path,
           f"https://www.youtube.com/watch?v={ytid}"]
    if YTDLP_COOKIES:
        cmd[1:1] = ["--cookies", YTDLP_COOKIES]
    try:
        subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    except subprocess.TimeoutExpired:
        return False
    return os.path.exists(out_path) and os.path.getsize(out_path) > 10_000

def _count_clips(d):
    return sum(len(glob.glob(f"{d}/*{ext}")) for ext in (".mp4", ".avi", ".mkv", ".mov", ".webm"))

if USE_KINETICS:
    missing = [c for c, tgt in KINETICS_TARGET.items() if _count_clips(f"{DATA_ROOT}/{c}") < tgt]
    if missing:
        import zipfile
        for zpath in (f"{DRIVE_ROOT}/kinetics_videos.zip", f"{DATA_ROOT}/kinetics_videos.zip"):
            if os.path.exists(zpath):
                extracted = 0
                with zipfile.ZipFile(zpath) as zf:
                    for member in zf.infolist():
                        if member.is_dir():
                            continue
                        dst = os.path.join(DATA_ROOT, member.filename)
                        if not os.path.exists(dst):
                            os.makedirs(os.path.dirname(dst), exist_ok=True)
                            with zf.open(member) as src_f, open(dst, "wb") as out_f:
                                shutil.copyfileobj(src_f, out_f)
                            extracted += 1
                print(f"extracted {extracted} new clips from {zpath}")
                break
        missing = [c for c, tgt in KINETICS_TARGET.items() if _count_clips(f"{DATA_ROOT}/{c}") < tgt]
    if not missing:
        for cls in KINETICS_MAP:
            print(f"{cls:14s}: {_count_clips(f'{DATA_ROOT}/{cls}')} clips already present (skipping YouTube)")
    else:
        ann = load_annotations()
        for cls, labels in KINETICS_MAP.items():
            out_dir = f"{DATA_ROOT}/{cls}"
            os.makedirs(out_dir, exist_ok=True)
            have = _count_clips(out_dir)
            target = KINETICS_TARGET[cls]
            if have >= target:
                continue
            rows = ann[ann["label"].isin(labels)].copy()
            rows["k400_first"] = (rows["source"] != "k400").astype(int)
            rows = rows.sort_values("k400_first").drop_duplicates("youtube_id")
            cand = rows.sample(frac=1.0, random_state=0).itertuples()
            ok = fail = 0
            with ThreadPoolExecutor(max_workers=8) as ex:
                while have + ok < target:
                    batch = [r for r in (next(cand, None) for _ in range(16)) if r is not None]
                    if not batch:
                        break
                    futs = {}
                    for r in batch:
                        out = f"{out_dir}/{r.youtube_id}__{int(r.time_start):06d}_{int(r.time_end):06d}.mp4"
                        if os.path.exists(out):
                            continue
                        futs[ex.submit(yt_clip, r.youtube_id, int(r.time_start), int(r.time_end), out)] = out
                    for f in as_completed(futs):
                        if f.result():
                            ok += 1
                        else:
                            fail += 1
                    if ok == 0 and fail >= 32:
                        break
            print(f"   {cls}: +{ok} downloaded, {fail} unavailable, total {_count_clips(out_dir)}")
"""),
    md("## 4. Inventory"),
    code(r"""
items = fs.list_videos(DATA_ROOT, CLASSES_6)
print(collections.Counter(i["cls"] for i in items))
print("total clips:", len(items), "| distinct groups:", len({i["group"] for i in items}))
"""),
    md("## 5. MediaPipe 3D pose extraction (reuses cached Drive `.npz` instantly!)"),
    code(r"""
from concurrent.futures import ProcessPoolExecutor
from tqdm.auto import tqdm

model_path = fs.download_pose_model(POSE_MODEL, "/content/models")
jobs = [(it, model_path, CACHE_DIR, fs.T_FRAMES, TEMPORAL_MODE) for it in items]
records = []
with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
    for r in tqdm(ex.map(fs.extract_worker, jobs, chunksize=1), total=len(jobs)):
        records.append(r)
errs = [r for r in records if "error" in r]
print(f"{len(records) - len(errs)} loaded/extracted, {len(errs)} errors")
"""),
    md("## 6. Single-person QC, Chest-Facing Degree Sanity Check & Dual Dataset Preparation (`N = 759`)"),
    code(r"""
data_6, qc_6 = fs.build_dataset(records, QC_MIN_DETECT, QC_MAX_MULTI, QC_MIN_LEG_VIS)
# Build exact 5-class view (merges HighKick + SideKick -> Kicking over the exact same N=759 clips!)
map_arr = np.array(MAP_6_TO_5, dtype=np.int64)
data_5 = {**data_6, "y": map_arr[data_6["y"]]}
qc_5 = [{**q, "cls": ("Kicking" if q["cls"] in ("HighKick", "SideKick") else q["cls"])} for q in qc_6]

json.dump(qc_6, open(f"{OUT_DIR}/qc.json", "w"), indent=1)
print("tensor shapes:", {k: v.shape for k, v in data_6.items() if hasattr(v, "shape")})
print("\n=== 6-Class Counts (Fine-Grained) ===")
for c in CLASSES_6:
    rows = [q for q in qc_6 if q["cls"] == c]
    kept = sum(q["kept"] for q in rows)
    print(f"  {c:12s}: downloaded={len(rows):3d} | kept={kept:3d} | dropped={len(rows)-kept:3d}")
print("\n=== 5-Class Counts (Primary Discipline) ===")
for c in CLASSES_5:
    rows = [q for q in qc_5 if q["cls"] == c]
    kept = sum(q["kept"] for q in rows)
    print(f"  {c:12s}: downloaded={len(rows):3d} | kept={kept:3d} | dropped={len(rows)-kept:3d}")
"""),
    code(r"""
# Visual sanity check: 3D skeleton + RED Chest-Facing Normal Arrow + FRONT/SIDE/BACK Degree readout per class
import matplotlib.pyplot as plt
cols = ["#1e293b", "#2563eb", "#dc2626", "#16a34a", "#9333ea"]
fig = plt.figure(figsize=(17, 3.8))
for ci, c in enumerate(CLASSES_6):
    idx = np.where(data_6["y"] == ci)[0]
    if not len(idx):
        continue
    w_t = torch.from_numpy(data_6["world"][idx[0]:idx[0]+1])
    c_t = torch.from_numpy(data_6["conf"][idx[0]:idx[0]+1])
    cf = fs.compute_chest_frame_and_rectify(w_t, c_t, rectify=True)
    w = cf["x_rect"][0, :, 30].numpy()
    n_vec = cf["n_chest"][0, :, 30].numpy()
    psi_d = float(cf["psi_deg"][0, 30])
    f_sc = float(cf["front_score"][0, 30])
    facing = "FRONT" if f_sc > 0.25 else ("BACK" if f_sc < -0.25 else "SIDE")
    sho_m = 0.5 * (w[:, 11] + w[:, 12])

    ax = fig.add_subplot(1, len(CLASSES_6), ci + 1, projection="3d")
    for gi, g in enumerate(fs.GROUPS):
        ax.scatter(w[0, g], w[2, g], -w[1, g], c=cols[gi], s=12)
    for i, j in fs.POSE_EDGES:
        ax.plot([w[0, i], w[0, j]], [w[2, i], w[2, j]], [-w[1, i], -w[1, j]], c="gray", lw=0.8)
    ax.quiver(sho_m[0], sho_m[2], -sho_m[1], n_vec[0]*0.45, n_vec[2]*0.45, -n_vec[1]*0.45,
              color="#DC2626", linewidth=2.5, arrow_length_ratio=0.25)
    ax.set_title(f"{c}\n{facing} ({psi_d:+.0f}°)", fontsize=9, fontweight="bold")
    ax.set_xlabel("X"); ax.set_ylabel("Z"); ax.set_zlabel("Y")
plt.tight_layout(); plt.show()
"""),
    md(r"""
## 7A. Optional Archived 6-Class Benchmark (`OUT_6CLS`, skipped by default when `RUN_6CLS = False`)
Reuses existing `v3.2` checkpoints in `OUT_6CLS/runs/` and only runs if `RUN_6CLS = True`.
"""),
    code(r"""
import hashlib

tcfg = fs.TrainCfg(epochs=EPOCHS, batch_size=BATCH, lr=LR, patience=PATIENCE, augment=AUGMENT)
if RUN_6CLS:
    base_tag_6 = f"v41_chest_hinge_6cls|leg{QC_MIN_LEG_VIS}|"
    id_6 = hashlib.sha1((base_tag_6 + "|".join(map(str, data_6["paths"]))).encode()).hexdigest()[:12]
    runs_6_dir = f"{OUT_6CLS}/runs"
    stamp_6 = f"{runs_6_dir}/DATASET_ID.txt"
    if os.path.exists(stamp_6) and open(stamp_6).read().strip() != id_6:
        shutil.rmtree(runs_6_dir, ignore_errors=True)
    os.makedirs(runs_6_dir, exist_ok=True)
    open(stamp_6, "w").write(id_6)

    runs_6 = fs.make_runs(data_6["y"], data_6["groups"], PROTOCOL, N_FOLDS, SEEDS)
    json.dump([{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()} for r in runs_6],
              open(f"{OUT_6CLS}/splits_6cls.json", "w"))
    print("=== Running Archived 6-Class Evaluation (N=759) ===")
    fs.run_experiment(data_6, {k: fs.VARIANTS[k] for k in RUN_VARIANTS}, runs_6, tcfg, DEVICE, OUT_6CLS, len(CLASSES_6))
else:
    print("[skip] RUN_6CLS=False -> Focusing cleanly on Primary 5-Class Benchmark (exact cached v3.2 splits + HD-GCN/SKP).")
"""),
    md(r"""
## 7B. Primary Native 5-Class Benchmark (`OUT_5CLS`, ~2–4 min on T4 GPU with v3.2 Cache Reuse!)
Reuses all 8 cached `v3.2` models (`B_img2D_flat`, `A0`–`A5`, `B_STGCN_3D`) automatically and trains ONLY **`B_HDGCN_3D` (`[24]`)** and **`B_SKP_3D` (`[27]`)** on the exact same 5-fold `StratifiedGroupKFold` (`N = 759`, `seed = 0`) splits.
"""),
    code(r"""
base_tag_5 = f"v42_chest_hinge_5cls|leg{QC_MIN_LEG_VIS}|"
id_5 = hashlib.sha1((base_tag_5 + "|".join(map(str, data_5["paths"]))).encode()).hexdigest()[:12]
runs_5_dir = f"{OUT_5CLS}/runs"
stamp_5 = f"{runs_5_dir}/DATASET_ID.txt"
if os.path.exists(stamp_5) and open(stamp_5).read().strip() != id_5:
    shutil.rmtree(runs_5_dir, ignore_errors=True)
os.makedirs(runs_5_dir, exist_ok=True)
open(stamp_5, "w").write(id_5)

runs_5 = fs.make_runs(data_5["y"], data_5["groups"], PROTOCOL, N_FOLDS, SEEDS)
json.dump([{k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()} for r in runs_5],
          open(f"{OUT_5CLS}/splits_5cls.json", "w"))
for r in runs_5:
    print(f"5-class run {r['run']}: train {len(r['train'])} | val {len(r['val'])} | test {len(r['test'])}")
print("\n=== Running Native 5-Class Evaluation (N=759; cached v3.2 variants skipped automatically) ===")
fs.run_experiment(data_5, {k: fs.VARIANTS[k] for k in RUN_VARIANTS}, runs_5, tcfg, DEVICE, OUT_5CLS, len(CLASSES_5))
"""),
    md("## 8. Verified 5-Class Statistical Audit (`results_5cls.json`, Including `HD-GCN [24]` & `SKP [27]`)"),
    code(r"""
from IPython.display import Markdown, display

res_5 = fs.summarize(data_5, RUN_VARIANTS, OUT_5CLS, CLASSES_5, PROTOCOL)
json.dump(res_5, open(f"{OUT_5CLS}/results_5cls.json", "w"), indent=2)
json.dump(res_5, open(f"{OUT_DIR}/results.json", "w"), indent=2)
md_5 = fs.results_markdown(res_5, qc_5)
open(f"{OUT_5CLS}/results_tables_5cls.md", "w").write(md_5)
open(f"{OUT_DIR}/results_tables.md", "w").write(md_5)
display(Markdown("## PRIMARY: Native 5-Class Benchmark (With HD-GCN [24] & SKP [27])\n" + md_5))

if RUN_6CLS:
    res_6 = fs.summarize(data_6, RUN_VARIANTS, OUT_6CLS, CLASSES_6, PROTOCOL)
    json.dump(res_6, open(f"{OUT_6CLS}/results_6cls.json", "w"), indent=2)
    md_6 = fs.results_markdown(res_6, qc_6)
    open(f"{OUT_6CLS}/results_tables_6cls.md", "w").write(md_6)
    open(f"{OUT_DIR}/results_tables.md", "w").write(md_5 + "\n---\n\n" + md_6)
    display(Markdown("---\n## ARCHIVED: Fine-Grained 6-Class Benchmark\n" + md_6))
"""),
    md("## 9. Figures (Primary 5-Class + Optional 6-Class)"),
    code(r"""
from IPython.display import Image, display
print("=== 5-Class Primary Figures ===")
for p in fs.make_figures(res_5, OUT_5CLS, f"{OUT_5CLS}/figures"):
    print(p)
    display(Image(p, width=850))
if RUN_6CLS:
    print("=== 6-Class Figures ===")
    for p in fs.make_figures(res_6, OUT_6CLS, f"{OUT_6CLS}/figures"):
        print(p)
"""),
    md(r"""
## 10. Tier-2 Reviewer Audit Suite (Zero-Retrain Stream Weights & Occlusion Sweep + Optional `A3 -> A4` Sub-Ablation)
- **Part A (Zero Retraining, ~20 s):** Extracts standalone 5-fold pooled accuracy, Macro-F1, and fold-averaged learned simplex weights for all 5 streams inside `A5_4D_STHKA_MS`, plus runs a deterministic real-clip test-time joint-dropout occlusion sweep (`0%, 10%, 20%, 30%`) comparing cached `A2_3D_P5` (no VG) vs. `A3_3D_P5_VG` (+VG) vs. `A4_4D_STHKA_full` on `N = 759`.
- **Part B (Optional ~3 min T4 GPU, `RUN_TIER2_SUBABLATION = True`):** Trains `A4a_bones_vel` (10-ch world bones+velocities) and `A4b_chest_norect` (17-ch chest+angles without soft rectification) to decompose the `A3 -> A4` (`+1.85 pp`) jump.
"""),
    code(r"""
RUN_TIER2_SUBABLATION = True
if RUN_TIER2_SUBABLATION:
    sub_vars = {k: fs.VARIANTS[k] for k in ("A4a_bones_vel", "A4b_chest_norect")}
    fs.run_experiment(data_5, sub_vars, runs_5, tcfg, DEVICE, OUT_5CLS, len(CLASSES_5))

tier2 = fs.audit_tier2_cached(data_5, runs_5, OUT_5CLS, CLASSES_5, DEVICE, drop_rates=(0.0, 0.10, 0.20, 0.30))
if RUN_TIER2_SUBABLATION:
    res_sub = fs.summarize(data_5, ["A3_3D_P5_VG", "A4a_bones_vel", "A4b_chest_norect", "A4_4D_STHKA_full"], OUT_5CLS, CLASSES_5, PROTOCOL)
    tier2["a3_to_a4_subablation"] = {
        k: {"correct": v["correct"], "accuracy": v["accuracy"], "macro_f1": v["macro_f1"],
            "n_params": v["n_params"], "latency_ms": v["latency_ms_per_clip"]}
        for k, v in res_sub["variants"].items()
    }
json.dump(tier2, open(f"{OUT_5CLS}/tier2_audit_5cls.json", "w"), indent=2)
print("=== Tier-2 Standalone 5-Stream Breakdown & Learned Simplex Weights ===")
for m, d in tier2["five_stream_audit"].items():
    print(f"  {m:18s}: acc={d['accuracy']:.2%} ({d['correct']}/759) | F1={d['macro_f1']:.2%} | mean_w={d['mean_weight']:.3f} +- {d['std_weight']:.3f}")
print("\n=== Tier-2 Real-Clip Test-Time Occlusion Stress Sweep (N=759) ===")
for m, sw in tier2["real_occlusion_sweep"].items():
    row = " | ".join(f"drop={r}: {v['accuracy']:.2%}" for r, v in sw.items())
    print(f"  {m:18s}: {row}")
if "a3_to_a4_subablation" in tier2:
    print("\n=== Tier-2 A3 -> A4 Sub-Ablation ===")
    for m, d in tier2["a3_to_a4_subablation"].items():
        print(f"  {m:18s}: acc={d['accuracy']:.2%} ({d['correct']}/759) | F1={d['macro_f1']:.2%} | params={d['n_params']:,}")
"""),
    md("## 11. Export Updated Results Zip (`results_5cls.json`, `tier2_audit_5cls.json` + All Figures)"),
    code(r"""
exp = "/content/4D_ST_HKA_results"
shutil.rmtree(exp, ignore_errors=True)
os.makedirs(exp)
for src_p in (
    f"{OUT_DIR}/qc.json",
    f"{OUT_DIR}/results.json",
    f"{OUT_DIR}/results_tables.md",
    f"{OUT_5CLS}/results_5cls.json",
    f"{OUT_5CLS}/results_tables_5cls.md",
    f"{OUT_5CLS}/splits_5cls.json",
    f"{OUT_5CLS}/tier2_audit_5cls.json",
    f"{OUT_6CLS}/results_6cls.json",
    f"{OUT_6CLS}/results_tables_6cls.md",
    f"{OUT_6CLS}/splits_6cls.json",
):
    if os.path.exists(src_p):
        shutil.copy(src_p, exp)
if os.path.exists(f"{OUT_5CLS}/figures"):
    shutil.copytree(f"{OUT_5CLS}/figures", f"{exp}/figures")
if os.path.exists(f"{OUT_6CLS}/figures"):
    shutil.copytree(f"{OUT_6CLS}/figures", f"{exp}/figures_6cls")
shutil.make_archive(exp, "zip", exp)
from google.colab import files
files.download(exp + ".zip")
"""),
    md(r"""
### Next step
Unzip the newly downloaded `4D_ST_HKA_results.zip` into `research/papers/04_audits_and_outputs/real_results/` and tell me. I will immediately sync `B_HDGCN_3D` (`[24]`) and `B_SKP_3D` (`[27]`) into `Table II`, `Table III`, `Figs. 7–9`, `.md`, `.tex`, Camera-Ready & Double-Blind PDFs, `.docx`, and companion guides!
"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}
out = HERE.parent / "Train_4D_ST_HKA_Real_Dataset.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", out, f"({len(cells)} cells)")
