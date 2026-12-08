"""4D-ST-HKA v3.1: Chest-Facing Degrees, Front/Back Detection, 1-DoF Hinge vs 3-DoF Joint-Angle Kinematics & Models.

This file is used in two places:
  * the Colab notebook writes it with %%writefile and imports it;
  * local smoke tests import it directly (implementation/colab/smoke_test.py).

Everything reported by this code is computed from real model predictions. Nothing is hard-coded.
"""
from __future__ import annotations

import copy
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

T_FRAMES = 60
TARGET_FPS = 30
V = 33
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}

# Paper Section III-D: P = 5 anatomical kinematic chains over MediaPipe's 33 landmarks.
GROUPS = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],  # G1 head / axial
    [11, 13, 15, 17, 19, 21],            # G2 left upper limb
    [12, 14, 16, 18, 20, 22],            # G3 right upper limb
    [23, 25, 27, 29, 31],                # G4 left lower limb
    [24, 26, 28, 30, 32],                # G5 right lower limb
]

LOWER_BODY_IDX = [23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
FACE_FRONT_IDX = [0, 2, 5, 9, 10]
DISTAL_STRIKE_IDX = [15, 16, 17, 18, 19, 20, 21, 22, 27, 28, 29, 30, 31, 32]

# 12 anatomical joint angle triplets (parent, joint, child) — symmetric left/right pairs:
#   Hinges (1-DoF, strict 0..180 deg one-way bend): Elbows (13,14), Knees (25,26)
#   Ball-and-socket (3-DoF, 0..180 deg opening + 360 deg spherical azimuth): Shoulders (11,12), Hips (23,24)
#   Distal alignments: Wrists (15,16), Ankles (27,28)
JOINT_ANGLE_TRIPLETS = [
    (23, 11, 13), (24, 12, 14),  # L/R Shoulder opening (0..180 deg)
    (11, 13, 15), (12, 14, 16),  # L/R Elbow 1-DoF hinge (30..180 deg)
    (13, 15, 19), (14, 16, 20),  # L/R Wrist alignment
    (11, 23, 25), (12, 24, 26),  # L/R Hip opening (0..180 deg)
    (23, 25, 27), (24, 26, 28),  # L/R Knee 1-DoF hinge (30..180 deg, strictly backward flexion!)
    (25, 27, 31), (26, 28, 32),  # L/R Ankle flexion
]

# Exact MediaPipe 33-landmark left/right mirror permutation (involution preserving GROUPS & BONE_PARENTS).
FLIP_PERM = [
    0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9,
    12, 11, 14, 13, 16, 15, 18, 17, 20, 19, 22, 21,
    24, 23, 26, 25, 28, 27, 30, 29, 32, 31,
]

# Anatomical parent index for every joint v in 0..32 (-1 = pelvis root origin; -2 = shoulder midpoint).
BONE_PARENTS = [
    -2, 0, 1, 2, 0, 4, 5, 3, 6, 0, 0,
    23, 24,
    11, 12, 13, 14,
    15, 16, 15, 16, 15, 16,
    -1, -1,
    23, 24, 25, 26,
    27, 28, 27, 28,
]

POSE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]

POSE_MODEL_URLS = {
    "lite": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    "full": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task",
    "heavy": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task",
}


# =============================================================================
# 1. Video inventory
# =============================================================================
def infer_group(filename: str) -> str:
    stem = Path(filename).stem
    m = re.match(r"v_([A-Za-z]+)_g(\d+)_c\d+", stem)
    if m:
        return f"ucf_{m.group(1)}_g{m.group(2)}"
    if "__" in stem:
        return "yt_" + stem.split("__")[0]
    return stem


def list_videos(data_root: str | Path, class_names: list[str],
                class_folders: dict[str, list[str]] | None = None) -> list[dict]:
    items = []
    for label, cls in enumerate(class_names):
        subfolders = class_folders[cls] if (class_folders and cls in class_folders) else [cls]
        for sub in subfolders:
            folder = Path(data_root) / sub
            if not folder.exists():
                continue
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() in VIDEO_EXTS:
                    items.append({"path": str(p), "label": label, "cls": cls, "cache_sub": sub,
                                  "group": infer_group(p.name)})
    return items


# =============================================================================
# 2. MediaPipe 3D pose extraction (Section III-B / III-C)
# =============================================================================
def download_pose_model(variant: str, dest_dir: str | Path) -> str:
    import urllib.request

    dest = Path(dest_dir) / f"pose_landmarker_{variant}.task"
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(POSE_MODEL_URLS[variant], dest)
    return str(dest)


def sample_indices(n_avail: int, t_frames: int, mode: str) -> np.ndarray:
    if n_avail <= 0:
        return np.zeros(t_frames, dtype=int)
    if mode == "uniform":
        return np.linspace(0, n_avail - 1, t_frames).round().astype(int)
    return np.minimum(np.arange(t_frames), n_avail - 1)


def _fill_missing(arr: np.ndarray, detected: np.ndarray) -> np.ndarray:
    if detected.all() or not detected.any():
        return arr
    out = arr.copy()
    idx = np.where(detected)[0]
    t_all = np.arange(len(out))
    flat = out.reshape(len(out), -1)
    for col in range(flat.shape[1]):
        flat[:, col] = np.interp(t_all, idx, flat[idx, col])
    return flat.reshape(out.shape)


def extract_clip(video_path: str, model_path: str, t_frames: int = T_FRAMES, mode: str = "uniform",
                 target_height: int = 720, num_poses: int = 2) -> dict | None:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    t0 = time.time()
    cap = cv2.VideoCapture(str(video_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or not np.isfinite(src_fps) or src_fps <= 1:
        src_fps = float(TARGET_FPS)
    n_src = 0
    while cap.grab():
        n_src += 1
    cap.release()
    if n_src == 0:
        return None

    n30 = max(1, int(math.floor(n_src / src_fps * TARGET_FPS)))
    src_of_30 = np.minimum((np.arange(n30) * src_fps / TARGET_FPS).round().astype(int), n_src - 1)
    pick = src_of_30[sample_indices(n30, t_frames, mode)]
    wanted = sorted(set(pick.tolist()))

    frames: dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(str(video_path))
    i, wi = 0, 0
    while wi < len(wanted) and cap.grab():
        if i == wanted[wi]:
            ok, fr = cap.retrieve()
            if ok:
                h, w = fr.shape[:2]
                if h != target_height:
                    fr = cv2.resize(fr, (int(round(w * target_height / h)), target_height))
                frames[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            wi += 1
        i += 1
    cap.release()

    world = np.zeros((t_frames, V, 3), np.float32)
    img = np.zeros((t_frames, V, 2), np.float32)
    vis = np.zeros((t_frames, V), np.float32)
    detected = np.zeros(t_frames, bool)
    n_people = np.zeros(t_frames, np.int8)

    opts = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=num_poses,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    step_ms = 1000.0 * (n30 / t_frames) / TARGET_FPS
    with vision.PoseLandmarker.create_from_options(opts) as lm:
        prev_ts = -1
        for k, src_idx in enumerate(pick):
            rgb = frames.get(int(src_idx))
            if rgb is None:
                continue
            ts = max(prev_ts + 1, int(round(k * step_ms)))
            prev_ts = ts
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), ts)
            if not res.pose_landmarks:
                continue
            n_people[k] = len(res.pose_landmarks)
            areas = []
            for person in res.pose_landmarks:
                xs = [p.x for p in person]
                ys = [p.y for p in person]
                areas.append((max(xs) - min(xs)) * (max(ys) - min(ys)))
            j = int(np.argmax(areas))
            nl, wl = res.pose_landmarks[j], res.pose_world_landmarks[j]
            img[k] = [[p.x, p.y] for p in nl]
            world[k] = [[p.x, p.y, p.z] for p in wl]
            vis[k] = [1.0 if p.visibility is None else float(p.visibility) for p in nl]
            detected[k] = True

    world = _fill_missing(world, detected)
    img = _fill_missing(img, detected)
    if detected.any():
        world = world - 0.5 * (world[:, 23:24] + world[:, 24:25])           # Eq. (2): pelvis-centred
        hip = 0.5 * (img[:, 23:24] + img[:, 24:25])
        sho = 0.5 * (img[:, 11:12] + img[:, 12:13])
        torso = float(np.linalg.norm((sho - hip)[detected], axis=-1).mean()) + 1e-6
        img = (img - hip) / torso

    return {
        "world": world.transpose(2, 0, 1).astype(np.float32),
        "img": img.transpose(2, 0, 1).astype(np.float32),
        "conf": vis[None].astype(np.float32),
        "detect_rate": float(detected.mean()),
        "multi_person_rate": float((n_people >= 2).mean()),
        "n_src_frames": int(n_src),
        "src_fps": float(src_fps),
        "duration_s": float(n_src / src_fps),
        "extract_seconds": float(time.time() - t0),
    }


def extract_worker(args: tuple) -> dict:
    item, model_path, cache_dir, t_frames, mode = args
    sub = item.get("cache_sub", item["cls"])
    out = Path(cache_dir) / sub / (Path(item["path"]).stem + ".npz")
    if out.exists():
        with np.load(out) as d:
            return {**item, "cache": str(out), **{k: float(d[k]) for k in
                    ("detect_rate", "multi_person_rate", "duration_s", "extract_seconds")}}
    try:
        r = extract_clip(item["path"], model_path, t_frames, mode)
        if r is None:
            return {**item, "error": "unreadable video"}
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, **r)
        return {**item, "cache": str(out), **{k: r[k] for k in
                ("detect_rate", "multi_person_rate", "duration_s", "extract_seconds")}}
    except Exception as exc:
        return {**item, "error": repr(exc)}


def build_dataset(records: list[dict], min_detect: float = 0.5, max_multi: float = 0.2,
                  min_leg_vis: float = 0.0) -> tuple[dict, list[dict]]:
    kept, qc = [], []
    world, img, conf = [], [], []
    for r in records:
        reason = None
        leg_vis = 1.0
        if "error" in r:
            reason = "error: " + r["error"]
        elif r["detect_rate"] < min_detect:
            reason = f"pose detected in only {r['detect_rate']:.0%} of frames"
        elif r["multi_person_rate"] > max_multi:
            reason = f"second person in {r['multi_person_rate']:.0%} of frames"
        else:
            with np.load(r["cache"]) as d:
                c_arr = d["conf"]
                leg_vis = float(c_arr[:, :, LOWER_BODY_IDX].mean())
                if min_leg_vis > 0.0 and leg_vis < min_leg_vis:
                    reason = f"low lower-body visibility ({leg_vis:.2f} < {min_leg_vis:.2f})"
                else:
                    world.append(d["world"])
                    img.append(d["img"])
                    conf.append(c_arr)
        qc.append({"path": r["path"], "cls": r["cls"], "kept": reason is None,
                   "reason": reason or "", "leg_vis": round(leg_vis, 3)})
        if reason is None:
            kept.append(r)

    data = {
        "world": np.stack(world).astype(np.float32),
        "img": np.stack(img).astype(np.float32),
        "conf": np.stack(conf).astype(np.float32),
        "y": np.array([r["label"] for r in kept], np.int64),
        "groups": np.array([r["group"] for r in kept]),
        "paths": np.array([r["path"] for r in kept]),
        "extract_seconds": np.array([r["extract_seconds"] for r in kept], np.float32),
    }
    return data, qc


# =============================================================================
# 3. Chest Degrees, Front/Back Detection, 1-DoF Hinge vs 3-DoF Joint Kinematics
# =============================================================================
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def smooth_temporal(x: torch.Tensor) -> torch.Tensor:
    b, c, t, v = x.shape
    if t < 5:
        return x
    k = torch.tensor([0.12, 0.22, 0.32, 0.22, 0.12], dtype=x.dtype, device=x.device).view(1, 1, 5)
    xf = x.permute(0, 1, 3, 2).reshape(b * c * v, 1, t)
    xf = F.pad(xf, (2, 2), mode="replicate")
    xs = F.conv1d(xf, k)
    return xs.reshape(b, c, v, t).permute(0, 1, 3, 2)


def compute_bone_vectors(x: torch.Tensor) -> torch.Tensor:
    sho_mid = 0.5 * (x[:, :, :, 11] + x[:, :, :, 12])
    bones = []
    for j, p in enumerate(BONE_PARENTS):
        if p == -1:
            bones.append(x[:, :, :, j])
        elif p == -2:
            bones.append(x[:, :, :, j] - sho_mid)
        else:
            bones.append(x[:, :, :, j] - x[:, :, :, p])
    return torch.stack(bones, dim=-1)


def compute_joint_angles_and_hinge_rectify(
    x3d: torch.Tensor,
    conf: torch.Tensor,
    n_chest: torch.Tensor,
    rectify_hinges: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute anatomical 0..180 deg joint angles (1-DoF hinges & 3-DoF ball-and-socket) and softly fix
    anatomically impossible backward-bending ('flamingo') knees caused by monocular Z flips.

    Returns:
      - x_hinge_rect : (B, 3, T, V) 3D coords with soft 1-DoF knee-hinge rectification applied
      - joint_ang_v  : (B, 3, T, V) per-joint [angle_norm (0..1 -> 0..180 deg), cos_theta, d_angle_norm]
      - hinge_valid  : (B, 1, T, V) +1 for valid anatomical bend, -1 when monocular depth inverted a 1-DoF hinge
      - key_angles   : (B, 8, T)    normalized 0..1 angles for [L/R Sho, L/R Elb, L/R Hip, L/R Knee]
    """
    eps = 1e-6
    b, _, t, v = x3d.shape
    xr = x3d.clone()
    hinge_valid = torch.ones((b, 1, t, v), dtype=x3d.dtype, device=x3d.device)

    # 1. Enforce 1-DoF human knee hinge direction (knees ONLY fold backward, kneecap protrudes forward!)
    # Leg forward reference combines chest normal + foot (toe - heel) vector when feet are visible.
    for hip_i, knee_i, ank_i, heel_i, toe_i in ((23, 25, 27, 29, 31), (24, 26, 28, 30, 32)):
        foot_v = xr[:, :, :, toe_i] - xr[:, :, :, heel_i]
        foot_n = foot_v / (torch.linalg.norm(foot_v, dim=1, keepdim=True) + eps)
        w_foot = (0.5 * (conf[:, 0, :, heel_i] + conf[:, 0, :, toe_i])).clamp(0.0, 1.0).unsqueeze(1)
        leg_fwd = n_chest + 0.5 * w_foot * foot_n
        leg_fwd = leg_fwd / (torch.linalg.norm(leg_fwd, dim=1, keepdim=True) + eps)

        mid_ha = 0.5 * (xr[:, :, :, hip_i] + xr[:, :, :, ank_i])
        k_off = xr[:, :, :, knee_i] - mid_ha                               # direction kneecap protrudes
        k_fwd = (k_off * leg_fwd).sum(dim=1)                               # >= 0 valid human bend, < 0 flamingo flip!
        hinge_valid[:, 0, :, knee_i] = torch.tanh(8.0 * k_fwd)

        if rectify_hinges:
            low_c = (1.0 - conf[:, 0, :, knee_i]).clamp(0.0, 1.0)
            inv_flag = torch.sigmoid(15.0 * (-k_fwd - 0.06))               # triggers if knee bends >6 cm backward!
            w_fix = low_c * inv_flag
            xr[:, :, :, knee_i] = xr[:, :, :, knee_i] + (w_fix * (-2.0 * k_fwd)).unsqueeze(1) * leg_fwd

    # 2. Compute exact 0..180 deg interior angles for all 12 anatomical triplets (hinges & ball-and-sockets)
    ang_norm = torch.zeros((b, 1, t, v), dtype=x3d.dtype, device=x3d.device)
    cos_map = torch.zeros((b, 1, t, v), dtype=x3d.dtype, device=x3d.device)
    key_list = []
    key_joints = {11, 12, 13, 14, 23, 24, 25, 26}
    for a_i, j_i, c_i in JOINT_ANGLE_TRIPLETS:
        u = xr[:, :, :, a_i] - xr[:, :, :, j_i]
        w = xr[:, :, :, c_i] - xr[:, :, :, j_i]
        cos_t = (u * w).sum(dim=1) / (torch.linalg.norm(u, dim=1) * torch.linalg.norm(w, dim=1) + eps)
        cos_t = cos_t.clamp(-0.9995, 0.9995)
        theta_norm = torch.acos(cos_t) / math.pi                           # exact 0.0 (0 deg) .. 1.0 (180 deg)
        ang_norm[:, 0, :, j_i] = theta_norm
        cos_map[:, 0, :, j_i] = cos_t
        if j_i in key_joints:
            key_list.append(theta_norm)

    # Angular snap speed d(theta)/dt (captures explosive 90->180 deg punch & kick snaps!)
    d_ang = torch.zeros_like(ang_norm)
    ang_s = smooth_temporal(ang_norm)
    d_ang[:, :, 1:-1] = 0.5 * (ang_s[:, :, 2:] - ang_s[:, :, :-2])
    joint_ang_v = torch.cat([ang_norm, cos_map, d_ang], dim=1)             # (B, 3, T, V)

    return {
        "x_hinge_rect": xr,
        "joint_ang_v": joint_ang_v,
        "hinge_valid": hinge_valid,
        "key_angles": torch.stack(key_list, dim=1),                        # (B, 8, T)
    }


def compute_chest_frame_and_rectify(
    x3d: torch.Tensor,
    conf: torch.Tensor,
    posterior_margin: float = 0.18,
    rectify: bool = True,
) -> dict[str, torch.Tensor]:
    """Compute Chest-Facing Degrees, Multi-Cue Front-vs-Back Score, Relative Limb Strike Angles,
    Soft Anterior Depth-Flip Rectification, and 1-DoF/3-DoF Anatomical Joint Angles.

    Front-vs-Back detection combines 3 independent cues:
      1. Torso cross-product chest normal Z-sign (left/right shoulder chirality)
      2. Face landmarks (nose/eyes/mouth) visibility + nose-vs-ears depth
      3. Foot toe-minus-heel forward vector (also detects torso-vs-lower-body twist!)
    """
    eps = 1e-6
    b, _, t, v = x3d.shape
    sho_mid = 0.5 * (x3d[:, :, :, 11] + x3d[:, :, :, 12])
    hip_mid = 0.5 * (x3d[:, :, :, 23] + x3d[:, :, :, 24])

    # Visibility-weighted spine-up axis (works even when legs/hips are cropped out of frame!)
    w_hip = 0.5 * (conf[:, 0, :, 23] + conf[:, 0, :, 24]).clamp(0.0, 1.0)
    u_torso = sho_mid - hip_mid
    torso_len = torch.linalg.norm(u_torso, dim=1, keepdim=True) + eps
    u_torso_n = u_torso / torso_len
    u_head = x3d[:, :, :, 0] - sho_mid
    u_head_n = u_head / (torch.linalg.norm(u_head, dim=1, keepdim=True) + eps)
    up_raw = (0.25 + 0.75 * w_hip).unsqueeze(1) * u_torso_n + 0.30 * u_head_n

    # Lateral chest axis (left shoulder 11 -> right shoulder 12)
    s_sho = x3d[:, :, :, 12] - x3d[:, :, :, 11]
    s_hip = x3d[:, :, :, 24] - x3d[:, :, :, 23]
    lat_raw = s_sho + (0.25 * w_hip).unsqueeze(1) * s_hip

    e_up = up_raw / (torch.linalg.norm(up_raw, dim=1, keepdim=True) + eps)
    lat_orth = lat_raw - (lat_raw * e_up).sum(dim=1, keepdim=True) * e_up
    e_lat = lat_orth / (torch.linalg.norm(lat_orth, dim=1, keepdim=True) + eps)
    n_chest = torch.cross(e_up, e_lat, dim=1)
    n_chest = n_chest / (torch.linalg.norm(n_chest, dim=1, keepdim=True) + eps)

    # Smooth chest normal along time
    n_smooth = smooth_temporal(n_chest.unsqueeze(-1)).squeeze(-1)
    n_smooth = n_smooth / (torch.linalg.norm(n_smooth, dim=1, keepdim=True) + eps)

    # Chest heading azimuth in degrees [-180, 180]: 0 deg = FRONT facing camera, +-90 = SIDE, +-180 = BACK
    psi = torch.atan2(n_smooth[:, 0], -n_smooth[:, 2] + eps)
    psi_deg = psi * (180.0 / math.pi)
    cos_psi = torch.cos(psi)
    sin_psi = torch.sin(psi)

    d_psi = torch.zeros_like(psi)
    diff = psi[:, 1:] - psi[:, :-1]
    d_psi[:, 1:] = torch.atan2(torch.sin(diff), torch.cos(diff)) / math.pi

    # Multi-Cue Front-vs-Back Score in [-1, +1] (+1 = clearly FRONT, 0 = SIDE, -1 = clearly BACK)
    cue_chest = -n_smooth[:, 2]                                            # (B, T): +1 front, -1 back
    face_vis = conf[:, 0, :, FACE_FRONT_IDX].mean(dim=-1)                  # (B, T) in [0, 1]
    ear_mid_z = 0.5 * (x3d[:, 2, :, 7] + x3d[:, 2, :, 8])
    nose_fwd = -(x3d[:, 2, :, 0] - ear_mid_z) / torso_len.squeeze(1)       # + if nose closer to camera than ears
    foot_l = x3d[:, :, :, 31] - x3d[:, :, :, 29]
    foot_r = x3d[:, :, :, 32] - x3d[:, :, :, 30]
    foot_avg = 0.5 * (foot_l + foot_r)
    foot_fwd_cam = -foot_avg[:, 2] / (torch.linalg.norm(foot_avg, dim=1) + eps)
    w_feet = conf[:, 0, :, [29, 30, 31, 32]].mean(dim=-1).clamp(0.0, 1.0)
    front_score = torch.tanh(
        1.4 * cue_chest + 0.8 * torch.tanh(3.0 * nose_fwd) + 0.4 * (2.0 * face_vis - 1.0)
        + 0.4 * w_feet * foot_fwd_cam
    )                                                                      # (B, T) in [-1, +1]

    # Torso-vs-Feet Twist Alignment (detects 90 deg hip pivot in SideKick vs aligned front stance!)
    torso_foot_align = (foot_avg * n_chest).sum(dim=1) / (torch.linalg.norm(foot_avg, dim=1) + eps)
    torso_foot_align = torso_foot_align * w_feet

    # Torso uprightness (-e_up_y = +1 standing upright, -1 inverted Capoeira!) & lateral tilt
    torso_upright = -e_up[:, 1]                                            # (B, T)
    chest_dir = torch.stack([cos_psi, sin_psi, d_psi, front_score, torso_upright, torso_foot_align], dim=1)
    chest_dir_v = chest_dir.unsqueeze(-1).expand(b, 6, t, v)               # (B, 6, T, V)

    # First apply 1-DoF knee hinge rectification + compute exact 0..180 deg joint angles
    ja = compute_joint_angles_and_hinge_rectify(x3d, conf, n_chest, rectify_hinges=rectify)
    x_work = ja["x_hinge_rect"]

    # Anchor each limb to its own anatomical ball-and-socket root (exact 0 deg for straight punches & front kicks!)
    anchor = torch.empty_like(x_work)
    anchor[:, :, :, :13] = sho_mid.unsqueeze(-1)
    for idx_j in (13, 15, 17, 19, 21):
        anchor[:, :, :, idx_j] = x_work[:, :, :, 11]
    for idx_j in (14, 16, 18, 20, 22):
        anchor[:, :, :, idx_j] = x_work[:, :, :, 12]
    anchor[:, :, :, 23:25] = hip_mid.unsqueeze(-1)
    for idx_j in (25, 27, 29, 31):
        anchor[:, :, :, idx_j] = x_work[:, :, :, 23]
    for idx_j in (26, 28, 30, 32):
        anchor[:, :, :, idx_j] = x_work[:, :, :, 24]
    rel = x_work - anchor

    r_lat = (rel * e_lat.unsqueeze(-1)).sum(dim=1)
    r_up = (rel * e_up.unsqueeze(-1)).sum(dim=1)
    r_fwd = (rel * n_chest.unsqueeze(-1)).sum(dim=1)

    # Soft Anatomical Anterior Depth-Flip Rectification ("No punch/kick hallucinated behind the chest!")
    x_rect = x_work
    r_fwd_rect = r_fwd
    if rectify:
        distal_mask = torch.zeros((1, 1, v), dtype=x3d.dtype, device=x3d.device)
        distal_mask[:, :, DISTAL_STRIKE_IDX] = 1.0
        low_conf = (1.0 - conf[:, 0]).clamp(0.0, 1.0)
        behind_excess = torch.sigmoid(10.0 * (-r_fwd - posterior_margin))
        flip_w = distal_mask * low_conf * behind_excess
        r_fwd_rect = (1.0 - flip_w) * r_fwd + flip_w * r_fwd.abs()
        x_rect = x_work + (r_fwd_rect - r_fwd).unsqueeze(1) * n_chest.unsqueeze(-1)

    # 3-DoF spherical strike direction relative to chest facing:
    # alpha in [-180, 180] (0 deg = front of chest, +-90 deg = sideways SideKick), phi = elevation
    horiz = torch.sqrt(r_lat * r_lat + r_fwd_rect * r_fwd_rect + eps)
    cos_alpha = r_fwd_rect / horiz
    sin_alpha = r_lat / horiz
    norm3 = torch.sqrt(r_lat * r_lat + r_up * r_up + r_fwd_rect * r_fwd_rect + eps)
    sin_phi = r_up / norm3
    anterior_prob = torch.sigmoid(6.0 * r_fwd_rect)

    chest_pos = torch.stack([r_lat, r_up, r_fwd_rect], dim=1)
    strike_ang = torch.stack([cos_alpha, sin_alpha, sin_phi, anterior_prob], dim=1)

    return {
        "x_rect": x_rect,
        "chest_pos": chest_pos,
        "psi_deg": psi_deg,
        "front_score": front_score,
        "chest_dir": chest_dir_v,            # (B, 6, T, V)
        "strike_ang": strike_ang,            # (B, 4, T, V)
        "joint_ang_v": ja["joint_ang_v"],    # (B, 3, T, V): 0..180 deg joint angles + snap speed
        "hinge_valid": ja["hinge_valid"],    # (B, 1, T, V)
        "key_angles": ja["key_angles"],      # (B, 8, T)
        "n_chest": n_chest,                  # (B, 3, T)
    }


def _central_diff_vel(xs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    v1 = torch.zeros_like(xs)
    v1[:, :, 1:-1] = 0.5 * (xs[:, :, 2:] - xs[:, :, :-2])
    v1[:, :, 0] = xs[:, :, 1] - xs[:, :, 0]
    v1[:, :, -1] = xs[:, :, -1] - xs[:, :, -2]

    v2 = torch.zeros_like(xs)
    v2[:, :, 2:-2] = 0.25 * (xs[:, :, 4:] - xs[:, :, :-4])
    v2[:, :, :2] = v1[:, :, :2]
    v2[:, :, -2:] = v1[:, :, -2:]
    return v1, v2


def compute_aux_4d_features(x3d: torch.Tensor, conf: torch.Tensor, kin_mode: str) -> torch.Tensor | None:
    """Build residual 4D chest-oriented & anatomical joint-angle channels (separate from clean XY primary branch).

    kin_mode:
      - "pos"        : None (clean primary XY + optional Z)
      - "chest_ang"  : Chest-Facing Degrees + Front/Back + Strike Angles + 0..180 deg Joint Angles + Hinge Valid (17 ch)
      - "bone3d"     : Rectified world bones + chest-frame bones + bone-length + bone vel (10 ch)
      - "motion4d"   : Smoothed world vel1/vel2 + chest-frame vel1 + chest spin + joint angle snap speed + speed (12 ch)
      - "chest4d"    : Unified Chest-Facing + Front/Back + 0..180 deg Joint Angles + Bones + Smoothed Velocities (27 ch)
    """
    if kin_mode == "pos":
        return None

    if kin_mode == "bones_vel":
        bw = compute_bone_vectors(x3d)
        v1, v2 = _central_diff_vel(smooth_temporal(x3d))
        speed = torch.linalg.norm(v1, dim=1, keepdim=True)
        return torch.cat([bw, v1, v2, speed], dim=1)                        # 10 ch (no chest frame, no rectify)

    rectify_flag = (kin_mode != "chest_norect")
    cf = compute_chest_frame_and_rectify(x3d, conf, rectify=rectify_flag)
    xr = cf["x_rect"]
    cp = cf["chest_pos"]         # 3 ch
    cdir = cf["chest_dir"]       # 6 ch: cos_psi, sin_psi, d_psi, front_score, torso_upright, torso_foot_align
    sang = cf["strike_ang"]      # 4 ch: cos_alpha, sin_alpha, sin_phi, anterior_prob
    jang = cf["joint_ang_v"]     # 3 ch: theta_norm (0..180 deg), cos_theta, d_theta (angular snap speed)
    hval = cf["hinge_valid"]     # 1 ch: 1-DoF knee hinge validity

    if kin_mode in ("chest_ang", "chest_norect"):
        return torch.cat([cp, cdir, sang, jang, hval], dim=1)              # 17 ch

    bw = compute_bone_vectors(xr)
    bb = compute_bone_vectors(cp)
    b_len = torch.linalg.norm(bw, dim=1, keepdim=True)
    bv1, _ = _central_diff_vel(smooth_temporal(bw))

    if kin_mode == "bone3d":
        return torch.cat([bw, bb, b_len, bv1], dim=1)                      # 10 ch

    v1, v2 = _central_diff_vel(smooth_temporal(xr))
    vb1, _ = _central_diff_vel(smooth_temporal(cp))
    speed = torch.linalg.norm(v1, dim=1, keepdim=True)

    if kin_mode == "motion4d":
        return torch.cat([v1, v2, vb1, cdir[:, 2:3], jang[:, 2:3], speed], dim=1)  # 12 ch

    # "chest4d": full unified biomechanical representation
    return torch.cat([cp, cdir, sang, jang, hval, bb, v1, v2, speed], dim=1)       # 27 ch


def _aux_channels(kin_mode: str) -> int:
    return {
        "pos": 0, "bones_vel": 10, "chest_norect": 17,
        "chest_ang": 17, "bone3d": 10, "motion4d": 12, "chest4d": 27,
    }[kin_mode]


class MultiScaleTCNBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        c_branch = dim // 4
        c_rem = dim - 2 * c_branch
        self.norm = nn.LayerNorm(dim)
        self.b3 = nn.Conv1d(dim, c_branch, kernel_size=3, padding=1, groups=math.gcd(dim, c_branch))
        self.b5 = nn.Conv1d(dim, c_branch, kernel_size=5, padding=2, groups=math.gcd(dim, c_branch))
        self.b9 = nn.Conv1d(dim, c_rem, kernel_size=9, padding=4, groups=math.gcd(dim, c_rem))
        self.pw = nn.Sequential(nn.GELU(), nn.Dropout(dropout), nn.Conv1d(dim, dim, kernel_size=1), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.norm(x).transpose(1, 2)
        y = torch.cat([self.b3(y), self.b5(y), self.b9(y)], dim=1)
        return x + self.pw(y).transpose(1, 2)


class AttentiveTemporalPool(nn.Module):
    def __init__(self, dim: int, num_classes: int, dropout: float = 0.35):
        super().__init__()
        self.att = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim // 2), nn.Tanh(), nn.Linear(dim // 2, 1))
        self.head = nn.Sequential(
            nn.LayerNorm(3 * dim),
            nn.Dropout(dropout),
            nn.Linear(3 * dim, dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.6),
            nn.Linear(dim, num_classes),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.att(z), dim=1)
        z_att = (z * w).sum(dim=1)
        z_max = z.max(dim=1).values
        z_mean = z.mean(dim=1)
        return self.head(torch.cat([z_att, z_max, z_mean], dim=-1))


class FourDSTHKA(nn.Module):
    """4D-ST-HKA v3.1 with Residual LayerScale Depth, Chest Degrees, Front/Back Detection & 0..180 deg Joint Angles."""

    def __init__(self, in_channels: int, num_classes: int, hierarchy: bool = True, vis_gate: bool = True,
                 kin_mode: str = "chest4d", dim: int = 128, heads: int = 4, layers: int = 2, dropout: float = 0.25,
                 t_frames: int = T_FRAMES, groups: list[list[int]] = GROUPS):
        super().__init__()
        self.in_channels = in_channels
        self.hierarchy, self.vis_gate, self.kin_mode = hierarchy, vis_gate, kin_mode
        self.groups = [list(g) for g in groups]
        self.num_parts = len(self.groups)
        aux_c = _aux_channels(kin_mode) if in_channels == 3 else 0

        self.embed_xy = nn.Sequential(
            nn.Linear(2, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(dim, dim)
        )
        if in_channels == 3:
            self.embed_z = nn.Sequential(
                nn.Linear(1, dim // 2), nn.LayerNorm(dim // 2), nn.GELU(), nn.Linear(dim // 2, dim)
            )
            self.gamma_z = nn.Parameter(torch.full((dim,), 0.30))
        else:
            self.embed_z = None

        if aux_c > 0:
            self.embed_aux = nn.Sequential(
                nn.LayerNorm(aux_c),
                nn.Linear(aux_c, dim),
                nn.LayerNorm(dim),
                nn.GELU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(dim, dim),
            )
            self.gamma_aux = nn.Parameter(torch.full((dim,), 0.30))
        else:
            self.embed_aux = None

        self.kp_pos = nn.Parameter(torch.zeros(1, 1, V, dim))
        self.point_ffn = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout * 0.5), nn.Linear(2 * dim, dim)
        )

        if vis_gate:
            self.vis_gate_net = nn.Sequential(nn.Linear(dim + 1, dim // 4), nn.GELU(), nn.Linear(dim // 4, 1))
            nn.init.zeros_(self.vis_gate_net[-1].weight)
            nn.init.constant_(self.vis_gate_net[-1].bias, 1.8)
            self.vis_alpha = nn.Parameter(torch.tensor(0.8))

        if hierarchy:
            self.limb_pos = nn.Parameter(torch.zeros(1, 1, self.num_parts, dim))
            nn.init.trunc_normal_(self.limb_pos, std=0.02)
            self.fuse = nn.Sequential(
                nn.Linear((self.num_parts + 1) * dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout * 0.5)
            )
        else:
            self.fuse = nn.Sequential(
                nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout * 0.5)
            )

        self.ms_tcn = MultiScaleTCNBlock(dim, dropout=dropout)
        self.t_pos = nn.Parameter(torch.zeros(1, t_frames, dim))
        layer = nn.TransformerEncoderLayer(dim, heads, 2 * dim, dropout, activation="gelu", batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.pool_head = AttentiveTemporalPool(dim, num_classes, dropout=0.35)

        nn.init.trunc_normal_(self.kp_pos, std=0.02)
        nn.init.trunc_normal_(self.t_pos, std=0.02)

    def _apply_vis_gate(self, hg: torch.Tensor, cg: torch.Tensor) -> torch.Tensor:
        raw = self.vis_alpha * (cg - 0.5) + self.vis_gate_net(torch.cat([hg, cg], dim=-1))
        gate = torch.sigmoid(raw)
        return gate * hg + (1.0 - gate) * hg.mean(dim=2, keepdim=True)

    def forward(self, x: torch.Tensor, conf: torch.Tensor) -> torch.Tensor:
        xy = x[:, :2].permute(0, 2, 3, 1)
        h = self.embed_xy(xy) + self.kp_pos
        if self.embed_z is not None:
            z_coord = x[:, 2:3].permute(0, 2, 3, 1)
            h = h + self.gamma_z * self.embed_z(z_coord)
        if self.embed_aux is not None:
            aux = compute_aux_4d_features(x, conf, self.kin_mode)
            h = h + self.gamma_aux * self.embed_aux(aux.permute(0, 2, 3, 1))

        h = h + self.point_ffn(h)
        c = conf.permute(0, 2, 3, 1)
        b, t, _, d = h.shape

        if self.hierarchy:
            pooled = []
            for idx in self.groups:
                hg = h[:, :, idx]
                if self.vis_gate:
                    hg = self._apply_vis_gate(hg, c[:, :, idx])
                pooled.append(hg.max(dim=2).values)
            hl = torch.stack(pooled, dim=2)
            g = hl.max(dim=2).values
            hl_id = (hl + self.limb_pos).reshape(b, t, self.num_parts * d)
            f = self.fuse(torch.cat([hl_id, g], dim=-1)) + g
        else:
            if self.vis_gate:
                h = self._apply_vis_gate(h, c)
            g_max = h.max(dim=2).values
            g_mean = h.mean(dim=2)
            f = self.fuse(torch.cat([g_max, g_mean], dim=-1)) + g_max

        f = self.ms_tcn(f)
        z = self.temporal(f + self.t_pos)
        return self.pool_head(z)


class STGCN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, channels=(64, 64, 128, 128, 256), strides=(1, 1, 2, 1, 2)):
        super().__init__()
        a = np.eye(V, dtype=np.float32)
        for i, j in POSE_EDGES:
            a[i, j] = a[j, i] = 1.0
        d = np.power(a.sum(1), -0.5)
        self.register_buffer("A", torch.from_numpy(d[:, None] * a * d[None, :]))
        self.bn_in = nn.BatchNorm1d(in_channels * V)
        blocks, c_in = [], in_channels
        for c_out, s in zip(channels, strides):
            blocks.append(nn.ModuleDict({
                "gcn": nn.Conv2d(c_in, c_out, 1),
                "bn1": nn.BatchNorm2d(c_out),
                "tcn": nn.Conv2d(c_out, c_out, (9, 1), (s, 1), (4, 0)),
                "bn2": nn.BatchNorm2d(c_out),
                "res": nn.Identity() if (c_in == c_out and s == 1) else nn.Sequential(nn.Conv2d(c_in, c_out, 1, (s, 1)), nn.BatchNorm2d(c_out)),
            }))
            c_in = c_out
        self.blocks = nn.ModuleList(blocks)
        self.pool_head = AttentiveTemporalPool(c_in, num_classes, dropout=0.35)

    def forward(self, x: torch.Tensor, conf: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x, conf], dim=1)
        b, c, t, v = x.shape
        x = self.bn_in(x.permute(0, 1, 3, 2).reshape(b, c * v, t)).reshape(b, c, v, t).permute(0, 1, 3, 2)
        for blk in self.blocks:
            r = blk["res"](x)
            y = torch.einsum("nctv,vw->nctw", blk["gcn"](x), self.A)
            y = F.relu(blk["bn1"](y))
            y = blk["bn2"](blk["tcn"](y))
            x = F.relu(y + r)
        z = x.mean(dim=3).transpose(1, 2)
        return self.pool_head(z)


def _build_hdgcn_graphs() -> np.ndarray:
    """Build 3-subset Hierarchically Decomposed Graph (HD-GCN, Lee et al., ICCV 2023 [24]) over V=33 MediaPipe joints.
    Subsets:
      0: Identity self-loop graph
      1: Centripetal (distal -> proximal toward pelvis CoM) + symmetric cross-hierarchy sibling links
      2: Centrifugal (proximal -> distal toward striking extremities)
    """
    adj_undir: dict[int, list[int]] = {i: [] for i in range(V)}
    for u, v in POSE_EDGES:
        adj_undir[u].append(v)
        adj_undir[v].append(u)

    # Shortest-path topological depth from pelvis center-of-mass (hips 23, 24)
    dist = [99] * V
    queue = [23, 24]
    dist[23] = dist[24] = 0
    head = 0
    while head < len(queue):
        cur = queue[head]
        head += 1
        for nb in adj_undir[cur]:
            if dist[nb] > dist[cur] + 1:
                dist[nb] = dist[cur] + 1
                queue.append(nb)

    a_id = np.eye(V, dtype=np.float32)
    a_in = np.zeros((V, V), dtype=np.float32)
    a_out = np.zeros((V, V), dtype=np.float32)
    for u, v in POSE_EDGES:
        if dist[u] > dist[v]:
            a_in[v, u] = 1.0
            a_out[u, v] = 1.0
        elif dist[v] > dist[u]:
            a_in[u, v] = 1.0
            a_out[v, u] = 1.0
        else:
            a_in[u, v] = a_in[v, u] = 0.5
            a_out[u, v] = a_out[v, u] = 0.5

    # Cross-hierarchy bilateral sibling edges at matching anatomical depth (signature HD-GCN decomposition)
    for l_idx, r_idx in ((11, 12), (13, 14), (15, 16), (23, 24), (25, 26), (27, 28)):
        a_in[l_idx, r_idx] = a_in[r_idx, l_idx] = 0.5

    def _norm(mat: np.ndarray) -> np.ndarray:
        deg = mat.sum(axis=1)
        inv = np.where(deg > 0, np.power(np.maximum(deg, 1e-6), -1.0), 0.0)
        return (inv[:, None] * mat).astype(np.float32)

    return np.stack([a_id, _norm(a_in), _norm(a_out)], axis=0)  # (3, V, V)


class HDGCNBlock(nn.Module):
    """Hierarchically Decomposed Graph Convolution + Attention-Guided Adaptive Edges + Multi-Scale TCN."""

    def __init__(self, c_in: int, c_out: int, a_init: torch.Tensor, stride: int = 1, dropout: float = 0.2):
        super().__init__()
        self.num_subsets = a_init.shape[0]
        self.register_buffer("A_prior", a_init.clone())
        self.PA = nn.Parameter(torch.zeros_like(a_init))
        self.alpha = nn.Parameter(torch.tensor(0.1))

        c_mid = max(16, c_out // 4)
        self.q_convs = nn.ModuleList([nn.Conv2d(c_in, c_mid, 1) for _ in range(self.num_subsets)])
        self.k_convs = nn.ModuleList([nn.Conv2d(c_in, c_mid, 1) for _ in range(self.num_subsets)])
        self.v_convs = nn.ModuleList([nn.Conv2d(c_in, c_out, 1) for _ in range(self.num_subsets)])
        self.bn_g = nn.BatchNorm2d(c_out)

        # Multi-scale temporal branches (k=3, k=5, k=9) matching HD-GCN's MS-TCN block
        c1 = c_out // 4
        c2 = c_out // 4
        c3 = c_out - c1 - c2
        self.t3 = nn.Conv2d(c_out, c1, (3, 1), (stride, 1), (1, 0))
        self.t5 = nn.Conv2d(c_out, c2, (5, 1), (stride, 1), (2, 0))
        self.t9 = nn.Conv2d(c_out, c3, (9, 1), (stride, 1), (4, 0))
        self.bn_t = nn.BatchNorm2d(c_out)
        self.drop = nn.Dropout(dropout)
        self.res = (
            nn.Identity()
            if (c_in == c_out and stride == 1)
            else nn.Sequential(nn.Conv2d(c_in, c_out, 1, (stride, 1)), nn.BatchNorm2d(c_out))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.res(x)
        y = None
        for k in range(self.num_subsets):
            q = self.q_convs[k](x).mean(dim=2)                              # (B, c_mid, V)
            kv = self.k_convs[k](x).mean(dim=2)                             # (B, c_mid, V)
            att = torch.tanh(q.unsqueeze(-1) - kv.unsqueeze(-2)).mean(dim=1)  # (B, V, V)
            a_eff = self.A_prior[k].unsqueeze(0) + self.PA[k].unsqueeze(0) + self.alpha * att
            xk = torch.einsum("nctv,nvw->nctw", self.v_convs[k](x), a_eff)
            y = xk if y is None else (y + xk)
        y = F.gelu(self.bn_g(y))
        y = torch.cat([self.t3(y), self.t5(y), self.t9(y)], dim=1)
        y = self.drop(self.bn_t(y))
        return F.gelu(y + r)


class HDGCN(nn.Module):
    """Controlled 3D HD-GCN Baseline (Lee et al., ICCV 2023 [24]) on identical V=33 3D + conf input."""

    def __init__(self, in_channels: int, num_classes: int, channels=(64, 64, 128, 128, 256), strides=(1, 1, 2, 1, 2)):
        super().__init__()
        a_init = torch.from_numpy(_build_hdgcn_graphs())
        self.bn_in = nn.BatchNorm1d(in_channels * V)
        blocks, c_in = [], in_channels
        for c_out, s in zip(channels, strides):
            blocks.append(HDGCNBlock(c_in, c_out, a_init, stride=s, dropout=0.2))
            c_in = c_out
        self.blocks = nn.ModuleList(blocks)
        self.pool_head = AttentiveTemporalPool(c_in, num_classes, dropout=0.35)

    def forward(self, x: torch.Tensor, conf: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x, conf], dim=1)
        b, c, t, v = x.shape
        x = self.bn_in(x.permute(0, 1, 3, 2).reshape(b, c * v, t)).reshape(b, c, v, t).permute(0, 1, 3, 2)
        for blk in self.blocks:
            x = blk(x)
        z = x.mean(dim=3).transpose(1, 2)
        return self.pool_head(z)


class SKP3D(nn.Module):
    """Controlled 3D Structured Keypoint Pooling Baseline (SKP, Hachiuma et al., CVPR 2023 [27]).
    PointNet-style unordered point-cloud encoder with semantic joint embeddings, frame-level
    local-to-global point refinement, structured max+avg keypoint pooling, and temporal pyramid.
    """

    def __init__(self, in_channels: int, num_classes: int, dim: int = 128, dropout: float = 0.25, t_frames: int = T_FRAMES):
        super().__init__()
        self.kp_emb = nn.Embedding(V, 32)
        self.point_mlp1 = nn.Sequential(
            nn.Linear(in_channels + 1 + 32, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
        )
        # PointNet local-to-global refinement concatenating per-keypoint feature with frame-level pooled context
        self.point_mlp2 = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(dim, dim),
        )
        # Structured frame-level keypoint pooling (max + mean -> frame descriptor)
        self.frame_proj = nn.Sequential(
            nn.Linear(2 * dim, dim),
            nn.LayerNorm(dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        # Lightweight 3-stage temporal conv pyramid (standard SKP clip-level temporal aggregation)
        self.temp_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(dim, dim, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            for k in (3, 5, 5)
        ])
        self.pool_head = AttentiveTemporalPool(dim, num_classes, dropout=0.35)
        self.register_buffer("kp_ids", torch.arange(V, dtype=torch.long))
        self.register_buffer("t_norm", torch.linspace(-1.0, 1.0, t_frames).view(1, t_frames, 1, 1))

    def forward(self, x: torch.Tensor, conf: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, T, V), conf: (B, 1, T, V)
        b, _, t, v = x.shape
        pts = torch.cat([x, conf], dim=1).permute(0, 2, 3, 1)                # (B, T, V, C+1)
        if t == self.t_norm.shape[1]:
            t_feat = self.t_norm.expand(b, t, v, 1)
        else:
            t_feat = torch.linspace(-1.0, 1.0, t, device=x.device, dtype=x.dtype).view(1, t, 1, 1).expand(b, t, v, 1)
        kp_feat = self.kp_emb(self.kp_ids[:v]).view(1, 1, v, -1).expand(b, t, v, -1)
        h = self.point_mlp1(torch.cat([pts, t_feat, kp_feat], dim=-1))      # (B, T, V, D)
        ctx = h.max(dim=2, keepdim=True).values.expand_as(h)
        h = h + self.point_mlp2(torch.cat([h, ctx], dim=-1))                # local-to-global refinement
        f_max = h.max(dim=2).values
        f_mean = h.mean(dim=2)
        z = self.frame_proj(torch.cat([f_max, f_mean], dim=-1)) + f_max     # (B, T, D)
        zt = z.transpose(1, 2)
        for tb in self.temp_blocks:
            zt = zt + tb(zt)
        return self.pool_head(zt.transpose(1, 2))


VARIANTS = {
    "B_img2D_flat":     {"arch": "sthka", "coords": "image2d", "hierarchy": False, "vis_gate": False, "kin_mode": "pos"},
    "A0_2D_flat":       {"arch": "sthka", "coords": "world2d", "hierarchy": False, "vis_gate": False, "kin_mode": "pos"},
    "A1_3D_flat":       {"arch": "sthka", "coords": "world3d", "hierarchy": False, "vis_gate": False, "kin_mode": "pos"},
    "A2_3D_P5":         {"arch": "sthka", "coords": "world3d", "hierarchy": True,  "vis_gate": False, "kin_mode": "pos"},
    "A3_3D_P5_VG":      {"arch": "sthka", "coords": "world3d", "hierarchy": True,  "vis_gate": True,  "kin_mode": "pos"},
    "A4a_bones_vel":    {"arch": "sthka", "coords": "world3d", "hierarchy": True,  "vis_gate": True,  "kin_mode": "bones_vel"},
    "A4b_chest_norect": {"arch": "sthka", "coords": "world3d", "hierarchy": True,  "vis_gate": True,  "kin_mode": "chest_norect"},
    "A4_4D_STHKA_full": {"arch": "sthka", "coords": "world3d", "hierarchy": True,  "vis_gate": True,  "kin_mode": "chest4d"},
    "S_4D_ChestAngle":  {"arch": "sthka", "coords": "world3d", "hierarchy": True,  "vis_gate": True,  "kin_mode": "chest_ang"},
    "S_4D_Bone":        {"arch": "sthka", "coords": "world3d", "hierarchy": True,  "vis_gate": True,  "kin_mode": "bone3d"},
    "S_4D_Motion":      {"arch": "sthka", "coords": "world3d", "hierarchy": True,  "vis_gate": True,  "kin_mode": "motion4d"},
    "A5_4D_STHKA_MS":   {"arch": "ensemble", "coords": "world3d",
                         "members": ["A3_3D_P5_VG", "A4_4D_STHKA_full", "S_4D_ChestAngle", "S_4D_Bone", "S_4D_Motion"]},
    "B_STGCN_3D":       {"arch": "stgcn", "coords": "world3d"},
    "B_HDGCN_3D":       {"arch": "hdgcn", "coords": "world3d"},
    "B_SKP_3D":         {"arch": "skp3d", "coords": "world3d"},
}


def build_model(cfg: dict, num_classes: int) -> nn.Module:
    in_c = 3 if cfg["coords"] == "world3d" else 2
    if cfg["arch"] == "stgcn":
        return STGCN(in_c + 1, num_classes)
    if cfg["arch"] == "hdgcn":
        return HDGCN(in_c + 1, num_classes)
    if cfg["arch"] == "skp3d":
        return SKP3D(in_c + 1, num_classes)
    return FourDSTHKA(in_c, num_classes, cfg["hierarchy"], cfg["vis_gate"], cfg.get("kin_mode", "pos"))


def _flip_batch(world: torch.Tensor, img: torch.Tensor, conf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    perm = torch.tensor(FLIP_PERM, device=world.device)
    w = world[:, :, :, perm].clone()
    i = img[:, :, :, perm].clone()
    c = conf[:, :, :, perm].clone()
    w[:, 0] = -w[:, 0]
    i[:, 0] = -i[:, 0]
    return w, i, c


def _temporal_crop_batch(x: torch.Tensor, start: int, end: int) -> torch.Tensor:
    b, c, t, v = x.shape
    sub = x[:, :, start:end, :]
    sub = sub.permute(0, 1, 3, 2).reshape(b * c * v, 1, end - start)
    res = F.interpolate(sub, size=t, mode="linear", align_corners=True)
    return res.reshape(b, c, v, t).permute(0, 1, 3, 2)


def augment(world: torch.Tensor, img: torch.Tensor, conf: torch.Tensor, is_3d: bool,
            max_yaw_deg: float = 25.0, max_pitch_deg: float = 8.0, max_roll_2d_deg: float = 8.0,
            jitter: float = 0.010):
    b, _, t, _ = world.shape
    device = world.device
    world, img, conf = world.clone(), img.clone(), conf.clone()

    flip = torch.rand(b, device=device) < 0.5
    if flip.any():
        wf, imf, cf = _flip_batch(world[flip], img[flip], conf[flip])
        world[flip], img[flip], conf[flip] = wf, imf, cf

    if t >= 12 and torch.rand(1, device=device).item() < 0.6:
        crop_len = int(round(t * (0.75 + 0.25 * torch.rand(1, device=device).item())))
        crop_len = max(8, min(t, crop_len))
        if crop_len < t:
            s0 = int(torch.randint(0, t - crop_len + 1, (1,), device=device).item())
            world = _temporal_crop_batch(world, s0, s0 + crop_len)
            img = _temporal_crop_batch(img, s0, s0 + crop_len)
            conf = _temporal_crop_batch(conf, s0, s0 + crop_len)

    if is_3d:
        th_y = (torch.rand(b, device=device) * 2 - 1) * math.radians(max_yaw_deg)
        cy, sy = torch.cos(th_y)[:, None, None], torch.sin(th_y)[:, None, None]
        x, y, z = world[:, 0], world[:, 1], world[:, 2]
        x, z = cy * x + sy * z, -sy * x + cy * z

        th_p = (torch.rand(b, device=device) * 2 - 1) * math.radians(max_pitch_deg)
        cp, sp = torch.cos(th_p)[:, None, None], torch.sin(th_p)[:, None, None]
        y, z = cp * y - sp * z, sp * y + cp * z
        world = torch.stack([x, y, z], dim=1)
    else:
        th_r = (torch.rand(b, device=device) * 2 - 1) * math.radians(max_roll_2d_deg)
        cr, sr = torch.cos(th_r)[:, None, None], torch.sin(th_r)[:, None, None]
        wx, wy = world[:, 0], world[:, 1]
        world = torch.stack([cr * wx - sr * wy, sr * wx + cr * wy, world[:, 2]], dim=1)
        ix, iy = img[:, 0], img[:, 1]
        img = torch.stack([cr * ix - sr * iy, sr * ix + cr * iy], dim=1)

    scale = (0.88 + 0.24 * torch.rand(b, 1, 1, 1, device=device))
    world = world * scale + jitter * torch.randn_like(world)
    img = img * scale + jitter * torch.randn_like(img)

    occ_mask = (torch.rand(b, 1, 1, V, device=device) < 0.06)
    if occ_mask.any():
        conf = torch.where(occ_mask, conf * 0.1, conf)
    return world, img, conf


def select_coords(world: torch.Tensor, img: torch.Tensor, coords: str) -> torch.Tensor:
    if coords == "world3d":
        return world
    if coords == "world2d":
        return world[:, :2]
    return img


# =============================================================================
# 4. Training (AdamW, Warmup+Cosine, Mixup, EMA, Validation-only selection, 4-view TTA)
# =============================================================================
@dataclass
class TrainCfg:
    epochs: int = 120
    batch_size: int = 16
    lr: float = 1.5e-3
    weight_decay: float = 2e-2
    warmup_epochs: int = 5
    patience: int = 25
    augment: bool = True
    label_smoothing: float = 0.1
    class_weight_power: float = 0.5
    mixup_alpha: float = 0.4
    mixup_prob: float = 0.5
    ema_decay: float = 0.99
    use_tta: bool = True


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _to(data: dict, ids: np.ndarray, device: str):
    return (torch.from_numpy(data["world"][ids]).to(device), torch.from_numpy(data["img"][ids]).to(device),
            torch.from_numpy(data["conf"][ids]).to(device), torch.from_numpy(data["y"][ids]).to(device))


def _train_class_weights(y_train: np.ndarray, num_classes: int, power: float, device: str) -> torch.Tensor | None:
    if power <= 0:
        return None
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    w = np.where(counts > 0, (len(y_train) / (num_classes * np.maximum(counts, 1.0))) ** power, 0.0)
    nz = w[counts > 0]
    if len(nz):
        w = w / nz.mean()
    return torch.tensor(w, dtype=torch.float32, device=device)


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema_model.parameters(), model.parameters()):
            ep.mul_(decay).add_(mp, alpha=1.0 - decay)
        for eb, mb in zip(ema_model.buffers(), model.buffers()):
            eb.copy_(mb)


def _eval_split(model, data, idx, cfg, device, num_classes, use_tta=False):
    probs = predict(model, data, idx, cfg, device, use_tta=use_tta)
    y = data["y"][idx]
    eps = 1e-7
    loss = float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], eps, 1.0))))
    pred = probs.argmax(1)
    acc = float((pred == y).mean())
    mf1 = macro_f1(y, pred, num_classes)
    return loss, acc, mf1, probs


def fit(cfg, data, tr_idx, va_idx, tcfg, device, num_classes, seed):
    set_seed(seed)
    model = build_model(cfg, num_classes).to(device)
    ema_model = copy.deepcopy(model)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)

    def lr_lambda(ep_zero: int) -> float:
        if ep_zero < tcfg.warmup_epochs:
            return float(ep_zero + 1) / float(max(1, tcfg.warmup_epochs))
        prog = (ep_zero - tcfg.warmup_epochs) / float(max(1, tcfg.epochs - tcfg.warmup_epochs))
        return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    class_w = _train_class_weights(data["y"][tr_idx], num_classes, tcfg.class_weight_power, device)
    rng = np.random.default_rng(seed)
    is_3d = cfg["coords"] == "world3d"

    best_score, best_state, best_epoch, wait, hist = -1e9, None, 0, 0, []
    for ep in range(1, tcfg.epochs + 1):
        model.train()
        order = rng.permutation(len(tr_idx))
        tot_loss, correct = 0.0, 0
        for s in range(0, len(tr_idx), tcfg.batch_size):
            ids = tr_idx[order[s:s + tcfg.batch_size]]
            world, img, conf, y = _to(data, ids, device)
            if tcfg.augment:
                world, img, conf = augment(world, img, conf, is_3d=is_3d)
            x = select_coords(world, img, cfg["coords"])

            use_mix = (tcfg.mixup_alpha > 0 and len(ids) >= 4 and rng.random() < tcfg.mixup_prob)
            if use_mix:
                lam = float(rng.beta(tcfg.mixup_alpha, tcfg.mixup_alpha))
                perm = torch.randperm(len(ids), device=device)
                x = lam * x + (1.0 - lam) * x[perm]
                conf = lam * conf + (1.0 - lam) * conf[perm]
                y_b = y[perm]
                logits = model(x, conf)
                loss = (lam * F.cross_entropy(logits, y, weight=class_w, label_smoothing=tcfg.label_smoothing)
                        + (1.0 - lam) * F.cross_entropy(logits, y_b, weight=class_w, label_smoothing=tcfg.label_smoothing))
            else:
                logits = model(x, conf)
                loss = F.cross_entropy(logits, y, weight=class_w, label_smoothing=tcfg.label_smoothing)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            _update_ema(ema_model, model, tcfg.ema_decay if ep > tcfg.warmup_epochs else 0.90)
            tot_loss += loss.item() * len(ids)
            correct += int((logits.argmax(1) == y).sum())

        sched.step()
        trl, tra = tot_loss / len(tr_idx), correct / len(tr_idx)
        val_r, vaa_r, vf1_r, _ = _eval_split(model, data, va_idx, cfg, device, num_classes, use_tta=False)
        val_e, vaa_e, vf1_e, _ = _eval_split(ema_model, data, va_idx, cfg, device, num_classes, use_tta=False)
        score_r = 0.45 * vaa_r + 0.45 * vf1_r - 0.10 * val_r
        score_e = 0.45 * vaa_e + 0.45 * vf1_e - 0.10 * val_e
        if score_e >= score_r:
            cand_model, cand_score, val, vaa, vf1 = ema_model, score_e, val_e, vaa_e, vf1_e
        else:
            cand_model, cand_score, val, vaa, vf1 = model, score_r, val_r, vaa_r, vf1_r

        hist.append({"epoch": ep, "train_loss": trl, "train_acc": tra, "val_loss": val,
                     "val_acc": vaa, "val_f1": vf1, "lr": opt.param_groups[0]["lr"]})
        if cand_score > best_score + 1e-4:
            best_score, best_epoch, wait = cand_score, ep, 0
            best_state = copy.deepcopy(cand_model.state_dict())
        else:
            wait += 1
            if ep >= 20 and wait >= tcfg.patience:
                break

    model.load_state_dict(best_state)
    return model, hist, best_epoch


@torch.no_grad()
def predict(model, data, idx, cfg, device, batch_size=64, use_tta=False):
    model.eval()
    out = []
    for s in range(0, len(idx), batch_size):
        world, img, conf, _ = _to(data, idx[s:s + batch_size], device)
        views = [(world, img, conf)]
        if use_tta:
            wf, imf, cf = _flip_batch(world, img, conf)
            views.append((wf, imf, cf))
            t = world.shape[2]
            if t >= 12:
                m = max(1, t // 16)
                wc = _temporal_crop_batch(world, m, t - m)
                ic = _temporal_crop_batch(img, m, t - m)
                cc = _temporal_crop_batch(conf, m, t - m)
                views.append((wc, ic, cc))
                views.append(_flip_batch(wc, ic, cc))
        p_sum = None
        for wv, iv, cv in views:
            probs = torch.softmax(model(select_coords(wv, iv, cfg["coords"]), cv), dim=1)
            p_sum = probs if p_sum is None else (p_sum + probs)
        out.append((p_sum / len(views)).cpu().numpy())
    return np.concatenate(out)


@torch.no_grad()
def measure_latency_ms(model, cfg, device, n_runs=100):
    model.eval()
    c = 3 if cfg["coords"] == "world3d" else 2
    x, conf = torch.randn(1, c, T_FRAMES, V, device=device), torch.rand(1, 1, T_FRAMES, V, device=device)
    for _ in range(10):
        model(x, conf)
    times = []
    for _ in range(n_runs):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        model(x, conf)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times))


def _fit_val_ensemble_weights(val_prob_list: list[np.ndarray], y_val: np.ndarray, num_classes: int) -> np.ndarray:
    m = len(val_prob_list)
    rng = np.random.default_rng(42)
    candidates = [np.ones(m) / m] + [np.eye(m)[i] for i in range(m)]
    for i in range(m):
        for j in range(i + 1, m):
            w = np.zeros(m)
            w[i] = w[j] = 0.5
            candidates.append(w)
    for _ in range(1500):
        candidates.append(rng.dirichlet(np.ones(m) * 1.2))
    best_w, best_score = candidates[0], -1e9
    eps = 1e-7
    for w in candidates:
        p = sum(wi * pi for wi, pi in zip(w, val_prob_list))
        pred = p.argmax(1)
        acc = float((pred == y_val).mean())
        mf1 = macro_f1(y_val, pred, num_classes)
        nll = float(-np.mean(np.log(np.clip(p[np.arange(len(y_val)), y_val], eps, 1.0))))
        score = 0.45 * acc + 0.45 * mf1 - 0.10 * nll
        if score > best_score:
            best_score, best_w = score, w
    return best_w.astype(np.float32)


# =============================================================================
# 5. Leakage-free splits & cached experiment runner
# =============================================================================
def _sgkf(n_splits, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def make_runs(y, groups, protocol="kfold", n_folds=5, seeds=(0,), val_frac=0.15):
    idx_all = np.arange(len(y))
    if protocol == "kfold":
        splits = list(_sgkf(n_folds, seeds[0]).split(idx_all, y, groups))
        seed_list = [seeds[0]] * len(splits)
    else:
        trval, te = next(_sgkf(5, 0).split(idx_all, y, groups))
        splits = [(trval, te)] * len(seeds)
        seed_list = list(seeds)
    runs = []
    for r, ((trval, te), seed) in enumerate(zip(splits, seed_list)):
        n_val_splits = max(2, int(round(1 / val_frac)))
        tr_rel, va_rel = next(_sgkf(n_val_splits, seed).split(trval, y[trval], groups[trval]))
        runs.append({"run": r, "train": trval[tr_rel], "val": trval[va_rel], "test": te, "seed": int(seed)})
    return runs


def run_experiment(data, variants, runs, tcfg, device, out_dir, num_classes, log=print):
    out_dir = Path(out_dir)
    needed = {}
    ensembles = {}
    for name, cfg in variants.items():
        if cfg["arch"] == "ensemble":
            ensembles[name] = cfg
            for m in cfg["members"]:
                if m not in needed and m in VARIANTS:
                    needed[m] = VARIANTS[m]
        else:
            needed[name] = cfg

    for name, cfg in needed.items():
        for run in runs:
            f = out_dir / "runs" / name / f"run{run['run']}.npz"
            if f.exists():
                log(f"[skip] {name} run {run['run']} (cached)")
                continue
            t0 = time.time()
            model, hist, best_ep = fit(cfg, data, run["train"], run["val"], tcfg, device, num_classes, run["seed"])
            val_probs = predict(model, data, run["val"], cfg, device, use_tta=tcfg.use_tta)
            probs = predict(model, data, run["test"], cfg, device, use_tta=tcfg.use_tta)
            acc = float((probs.argmax(1) == data["y"][run["test"]]).mean())
            f.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), f.with_suffix(".pt"))
            np.savez(f, test=run["test"], val=run["val"], probs=probs, val_probs=val_probs,
                     best_epoch=best_ep, history=json.dumps(hist),
                     n_params=sum(p.numel() for p in model.parameters()),
                     latency_ms=measure_latency_ms(model, cfg, device) if run["run"] == 0 else np.nan)
            log(f"{name:18s} run {run['run']}: test acc {acc:.4f} | best ep {best_ep:3d} | {time.time() - t0:.0f}s")

    for name, cfg in ensembles.items():
        members = cfg["members"]
        for run in runs:
            f = out_dir / "runs" / name / f"run{run['run']}.npz"
            if f.exists():
                log(f"[skip] {name} run {run['run']} (cached)")
                continue
            val_ps, test_ps, tot_params, tot_lat = [], [], 0, 0.0
            base_hist, base_ep = [], 0
            for m in members:
                mf = out_dir / "runs" / m / f"run{run['run']}.npz"
                with np.load(mf, allow_pickle=False) as d:
                    val_ps.append(d["val_probs"])
                    test_ps.append(d["probs"])
                    tot_params += int(d["n_params"])
                    if run["run"] == 0 and np.isfinite(float(d["latency_ms"])):
                        tot_lat += float(d["latency_ms"])
                    if m == members[0]:
                        base_hist = json.loads(str(d["history"]))
                        base_ep = int(d["best_epoch"])
            w = _fit_val_ensemble_weights(val_ps, data["y"][run["val"]], num_classes)
            probs = sum(wi * pi for wi, pi in zip(w, test_ps))
            val_probs = sum(wi * pi for wi, pi in zip(w, val_ps))
            acc = float((probs.argmax(1) == data["y"][run["test"]]).mean())
            f.parent.mkdir(parents=True, exist_ok=True)
            np.savez(f, test=run["test"], val=run["val"], probs=probs, val_probs=val_probs,
                     weights=w, best_epoch=base_ep, history=json.dumps(base_hist),
                     n_params=tot_params, latency_ms=tot_lat if run["run"] == 0 else np.nan)
            w_str = ",".join(f"{wi:.2f}" for wi in w)
            log(f"{name:18s} run {run['run']}: test acc {acc:.4f} | val-weights [{w_str}]")


# =============================================================================
# 6. Evaluation and statistics
# =============================================================================
def wilson_ci(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def mcnemar_exact(y, pred_a, pred_b) -> dict:
    from scipy.stats import binomtest

    a_ok, b_ok = pred_a == y, pred_b == y
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": float(p)}


def macro_f1(y, pred, k):
    from sklearn.metrics import f1_score
    return float(f1_score(y, pred, average="macro", labels=list(range(k)), zero_division=0))


def paired_bootstrap(y, pred_a, pred_b, k, n_boot=2000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y)
    d_acc, d_f1 = [], []
    for _ in range(n_boot):
        s = rng.integers(0, n, n)
        d_acc.append((pred_b[s] == y[s]).mean() - (pred_a[s] == y[s]).mean())
        d_f1.append(macro_f1(y[s], pred_b[s], k) - macro_f1(y[s], pred_a[s], k))
    q = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]  # noqa: E731
    return {"acc_diff_ci": q(d_acc), "macro_f1_diff_ci": q(d_f1)}


def load_variant_runs(out_dir, name):
    runs = []
    for f in sorted((Path(out_dir) / "runs" / name).glob("run*.npz"), key=lambda p: int(p.stem[3:])):
        with np.load(f, allow_pickle=False) as d:
            runs.append({"test": d["test"], "probs": d["probs"], "best_epoch": int(d["best_epoch"]),
                         "history": json.loads(str(d["history"])), "n_params": int(d["n_params"]),
                         "latency_ms": float(d["latency_ms"])})
    return runs


def summarize(data, variant_names, out_dir, class_names, protocol, baseline="A0_2D_flat", proposed=None):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    if proposed is None:
        proposed = "A5_4D_STHKA_MS" if "A5_4D_STHKA_MS" in variant_names else "A4_4D_STHKA_full"

    y_all, k = data["y"], len(class_names)
    res = {"protocol": protocol, "class_names": class_names, "n_clips": int(len(y_all)),
           "class_counts": {c: int((y_all == i).sum()) for i, c in enumerate(class_names)}, "variants": {}}
    pooled_pred = {}
    for name in variant_names:
        runs = load_variant_runs(out_dir, name)
        if not runs:
            continue
        per_run_acc = [float((r["probs"].argmax(1) == y_all[r["test"]]).mean()) for r in runs]
        per_run_f1 = [macro_f1(y_all[r["test"]], r["probs"].argmax(1), k) for r in runs]
        if protocol == "kfold":
            pred = np.full(len(y_all), -1)
            for r in runs:
                pred[r["test"]] = r["probs"].argmax(1)
            idx = np.where(pred >= 0)[0]
        else:
            idx, pred = runs[0]["test"], np.full(len(y_all), -1)
            pred[idx] = runs[0]["probs"].argmax(1)
        y, p = y_all[idx], pred[idx]
        n_ok = int((y == p).sum())
        prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=list(range(k)), zero_division=0)
        lo, hi = wilson_ci(n_ok, len(y))
        res["variants"][name] = {
            "n_test": int(len(y)), "correct": n_ok, "accuracy": n_ok / len(y), "wilson95": [lo, hi],
            "macro_precision": float(prec.mean()), "macro_recall": float(rec.mean()), "macro_f1": float(f1.mean()),
            "per_class": {c: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]), "support": int(sup[i])}
                          for i, c in enumerate(class_names)},
            "confusion_matrix": confusion_matrix(y, p, labels=list(range(k))).tolist(),
            "acc_per_run": per_run_acc, "acc_mean": float(np.mean(per_run_acc)), "acc_std": float(np.std(per_run_acc)),
            "macro_f1_per_run": per_run_f1, "macro_f1_mean": float(np.mean(per_run_f1)), "macro_f1_std": float(np.std(per_run_f1)),
            "best_epochs": [r["best_epoch"] for r in runs], "n_params": runs[0]["n_params"],
            "latency_ms_per_clip": runs[0]["latency_ms"],
        }
        pooled_pred[name] = (idx, pred)

    if baseline in pooled_pred and proposed in pooled_pred:
        idx = np.intersect1d(pooled_pred[baseline][0], pooled_pred[proposed][0])
        y, pa, pb = y_all[idx], pooled_pred[baseline][1][idx], pooled_pred[proposed][1][idx]
        res["comparison"] = {"baseline": baseline, "proposed": proposed, "n_paired": int(len(idx)),
                             "mcnemar": mcnemar_exact(y, pa, pb), **paired_bootstrap(y, pa, pb, k)}
        res["mcnemar_vs_proposed"] = {n: mcnemar_exact(y_all[np.intersect1d(pooled_pred[n][0], idx)],
                                                       pooled_pred[n][1][np.intersect1d(pooled_pred[n][0], idx)],
                                                       pooled_pred[proposed][1][np.intersect1d(pooled_pred[n][0], idx)])
                                      for n in pooled_pred if n != proposed}
    res["pose_extraction_seconds_per_clip"] = {"median": float(np.median(data["extract_seconds"])),
                                               "mean": float(np.mean(data["extract_seconds"]))}
    return res


def results_markdown(res: dict, qc: list[dict] | None = None) -> str:
    cn = res["class_names"]
    lines = [f"# 4D-ST-HKA v3.1 (Chest-Degrees + Front/Back + 1-DoF/3-DoF Angles) results ({res['protocol']}, N = {res['n_clips']} clips)", ""]
    if qc is not None:
        lines += ["## Table I - dataset after single-person QC", "", "| Class | Downloaded | Kept | Dropped |", "| :-- | --: | --: | --: |"]
        for c in cn:
            rows = [q for q in qc if q["cls"] == c]
            kept = sum(q["kept"] for q in rows)
            lines.append(f"| {c} | {len(rows)} | {kept} | {len(rows) - kept} |")
        lines.append("")
    lines += ["## Main results (pooled test predictions)", "",
              "| Variant | Correct / N | Accuracy | 95% Wilson CI | Macro-F1 | Acc mean +- std over runs | Params | Latency ms/clip (model only) |",
              "| :-- | --: | --: | :-- | --: | :-- | --: | --: |"]
    for n, v in res["variants"].items():
        lines.append(f"| {n} | {v['correct']} / {v['n_test']} | {v['accuracy']:.2%} | [{v['wilson95'][0]:.2%}, {v['wilson95'][1]:.2%}] | "
                     f"{v['macro_f1']:.2%} | {v['acc_mean']:.2%} +- {v['acc_std']:.2%} | {v['n_params']:,} | {v['latency_ms_per_clip']:.2f} |")
    if "comparison" in res:
        c = res["comparison"]
        m = c["mcnemar"]
        lines += ["", f"## {c['proposed']} vs {c['baseline']} (paired, N = {c['n_paired']})", "",
                  f"- McNemar exact: baseline right / proposed wrong = {m['a_right_b_wrong']}, baseline wrong / proposed right = {m['a_wrong_b_right']}, p = {m['p_value']:.4g}",
                  f"- Accuracy difference 95% bootstrap CI: [{c['acc_diff_ci'][0]:+.2%}, {c['acc_diff_ci'][1]:+.2%}]",
                  f"- Macro-F1 difference 95% bootstrap CI: [{c['macro_f1_diff_ci'][0]:+.2%}, {c['macro_f1_diff_ci'][1]:+.2%}]"]
    lines += ["", "## Per-class F1", "", "| Variant | " + " | ".join(cn) + " |", "| :-- | " + " | ".join(["--:"] * len(cn)) + " |"]
    for n, v in res["variants"].items():
        lines.append(f"| {n} | " + " | ".join(f"{v['per_class'][c]['f1']:.2%}" for c in cn) + " |")
    if "HighKick" in cn and "SideKick" in cn:
        hi, si = cn.index("HighKick"), cn.index("SideKick")
        lines += ["", "## Diagnostic: 5-class accuracy if HighKick + SideKick are merged into Kicking", ""]
        for n, v in res["variants"].items():
            cm = np.array(v["confusion_matrix"])
            corr5 = cm.trace() + cm[hi, si] + cm[si, hi]
            lines.append(f"- `{n}`: {corr5}/{cm.sum()} = **{corr5 / cm.sum():.2%}**")
    pe = res["pose_extraction_seconds_per_clip"]
    lines += ["", f"MediaPipe pose extraction: median {pe['median']:.2f} s per clip (not included in model latency)."]
    return "\n".join(lines) + "\n"


# =============================================================================
# 7. Figures (regenerated from real predictions)
# =============================================================================
def make_figures(res: dict, out_dir, fig_dir, baseline="A0_2D_flat", proposed=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    cn, vs = res["class_names"], res["variants"]
    if proposed is None:
        proposed = "A5_4D_STHKA_MS" if "A5_4D_STHKA_MS" in vs else "A4_4D_STHKA_full"
    curve_prop = "A4_4D_STHKA_full" if "A4_4D_STHKA_full" in vs else proposed
    saved = []

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    pretty = {baseline: "2D ST-HKA (A0)", curve_prop: "A4 (1-Stream Core)"}
    for name, col in ((baseline, "#DC2626"), (curve_prop, "#15803D")):
        runs = load_variant_runs(out_dir, name)
        if not runs:
            continue
        h = runs[0]["history"]
        ep = [r["epoch"] for r in h]
        lbl = pretty.get(name, name)
        a1.plot(ep, [r["train_loss"] for r in h], color=col, ls="--", label=f"{lbl} train")
        a1.plot(ep, [r["val_loss"] for r in h], color=col, label=f"{lbl} val")
        a2.plot(ep, [100 * r["val_acc"] for r in h], color=col, label=f"{lbl} val")
        a1.axvline(runs[0]["best_epoch"], color=col, ls=":", lw=1.2, label=f"{lbl} best (ep. {runs[0]['best_epoch']})")
    a1.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="(a) Loss (Fold 0)")
    a2.set(xlabel="Epoch", ylabel="Validation accuracy (%)", title="(b) Validation accuracy (Fold 0)")
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.legend(fontsize=7.5)
    fig.tight_layout()
    saved.append(fig_dir / "fig5_training_curves_real.png")
    fig.savefig(saved[-1], dpi=300)
    plt.close(fig)

    pair = [n for n in (baseline, proposed) if n in vs]
    if pair:
        fig, axes = plt.subplots(1, len(pair), figsize=(6.8 * len(pair), 5.6))
        axes = np.atleast_1d(axes)
        for ax, name, cmap in zip(axes, pair, ("Oranges", "Blues")):
            cm = np.array(vs[name]["confusion_matrix"])
            ax.imshow(cm, cmap=cmap)
            for i in range(len(cn)):
                for j in range(len(cn)):
                    pct = 100 * cm[i, j] / max(cm[i].sum(), 1)
                    ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center", va="center", fontsize=8,
                            color="white" if cm[i, j] > cm.max() * 0.6 else "black")
            ax.set_xticks(range(len(cn)), cn, rotation=30, ha="right", fontsize=8)
            ax.set_yticks(range(len(cn)), cn, fontsize=8)
            ax.set(xlabel="Predicted", ylabel="Ground truth",
                   title=f"{name}\nAccuracy {vs[name]['accuracy']:.2%} ({vs[name]['correct']}/{vs[name]['n_test']})")
        fig.tight_layout()
        saved.append(fig_dir / "fig6_confusion_matrix_real.png")
        fig.savefig(saved[-1], dpi=300)
        plt.close(fig)

    names = [n for n in vs if not n.startswith("S_")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.5, 4.6))
    w = 0.8 / max(len(names), 1)
    for i, name in enumerate(names):
        a1.bar(np.arange(len(cn)) + i * w, [100 * vs[name]["per_class"][c]["f1"] for c in cn], w, label=name)
    a1.set_xticks(np.arange(len(cn)) + w * (len(names) - 1) / 2, cn, rotation=20)
    a1.set(ylabel="F1 (%)", title="(a) Per-class F1")
    a1.legend(fontsize=7)
    acc = [100 * vs[n]["accuracy"] for n in names]
    err = [[100 * (vs[n]["accuracy"] - vs[n]["wilson95"][0]) for n in names],
           [100 * (vs[n]["wilson95"][1] - vs[n]["accuracy"]) for n in names]]
    a2.bar(names, acc, yerr=err, capsize=4, color=["#16A34A" if n == proposed else "#94A3B8" for n in names])
    for i, n in enumerate(names):
        top = 100 * vs[n]["wilson95"][1]
        a2.text(i, top + 1.5, f"{acc[i]:.1f}%", ha="center", va="bottom", fontsize=8)
    a2.set(ylabel="Accuracy (%) with 95% Wilson CI", title="(b) Accuracy by variant", ylim=(0, 108))
    a2.tick_params(axis="x", rotation=30)
    for a in (a1, a2):
        a.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    saved.append(fig_dir / "fig7_classwise_and_variants_real.png")
    fig.savefig(saved[-1], dpi=300)
    plt.close(fig)

    chain = [n for n in names if n.startswith("A")]
    if chain:
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        means = [100 * vs[n]["acc_mean"] for n in chain]
        stds = [100 * vs[n]["acc_std"] for n in chain]
        ax.bar(chain, means, yerr=stds, capsize=4, color=["#16A34A" if n == proposed else "#3B82F6" for n in chain])
        for i, (m, sd) in enumerate(zip(means, stds)):
            ax.text(i, m + sd + 1.5, f"{m:.1f}", ha="center", va="bottom", fontsize=8)
        ax.set(ylabel="Accuracy (%) mean +- std over runs", title="Ablation Chain (A0 -> A5)", ylim=(0, 108))
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        saved.append(fig_dir / "fig8b_ablation_real.png")
        fig.savefig(saved[-1], dpi=300)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for n in names:
        ax.scatter(vs[n]["latency_ms_per_clip"], 100 * vs[n]["accuracy"], s=60)
        ax.annotate(n, (vs[n]["latency_ms_per_clip"], 100 * vs[n]["accuracy"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax.set(xlabel="Model latency per 60-frame clip (ms, measured)", ylabel="Accuracy (%)", title="Accuracy vs. measured latency")
    ax.margins(x=0.22, y=0.14)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    saved.append(fig_dir / "fig_acc_vs_latency_real.png")
    fig.savefig(saved[-1], dpi=300)
    plt.close(fig)
    return [str(s) for s in saved]



# =============================================================================
# 8. Tier-2 Reviewer Audit Utilities (Zero-Retrain Stream Weights & Occlusion)
# =============================================================================
@torch.no_grad()
def _corrupt_test_batch_occlusion(world: torch.Tensor, conf: torch.Tensor, drop_rate: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if drop_rate <= 0.0:
        return world, conf
    gen = torch.Generator(device="cpu").manual_seed(seed)
    b, _, t, v = world.shape
    mask = (torch.rand((b, 1, t, v), generator=gen) < drop_rate).to(world.device)
    spike = (torch.randn((b, 1, t, v), generator=gen) * 0.75 + 1.5).to(world.device)
    w_out = world.clone()
    w_out[:, 2:3] = torch.where(mask, w_out[:, 2:3] + spike, w_out[:, 2:3])
    c_out = torch.where(mask, torch.full_like(conf, 0.05), conf)
    return w_out, c_out


def audit_tier2_cached(
    data: dict,
    runs: list[dict],
    out_dir: str | Path,
    class_names: list[str],
    device: str,
    drop_rates: tuple[float, ...] = (0.0, 0.10, 0.20, 0.30),
    sweep_variants: tuple[str, ...] = ("A2_3D_P5", "A3_3D_P5_VG", "A4_4D_STHKA_full"),
) -> dict:
    """Zero-retrain Tier-2 audit over cached 5-fold checkpoints.

    1) Reports standalone 5-fold accuracy, Macro-F1, and fold-averaged learned simplex weights
       for every stream inside A5_4D_STHKA_MS.
    2) Evaluates real-clip test-time landmark occlusion stress (depth outlier + low visibility)
       across cached checkpoints of A2_3D_P5, A3_3D_P5_VG, and A4_4D_STHKA_full.
    """
    out_dir = Path(out_dir)
    y_all, k = data["y"], len(class_names)

    # 1. Standalone 5-stream accuracy + fold-averaged learned weights from cached A5 runs
    members = VARIANTS["A5_4D_STHKA_MS"]["members"]
    weights_per_fold = []
    for r in runs:
        a5_f = out_dir / "runs" / "A5_4D_STHKA_MS" / f"run{r['run']}.npz"
        if a5_f.exists():
            with np.load(a5_f, allow_pickle=False) as d:
                if "weights" in d:
                    weights_per_fold.append(d["weights"].astype(float))
    w_mat = np.stack(weights_per_fold, axis=0) if weights_per_fold else np.zeros((1, len(members)))

    five_stream_audit = {}
    for mi, m in enumerate(members):
        m_runs = load_variant_runs(out_dir, m)
        if not m_runs:
            continue
        pred = np.full(len(y_all), -1)
        for r in m_runs:
            pred[r["test"]] = r["probs"].argmax(1)
        idx = np.where(pred >= 0)[0]
        corr = int((pred[idx] == y_all[idx]).sum())
        five_stream_audit[m] = {
            "n_test": int(len(idx)),
            "correct": corr,
            "accuracy": corr / max(len(idx), 1),
            "macro_f1": macro_f1(y_all[idx], pred[idx], k),
            "mean_weight": float(w_mat[:, mi].mean()),
            "std_weight": float(w_mat[:, mi].std()),
            "weights_per_fold": [round(float(x), 4) for x in w_mat[:, mi]],
        }

    # 2. Deterministic real-clip test-time landmark occlusion stress sweep
    real_occlusion_sweep = {}
    for vname in sweep_variants:
        cfg = VARIANTS[vname]
        real_occlusion_sweep[vname] = {}
        for dr in drop_rates:
            pred = np.full(len(y_all), -1)
            for r in runs:
                pt_f = out_dir / "runs" / vname / f"run{r['run']}.pt"
                if not pt_f.exists():
                    continue
                model = build_model(cfg, k).to(device)
                model.load_state_dict(torch.load(pt_f, map_location=device, weights_only=True))
                model.eval()
                te_idx = r["test"]
                w_te, i_te, c_te, _ = _to(data, te_idx, device)
                w_cor, c_cor = _corrupt_test_batch_occlusion(w_te, c_te, dr, seed=1000 + int(dr * 100) + r["run"])
                probs_list = []
                with torch.no_grad():
                    for s in range(0, len(te_idx), 64):
                        x_in = select_coords(w_cor[s:s + 64], i_te[s:s + 64], cfg["coords"])
                        probs_list.append(torch.softmax(model(x_in, c_cor[s:s + 64]), dim=1).cpu().numpy())
                pred[te_idx] = np.concatenate(probs_list, axis=0).argmax(1)
            idx = np.where(pred >= 0)[0]
            corr = int((pred[idx] == y_all[idx]).sum())
            real_occlusion_sweep[vname][f"{int(round(dr * 100))}%"] = {
                "n_test": int(len(idx)),
                "correct": corr,
                "accuracy": corr / max(len(idx), 1),
                "macro_f1": macro_f1(y_all[idx], pred[idx], k),
            }

    return {"five_stream_audit": five_stream_audit, "real_occlusion_sweep": real_occlusion_sweep}
