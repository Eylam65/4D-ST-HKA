"""Local smoke test for 4D-ST-HKA v3.1: verifies Front/Back detection, Chest Degrees, 0..180 deg Joint Angles,
1-DoF Flamingo-Knee Rectification, Anterior Punch Rectification, Mirror Equivariance, Splits, Multi-Stream & Plots."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import fourd_sthka as fs  # noqa: E402

# 1. Exact Front-Facing Pose Test (Chest = 0 deg, front_score > 0.7, 90 deg elbow, 180 deg straight arm, flamingo knee!)
w = torch.zeros(1, 3, 10, fs.V)
w[0, :, :, 11] = torch.tensor([0.20, -0.50, 0.00])[:, None]   # L-Sho (+X viewer-right)
w[0, :, :, 12] = torch.tensor([-0.20, -0.50, 0.00])[:, None]  # R-Sho (-X viewer-left)
w[0, :, :, 23] = torch.tensor([0.15, 0.00, 0.00])[:, None]    # L-Hip
w[0, :, :, 24] = torch.tensor([-0.15, 0.00, 0.00])[:, None]   # R-Hip
w[0, :, :, 0]  = torch.tensor([0.00, -0.70, -0.12])[:, None]  # Nose in front (-Z)
w[0, :, :, 7]  = torch.tensor([0.08, -0.70, 0.00])[:, None]   # L-Ear
w[0, :, :, 8]  = torch.tensor([-0.08, -0.70, 0.00])[:, None]  # R-Ear
# Straight frontal punch on right arm (180 deg elbow: shoulder->elbow->wrist all along -Z!)
w[0, :, :, 14] = torch.tensor([-0.20, -0.50, -0.28])[:, None]
w[0, :, :, 16] = torch.tensor([-0.20, -0.50, -0.56])[:, None]
# 90-degree bent left guard elbow (shoulder -> elbow down -> wrist forward)
w[0, :, :, 13] = torch.tensor([0.20, -0.20, 0.00])[:, None]
w[0, :, :, 15] = torch.tensor([0.20, -0.20, -0.28])[:, None]
# Normal human bent left knee (kneecap protrudes FORWARD -Z = -0.18)
w[0, :, :, 25] = torch.tensor([0.15, 0.40, -0.18])[:, None]
w[0, :, :, 27] = torch.tensor([0.15, 0.80, 0.00])[:, None]
w[0, :, :, 29] = torch.tensor([0.15, 0.85, 0.05])[:, None]    # heel
w[0, :, :, 31] = torch.tensor([0.15, 0.85, -0.15])[:, None]   # toe points forward (-Z)
# Simulated monocular FLAMINGO-KNEE depth flip on low-confidence right knee (protrudes BACKWARD +Z = +0.25!)
w[0, :, :, 26] = torch.tensor([-0.15, 0.40, +0.25])[:, None]
w[0, :, :, 28] = torch.tensor([-0.15, 0.80, 0.00])[:, None]
w[0, :, :, 30] = torch.tensor([-0.15, 0.85, 0.05])[:, None]
w[0, :, :, 32] = torch.tensor([-0.15, 0.85, -0.15])[:, None]

c = torch.ones(1, 1, 10, fs.V) * 0.95
c[0, 0, :, 26] = 0.15  # uncertain depth-flipped flamingo knee!

cf = fs.compute_chest_frame_and_rectify(w, c, rectify=True)
assert abs(float(cf["psi_deg"][0, 5])) < 2.0, f"Front pose should be ~0 deg, got {cf['psi_deg'][0, 5]}"
assert float(cf["front_score"][0, 5]) > 0.75, f"Front pose should have front_score > 0.75, got {cf['front_score'][0, 5]}"
# Check exact 180 deg straight right elbow (14) and 90 deg bent left elbow (13)
r_elb_deg = float(cf["joint_ang_v"][0, 0, 5, 14]) * 180.0
l_elb_deg = float(cf["joint_ang_v"][0, 0, 5, 13]) * 180.0
assert r_elb_deg > 175.0, f"Straight punch elbow should be ~180 deg, got {r_elb_deg:.1f}"
assert abs(l_elb_deg - 90.0) < 3.0, f"90 deg guard elbow should be ~90 deg, got {l_elb_deg:.1f}"
# Check flamingo right knee (26) was flagged (< 0) AND rectified forward (-Z < 0)!
assert float(cf["hinge_valid"][0, 0, 5, 26]) < -0.5, "Flamingo knee should be flagged negative!"
assert float(cf["hinge_valid"][0, 0, 5, 25]) > 0.5, "Normal knee should be valid positive!"
assert float(cf["x_rect"][0, 2, 5, 26]) < -0.10, f"Flamingo knee not rectified forward! z={cf['x_rect'][0, 2, 5, 26]}"

# 2. Exact Back-Facing Pose Test (rotate body 180 deg around Y -> L/R swap X, nose moves to +Z, low face vis!)
w_back = w.clone()
w_back[:, 0] = -w_back[:, 0]
w_back[:, 2] = -w_back[:, 2]
c_back = c.clone()
c_back[:, :, :, fs.FACE_FRONT_IDX] = 0.10  # face hidden on back view
cf_back = fs.compute_chest_frame_and_rectify(w_back, c_back, rectify=True)
assert abs(float(cf_back["psi_deg"][0, 5])) > 175.0, f"Back pose should be ~+-180 deg, got {cf_back['psi_deg'][0, 5]}"
assert float(cf_back["front_score"][0, 5]) < -0.75, f"Back pose should have front_score < -0.75, got {cf_back['front_score'][0, 5]}"

# 3. Exact Mirror-Flip Equivariance Test across ALL new features
torch.manual_seed(0)
w_rand = torch.randn(2, 3, 10, fs.V) * 0.2
w_rand[:, 1, :, [11, 12]] -= 0.6
w_rand[:, 0, :, [11, 23]] += 0.3
w_rand[:, 0, :, [12, 24]] -= 0.3
i_rand = torch.randn(2, 2, 10, fs.V)
c_rand = torch.rand(2, 1, 10, fs.V)
cf_o = fs.compute_chest_frame_and_rectify(w_rand, c_rand, rectify=True)
wf, _, cf_m = fs._flip_batch(w_rand, i_rand, c_rand)
cf_f = fs.compute_chest_frame_and_rectify(wf, cf_m, rectify=True)
perm = torch.tensor(fs.FLIP_PERM)
assert torch.allclose(cf_f["front_score"], cf_o["front_score"], atol=1e-4), "front_score flip invariance failed!"
assert torch.allclose(cf_f["joint_ang_v"], cf_o["joint_ang_v"][:, :, :, perm], atol=1e-4), "joint_ang_v flip failed!"
assert torch.allclose(cf_f["hinge_valid"], cf_o["hinge_valid"][:, :, :, perm], atol=1e-4), "hinge_valid flip failed!"
print(f"Biomechanical math checks PASSED 100%! (Front={cf['front_score'][0,5]:+.2f}/0°, Back={cf_back['front_score'][0,5]:+.2f}/180°, Elb={r_elb_deg:.0f}°/{l_elb_deg:.0f}°, Flamingo-Knee fixed!)")

# 4. End-to-end forward shapes + 3-fold smoke run
rng = np.random.default_rng(0)
classes = ["PunchingBag", "SpeedBag", "TaiChi", "HighKick", "SideKick", "Capoeira"]
n_per, k = 12, len(classes)
y = np.repeat(np.arange(k), n_per)
n = len(y)
world = rng.normal(0, 0.1, (n, 3, fs.T_FRAMES, fs.V)).astype(np.float32)
world[:, 2] += y[:, None, None] * 0.05
data = {
    "world": world,
    "img": rng.normal(0, 0.1, (n, 2, fs.T_FRAMES, fs.V)).astype(np.float32),
    "conf": rng.uniform(0, 1, (n, 1, fs.T_FRAMES, fs.V)).astype(np.float32),
    "y": y.astype(np.int64),
    "groups": np.array([f"g{i // 2}" for i in range(n)]),
    "paths": np.array([f"clip{i}.mp4" for i in range(n)]),
    "extract_seconds": np.full(n, 1.0, np.float32),
}
runs = fs.make_runs(data["y"], data["groups"], "kfold", n_folds=3, seeds=(0,))
run_names = ["B_img2D_flat", "A0_2D_flat", "A1_3D_flat", "A2_3D_P5", "A3_3D_P5_VG",
             "A4_4D_STHKA_full", "A5_4D_STHKA_MS", "B_STGCN_3D", "B_HDGCN_3D", "B_SKP_3D"]
out_dir = Path(tempfile.mkdtemp())
try:
    tcfg = fs.TrainCfg(epochs=1, batch_size=16, patience=2, warmup_epochs=1)
    orig_lat = fs.measure_latency_ms
    fs.measure_latency_ms = lambda m, cfg, dev, n_runs=5: orig_lat(m, cfg, dev, n_runs=5)
    fs.run_experiment(data, {n: fs.VARIANTS[n] for n in run_names}, runs, tcfg, "cpu", out_dir, k)
    res = fs.summarize(data, run_names, out_dir, classes, "kfold")
    assert all(v["n_test"] == n for v in res["variants"].values())
    # Also verify 5-class label mapping, 5-stream ensemble, HD-GCN [24], SKP [27], markdown & figures
    map5 = np.array([0, 1, 2, 3, 3, 4], dtype=np.int64)
    data5 = {**data, "y": map5[data["y"]]}
    runs5 = fs.make_runs(data5["y"], data5["groups"], "kfold", n_folds=3, seeds=(0,))
    out5 = out_dir / "eval5"
    fs.run_experiment(data5, {n: fs.VARIANTS[n] for n in run_names}, runs5, tcfg, "cpu", out5, 5)
    res5 = fs.summarize(data5, run_names, out5, ["PunchingBag", "SpeedBag", "TaiChi", "Kicking", "Capoeira"], "kfold")
    assert all(v["n_test"] == n for v in res5["variants"].values())
    md_out = fs.results_markdown(res5)
    assert "B_HDGCN_3D" in md_out and "B_SKP_3D" in md_out
    figs = fs.make_figures(res5, out5, out5 / "figs")
    assert len(figs) == 5
    for bname in ("B_STGCN_3D", "B_HDGCN_3D", "B_SKP_3D", "A4_4D_STHKA_full", "A5_4D_STHKA_MS"):
        print(f"  {bname:18s}: params={res5['variants'][bname]['n_params']:,} | cpu_ms={res5['variants'][bname]['latency_ms_per_clip']:.2f}")
    print("SMOKE TEST PASSED (v3.3 5-Class + 6-Class + HD-GCN [24] + SKP [27] + 5-Stream A5 OK!)")
finally:
    shutil.rmtree(out_dir, ignore_errors=True)
