#!/usr/bin/env python3
"""Generate the self-contained v2 Colab A100 notebook (`notebooks/Minecraft_3D_SADL_v2_Colab_A100.ipynb`)."""

from __future__ import annotations

import json
from pathlib import Path


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": text.strip().splitlines(keepends=True)}


CELL_0_MD = """
# Minecraft 3D Dynamic v2 × Official `zju3dv/SADL` (`LeWM + SADL + INTACT + Geodesic D_θ`)

Single-GPU **NVIDIA A100 (40GB / 80GB)** notebook pinned to official [`zju3dv/SADL`](https://github.com/zju3dv/SADL) commit `dc19e23622091251d84ce31cf69b6f8c9e5c493c`.

Trains **2 budget-matched arms (`3,000` steps each, global batch `256`, seed `3072`)** on `minecraft_dynamic_v2.h5` (randomized 1–3 obsidian pillars + moving Gold Tower + 3 lighting levels, strict `270 train / 30 val` episode split):
1. `sadl_on_v2` (`SIGReg=0.02`, `SADL=0.01`, `INTACT`)
2. `sadl_off_v2` (`LeWM`: `SIGReg=0.02`, `SADL=0.0`, `INTACT`)

Then trains identical **Geodesic Latent Distance Heads `D_θ(z_a, z_b)`** on frozen train embeddings, calibrates the zero-GPS latent brake strictly on train episodes, computes **Covariance + Scale-Invariant Correlation Rank**, **High-DOF Probes (`steve`, `moved_tower`, `pillars`, `lighting`)**, **Geodesic Spearman `ρ` vs. True A* Path**, and exports everything to `MyDrive/minecraft_sadl_jepa/exports_v2/`.
"""

CELL_1_SETUP = """
# === CELL 1: Mount Drive, clone pinned zju3dv/SADL, check A100 & dataset ===
import os, subprocess, sys, json, time
from pathlib import Path
import torch

from google.colab import drive
drive.mount('/content/drive', force_remount=False)

assert torch.cuda.is_available(), "Select an A100 GPU runtime!"
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"[GPU] {gpu_name} ({vram_gb:.1f} GiB)")

SADL_SHA = "dc19e23622091251d84ce31cf69b6f8c9e5c493c"
SADL_DIR = Path("/content/SADL")
if not SADL_DIR.exists():
    subprocess.run(["git", "clone", "https://github.com/zju3dv/SADL.git", str(SADL_DIR)], check=True)
subprocess.run(["git", "-C", str(SADL_DIR), "checkout", SADL_SHA], check=True)
actual_sha = subprocess.check_output(["git", "-C", str(SADL_DIR), "rev-parse", "HEAD"], text=True).strip()
assert actual_sha == SADL_SHA, f"SHA mismatch: {actual_sha}"
print(f"[OK] Pinned zju3dv/SADL SHA verified: {actual_sha}")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "einops", "timm", "transformers", "h5py"], check=True)
sys.path.insert(0, str(SADL_DIR / "src" / "model"))

DRIVE_ROOT = Path("/content/drive/MyDrive/minecraft_sadl_jepa")
DRIVE_H5_PATH = DRIVE_ROOT / "minecraft_dynamic_v2.h5"
LOCAL_H5_PATH = Path("/content/minecraft_dynamic_v2.h5")
EXPORT_ROOT = DRIVE_ROOT / "exports_v2"
EXPORT_ROOT.mkdir(parents=True, exist_ok=True)
assert DRIVE_H5_PATH.exists(), f"Upload minecraft_dynamic_v2.h5 to {DRIVE_H5_PATH} first!"
import shutil
if not LOCAL_H5_PATH.exists() or LOCAL_H5_PATH.stat().st_size != DRIVE_H5_PATH.stat().st_size:
    t_cp = time.perf_counter()
    print(f"Copying {DRIVE_H5_PATH.name} ({DRIVE_H5_PATH.stat().st_size / (1024**3):.2f} GiB) to Colab NVMe...")
    shutil.copy2(DRIVE_H5_PATH, LOCAL_H5_PATH)
    print(f"[OK] Copied in {time.perf_counter() - t_cp:.1f}s")
H5_PATH = LOCAL_H5_PATH
USE_BF16 = bool(torch.cuda.is_bf16_supported())
AMP_DTYPE = torch.bfloat16 if USE_BF16 else torch.float16
BATCH_SIZE = 256 if vram_gb >= 36 else 128
os.environ["INTACT_CHECKPOINT_PREDICTOR"] = "0"
print(f"[OK] Ready: H5={H5_PATH} | BATCH_SIZE={BATCH_SIZE} | AMP={AMP_DTYPE}")
"""

CELL_2_DATA = """
# === CELL 2: Preload uint8 pixels into Colab RAM + exact boundary-aware dataset ===
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

SEED = 3072
FRAMESKIP = 2
NUM_FRAMES = 8
HISTORY_SIZE = 3
SPAN = NUM_FRAMES * FRAMESKIP  # 16 ticks
GLOBAL_BATCH = 256
TOTAL_STEPS = 3000
AMP_DTYPE = torch.bfloat16

t0 = time.perf_counter()
with h5py.File(H5_PATH, "r") as f:
    EP_LEN = f["ep_len"][:].astype(np.int64)
    EP_OFFSET = f["ep_offset"][:].astype(np.int64)
    ALL_PIXELS = f["pixels"][:]  # uint8 (N, 224, 224, 3) ~7.6 GiB in 83.5 GB Colab RAM
    ALL_ACTIONS = f["action"][:].astype(np.float32)
    ALL_STATES = f["state"][:].astype(np.float32)
    TOWER_POS = f["tower_pos"][:].astype(np.float32)
    PILLARS = f["pillars"][:].astype(np.float32)
    LIGHTING = f["lighting"][:].astype(np.int64)
    POLICY_TYPE = f["policy_type"][:].astype(np.int64)
    CANONICAL_GOALS = f["canonical_goal_pixels"][:]  # uint8 (E, 224, 224, 3)

print(f"[RAM] Preloaded {len(ALL_PIXELS):,} uint8 frames ({ALL_PIXELS.nbytes/(1024**3):.2f} GiB) in {time.perf_counter()-t0:.1f}s")

rng = np.random.default_rng(SEED)
ep_perm = rng.permutation(len(EP_LEN))
n_val = max(1, int(round(len(EP_LEN) * 0.1)))  # 30 held-out val episodes
VAL_EPS = sorted(ep_perm[:n_val].tolist())
TRAIN_EPS = sorted(ep_perm[n_val:].tolist())
VAL_CAL_EPS = VAL_EPS[: len(VAL_EPS) // 2]
VAL_TEST_EPS = VAL_EPS[len(VAL_EPS) // 2 :]
print(f"[Split] train={len(TRAIN_EPS)} eps | val={len(VAL_EPS)} eps (cal={len(VAL_CAL_EPS)}, test={len(VAL_TEST_EPS)})")

# Train-only action stats (ddof=1)
train_act_rows = np.concatenate([ALL_ACTIONS[int(EP_OFFSET[e]):int(EP_OFFSET[e]+EP_LEN[e])] for e in TRAIN_EPS], axis=0)
raw_mean = train_act_rows.mean(axis=0)
raw_std = train_act_rows.std(axis=0, ddof=1)
raw_std = np.where(raw_std < 1e-6, 1.0, raw_std)
ACT_MEAN = np.tile(raw_mean, FRAMESKIP).astype(np.float32)
ACT_STD = np.tile(raw_std, FRAMESKIP).astype(np.float32)
ZERO_PREV_NORM = ((np.zeros(FRAMESKIP * 4, dtype=np.float32) - ACT_MEAN) / ACT_STD).astype(np.float32)

ACTION_STATS_DICT = {
    "mean": [float(x) for x in ACT_MEAN.tolist()],
    "std": [float(x) for x in ACT_STD.tolist()],
    "frameskip": FRAMESKIP,
    "raw_action_dim": 4,
    "action_dim": FRAMESKIP * 4,
    "contract": "boundary_aware_raw_zero_left_pad_v1",
}

IMAGENET_MEAN_GPU = torch.tensor([0.485, 0.456, 0.406], device="cuda", dtype=torch.float32).view(1, 1, 3, 1, 1)
IMAGENET_STD_GPU = torch.tensor([0.229, 0.224, 0.225], device="cuda", dtype=torch.float32).view(1, 1, 3, 1, 1)

def prepare_batch_gpu(batch, device="cuda"):
    px = batch["pixels"].to(device, non_blocking=True).float().div_(255.0)
    px = px.permute(0, 1, 4, 2, 3)
    px = (px - IMAGENET_MEAN_GPU) / IMAGENET_STD_GPU
    return {
        "pixels": px,
        "action": batch["action"].to(device, non_blocking=True),
        "previous_action": batch["previous_action"].to(device, non_blocking=True),
        "state": batch["state"].to(device, non_blocking=True),
    }

class RamWindowDataset(Dataset):
    def __init__(self, ep_ids):
        self.index = []
        for e in ep_ids:
            ln = int(EP_LEN[e])
            for s in range(0, ln - SPAN + 1):
                self.index.append((e, s))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, idx):
        e, local_start = self.index[idx]
        g0 = int(EP_OFFSET[e]) + local_start
        g1 = g0 + SPAN
        px = ALL_PIXELS[g0:g1:FRAMESKIP]
        st = ALL_STATES[g0:g1:FRAMESKIP]
        act_raw = ALL_ACTIONS[g0:g1].reshape(NUM_FRAMES, FRAMESKIP * 4)
        act_norm = (act_raw - ACT_MEAN) / ACT_STD

        prev_norm = np.empty_like(act_norm)
        avail = min(local_start, FRAMESKIP)
        if avail > 0:
            buf = np.zeros((FRAMESKIP, 4), dtype=np.float32)
            buf[-avail:] = ALL_ACTIONS[g0 - avail : g0]
            prev_norm[0] = (buf.reshape(-1) - ACT_MEAN) / ACT_STD
        else:
            prev_norm[0] = ZERO_PREV_NORM
        prev_norm[1:] = act_norm[:-1]

        return {
            "pixels": torch.from_numpy(px.copy()),
            "action": torch.from_numpy(act_norm.astype(np.float32)),
            "previous_action": torch.from_numpy(prev_norm.astype(np.float32)),
            "state": torch.from_numpy(st.astype(np.float32)),
        }

train_ds = RamWindowDataset(TRAIN_EPS)
val_ds = RamWindowDataset(VAL_EPS)
print(f"[Dataset] train_windows={len(train_ds):,} | val_windows={len(val_ds):,}")
"""

CELL_3_MODEL = """
# === CELL 3: Exact verified official zju3dv/SADL model builder + BF16/FlashAttention-2 trainer ===
import math
import torch.nn.functional as F
from transformers import ViTConfig, ViTModel
from jepa import JEPA
from module import ARPredictor, Embedder, IntentActionActor, MLP, SIGReg
from collapse_study import CanonicalCapacityMatching

MODEL_CFG = {
    "embed_dim": 192,
    "img_size": 224,
    "patch_size": 14,
    "encoder_layers": 12,
    "encoder_heads": 3,
    "history_size": HISTORY_SIZE,
    "predictor_depth": 6,
    "predictor_heads": 16,
    "predictor_mlp_dim": 2048,
    "projector_hidden_dim": 2048,
    "actor_hidden_dim": 1024,
    "actor_depth": 3,
    "frameskip": FRAMESKIP,
    "sadl_commit_sha": SADL_SHA,
}

def effective_rank_torch(feats: torch.Tensor) -> float:
    with torch.amp.autocast("cuda", enabled=False):
        x = feats.detach().float().reshape(-1, feats.shape[-1])
        xc = x - x.mean(dim=0, keepdim=True)
        cov = (xc.T @ xc).float() / max(1, x.shape[0] - 1)
        eig = torch.linalg.eigvalsh(cov).clamp_min(0.0)
        tot = eig.sum()
        if float(tot) <= 1e-12:
            return 1.0
        p = eig / tot
        p = p[p > 1e-12]
        return float(torch.exp(-(p * p.log()).sum()).item())

def correlation_effective_rank_np(feats: np.ndarray) -> float:
    x = np.asarray(feats, dtype=np.float64).reshape(-1, feats.shape[-1])
    xc = x - x.mean(axis=0, keepdims=True)
    std = xc.std(axis=0, ddof=1, keepdims=True)
    active = std.squeeze(0) > 1e-8
    if int(active.sum()) < 2:
        return 1.0
    xs = xc[:, active] / std[:, active]
    corr = (xs.T @ xs) / max(1, xs.shape[0] - 1)
    eig = np.maximum(np.linalg.eigvalsh(corr), 0.0)
    tot = float(eig.sum())
    if tot <= 1e-12:
        return 1.0
    p = eig / tot
    p = p[p > 1e-12]
    return float(np.exp(-float(np.sum(p * np.log(p)))))

def build_official_sadl_model():
    d = MODEL_CFG["embed_dim"]
    action_dim = FRAMESKIP * 4
    vit_cfg = ViTConfig(
        image_size=MODEL_CFG["img_size"], patch_size=MODEL_CFG["patch_size"], num_channels=3,
        hidden_size=d, num_hidden_layers=MODEL_CFG["encoder_layers"],
        num_attention_heads=MODEL_CFG["encoder_heads"], intermediate_size=d * 4,
    )
    encoder = ViTModel(vit_cfg, add_pooling_layer=False)
    encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    predictor = ARPredictor(
        num_frames=HISTORY_SIZE, input_dim=d, hidden_dim=d, output_dim=d,
        depth=MODEL_CFG["predictor_depth"], heads=MODEL_CFG["predictor_heads"],
        mlp_dim=MODEL_CFG["predictor_mlp_dim"], dim_head=64, dropout=0.1, emb_dropout=0.0,
    )
    action_encoder = Embedder(input_dim=action_dim, emb_dim=d)
    projector = MLP(input_dim=d, output_dim=d, hidden_dim=MODEL_CFG["projector_hidden_dim"], norm_fn=torch.nn.BatchNorm1d)
    pred_proj = MLP(input_dim=d, output_dim=d, hidden_dim=MODEL_CFG["projector_hidden_dim"], norm_fn=None)
    intent_actor = IntentActionActor(
        embed_dim=d, action_emb_dim=d, action_dim=action_dim,
        hidden_dim=MODEL_CFG["actor_hidden_dim"], depth=MODEL_CFG["actor_depth"],
        dropout=0.0, feature_layout="four_slot",
    )
    return JEPA(
        encoder=encoder, predictor=predictor, action_encoder=action_encoder,
        projector=projector, pred_proj=pred_proj, intent_actor=intent_actor,
        intent_mode="goal_displacement", predict_residual=False, actor_warmstart=True,
        encoder_sdpa_layers=("all_flash" if USE_BF16 else "all_math"),
        predictor_sdpa_backend=("flash" if USE_BF16 else "math"),
    )

def train_arm_v2(arm_name: str, use_sigreg: bool, use_sadl: bool, max_steps: int = TOTAL_STEPS):
    print(f"\\n========== TRAINING {arm_name} (SIGReg={use_sigreg}, SADL={use_sadl}, steps={max_steps}) ==========")
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda")
    model = build_official_sadl_model().to(device)

    sigreg = SIGReg(knots=17, num_proj=1024).to(device)
    sadl_bridge = CanonicalCapacityMatching(
        sigreg, output_weight=0.02, bridge_weight=0.01, ridge=1e-3, snr=9.0,
        mode="reference_excitation_free_energy", demand_alpha=0.5,
    ).to(device) if use_sadl else None

    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=(AMP_DTYPE == torch.float16))
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True, num_workers=2, pin_memory=True, persistent_workers=True)
    it = iter(loader)

    val_diag_gen = torch.Generator().manual_seed(SEED + 7)
    val_probe_loader = DataLoader(val_ds, batch_size=min(128, len(val_ds)), shuffle=True, generator=val_diag_gen, num_workers=0)
    fixed_val_batch = prepare_batch_gpu(next(iter(val_probe_loader)), device)

    history = []
    t_start = time.perf_counter()
    warmup = max(10, int(0.02 * max_steps))
    for step in range(1, max_steps + 1):
        model.train()
        if step <= warmup:
            lr = 5e-4 * step / warmup
        else:
            prog = (step - warmup) / max(1, max_steps - warmup)
            lr = 5e-4 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr

        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        batch = prepare_batch_gpu(batch, device)
        opt.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
            info = model.encode({"pixels": batch["pixels"], "action": batch["action"]})
            emb, h_cls, act_emb = info["emb"], info["h_cls"], info["act_emb"]

            preds_all = []
            prefix_len = min(HISTORY_SIZE, NUM_FRAMES - 1)
            preds_all.append(model.predict(emb[:, :prefix_len], act_emb[:, :prefix_len]))
            for end in range(HISTORY_SIZE + 1, NUM_FRAMES):
                start = end - HISTORY_SIZE
                preds_all.append(model.predict(emb[:, start:end], act_emb[:, start:end])[:, -1:])
            predictions = torch.cat(preds_all, dim=1)
            forward_mse = F.mse_loss(predictions, emb[:, 1:])

            z_cur = emb[:, :-1]
            z_next = emb[:, 1:]
            z_goal = emb[:, -1:].detach().expand_as(z_cur)
            prev_act = batch["previous_action"][:, :-1]
            tgt_act = batch["action"][:, :-1]
            local_nll = model.action_nll(z=z_cur, intent=z_next - z_cur, previous_action=prev_act, target_action=tgt_act)["loss"]
            goal_nll = model.action_nll(z=z_cur, intent=z_goal - z_cur, previous_action=prev_act, target_action=tgt_act)["loss"]
            intent_loss = 0.1 * local_nll + 0.05 * goal_nll

            z_tbd = emb.transpose(0, 1)
            if use_sadl and sadl_bridge is not None:
                reg_out = sadl_bridge(h_cls, z_tbd)
                reg_loss = reg_out["loss"]
                sig_val = float(reg_out["sigreg_loss"].detach())
                bridge_val = float(reg_out["rvp_loss"].detach())
            elif use_sigreg:
                sig_raw = sigreg(z_tbd)
                reg_loss = 0.02 * sig_raw
                sig_val = float(sig_raw.detach())
                bridge_val = 0.0
            else:
                reg_loss = torch.zeros((), device=device)
                sig_val = 0.0
                bridge_val = 0.0

            total_loss = forward_mse + intent_loss + reg_loss

        scaler.scale(total_loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if step == 1 or step % 100 == 0 or step == max_steps:
            model.eval()
            with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=AMP_DTYPE):
                vinfo = model.encode({"pixels": fixed_val_batch["pixels"], "action": fixed_val_batch["action"]})
                vh = vinfo["h_cls"].float()
                vz = vinfo["emb"].float()
                pred1 = model.predict(vinfo["emb"][:, :HISTORY_SIZE], vinfo["act_emb"][:, :HISTORY_SIZE])[:, -1].float()
                vmse = float(((pred1 - vinfo["emb"][:, HISTORY_SIZE].float()) ** 2).mean().item())
            rh = round(effective_rank_torch(vh), 2)
            rz = round(effective_rank_torch(vz), 2)
            rh_corr = round(correlation_effective_rank_np(vh.cpu().numpy()), 2)
            elapsed = time.perf_counter() - t_start
            rec = {
                "step": step,
                "elapsed_sec": round(elapsed, 1),
                "forward_mse": round(float(forward_mse.detach()), 5),
                "val_mse_k1": round(vmse, 5),
                "intent_loss": round(float(intent_loss.detach()), 4),
                "sigreg": round(sig_val, 5),
                "sadl_bridge": round(bridge_val, 5),
                "eff_rank_h": rh,
                "eff_rank_z": rz,
                "corr_rank_h": rh_corr,
                "sec_per_step": round(elapsed / step, 3),
            }
            history.append(rec)
            print(f"[{arm_name}] step {step:4d}/{max_steps} | mse={rec['forward_mse']:.4f} | val_k1={vmse:.5f} | h={rh} (corr={rh_corr}) | z={rz} | {rec['sec_per_step']:.2f}s/st")

    arm_dir = EXPORT_ROOT / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), arm_dir / "weights.pt")
    (arm_dir / "action_stats.json").write_text(json.dumps(ACTION_STATS_DICT, indent=2))
    (arm_dir / "history.json").write_text(json.dumps(history, indent=2))
    (arm_dir / "config.json").write_text(json.dumps({**MODEL_CFG, "arm": arm_name, "batch_size": BATCH_SIZE, "seed": SEED, "total_steps": max_steps, "gpu_name": gpu_name}, indent=2))
    print(f"[SAVED] {arm_dir}")
    torch.cuda.empty_cache()
    return model, history

model_sadl_on, hist_on = train_arm_v2("sadl_on_v2", use_sigreg=True, use_sadl=True, max_steps=TOTAL_STEPS)
model_sadl_off, hist_off = train_arm_v2("sadl_off_v2", use_sigreg=True, use_sadl=False, max_steps=TOTAL_STEPS)
"""

CELL_4_EVAL_GEODESIC = """
# === CELL 4: Optional Quick Colab Geodesic Head + Probes Check ===
# Note: The canonical offline rank, high-DOF probe, and geodesic head evaluation
# (matching the full `data/logs/v2_all_arms_summary.json` schema consumed by
# `scripts/generate_results_md.py`) is executed via `scripts/run_v2_offline_eval.py`.
import heapq, math
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

class GeodesicDistanceHead(nn.Module):
    def __init__(self, latent_dim=192, hidden_dim=512):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )
    def forward(self, z_a, z_b):
        za, zb = z_a.float(), z_b.float()
        return self.net(torch.cat([za, zb, torch.abs(za - zb), za * zb], dim=-1)).squeeze(-1)

def spearman_np(a, b):
    x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    def _rk(v):
        o = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), dtype=np.float64)
        sv = v[o]; i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and sv[j + 1] == sv[i]: j += 1
            r[o[i:j+1]] = 0.5 * (i + j) + 1.0
            i = j + 1
        return r
    rx, ry = _rk(x), _rk(y)
    rx -= rx.mean(); ry -= ry.mean()
    return round(float(np.sum(rx * ry) / (np.sqrt(np.sum(rx**2) * np.sum(ry**2)) + 1e-12)), 4)

def astar_dist_for_ep(ep_idx, start_xz, goal_xz):
    blocked = set()
    for p in PILLARS[ep_idx]:
        if p[2] > 0.5:
            px, pz = int(round(p[0] - 1.0)), int(round(p[1] - 1.0))
            for bx in (px, px + 1):
                for bz in (pz, pz + 1):
                    for dx in (-1, 0, 1):
                        for dz in (-1, 0, 1):
                            blocked.add((bx + dx, bz + dz))
    tx, tz = int(round(TOWER_POS[ep_idx, 0] - 1.0)), int(round(TOWER_POS[ep_idx, 1] - 1.0))
    for bx in (tx, tx + 1):
        for bz in (tz, tz + 1):
            blocked.add((bx, bz))

    def free(x, z): return (-11 <= x <= 11) and (-11 <= z <= 11) and ((x, z) not in blocked)
    def near(x, z):
        gx, gz = int(np.clip(round(x), -11, 11)), int(np.clip(round(z), -11, 11))
        if free(gx, gz): return (gx, gz)
        for r in range(1, 6):
            for dx in range(-r, r+1):
                for dz in range(-r, r+1):
                    if free(gx+dx, gz+dz): return (gx+dx, gz+dz)
        return (0, 0)

    s, g = near(*start_xz), near(*goal_xz)
    if s == g: return 0.0
    nbrs = [(1,0,1.0),(-1,0,1.0),(0,1,1.0),(0,-1,1.0),(1,1,1.4142),(1,-1,1.4142),(-1,1,1.4142),(-1,-1,1.4142)]
    pq = [(0.0, 0.0, s)]; gs = {s: 0.0}; vis = set()
    while pq:
        _, cg, c = heapq.heappop(pq)
        if c in vis: continue
        if c == g: return float(cg)
        vis.add(c)
        for dx, dz, w in nbrs:
            nx, nz = c[0]+dx, c[1]+dz
            if not free(nx, nz): continue
            if dx != 0 and dz != 0 and (not free(c[0]+dx, c[1]) or not free(c[0], c[1]+dz)): continue
            ng = cg + w
            if ng < gs.get((nx, nz), 1e9):
                gs[(nx, nz)] = ng
                heapq.heappush(pq, (ng + math.hypot(g[0]-nx, g[1]-nz), ng, (nx, nz)))
    return float("inf")

def line_hits_pillar_ep(ep_idx, s_xz, g_xz):
    sx, sz = s_xz; gx, gz = g_xz
    for i in range(1, 32):
        t = i / 32.0
        x, z = sx + t*(gx-sx), sz + t*(gz-sz)
        for p in PILLARS[ep_idx]:
            if p[2] > 0.5:
                px, pz = p[0] - 1.0, p[1] - 1.0
                if (px - 0.35) <= x <= (px + 2.35) and (pz - 0.35) <= z <= (pz + 2.35):
                    return True
    return False

@torch.inference_mode()
def encode_frames_batched(model, frames_uint8, bs=128):
    hs, zs = [], []
    for i in range(0, len(frames_uint8), bs):
        px = torch.from_numpy(frames_uint8[i:i+bs]).cuda().float().div_(255.0).permute(0, 3, 1, 2).unsqueeze(1)
        px = (px - IMAGENET_MEAN_GPU) / IMAGENET_STD_GPU
        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            info = model.encode({"pixels": px})
        hs.append(info["h_cls"][:, 0].float().cpu().numpy())
        zs.append(info["emb"][:, 0].float().cpu().numpy())
    return np.concatenate(hs, axis=0), np.concatenate(zs, axis=0)

def fit_high_dof_probes(tr_feat, tr_ep_idx, tr_st, va_feat, va_ep_idx, va_st):
    X_tr = np.concatenate([tr_feat.astype(np.float64), np.ones((len(tr_feat), 1))], axis=1)
    X_va = np.concatenate([va_feat.astype(np.float64), np.ones((len(va_feat), 1))], axis=1)
    reg = np.eye(X_tr.shape[1]) * 1e-2; reg[-1, -1] = 0.0
    G = np.linalg.inv(X_tr.T @ X_tr + reg) @ X_tr.T

    def r2(yt, yv):
        p = X_va @ (G @ yt)
        return round(1.0 - float(np.sum((yv - p)**2) / (np.sum((yv - yv.mean())**2) + 1e-12)), 4)

    ytr_yaw = np.deg2rad(tr_st[:, 3]); yva_yaw = np.deg2rad(va_st[:, 3])
    out = {
        "steve_x": r2(tr_st[:, 0], va_st[:, 0]),
        "steve_z": r2(tr_st[:, 2], va_st[:, 2]),
        "steve_yaw": round(0.5 * (r2(np.sin(ytr_yaw), np.sin(yva_yaw)) + r2(np.cos(ytr_yaw), np.cos(yva_yaw))), 4),
        "tower_x": r2(TOWER_POS[tr_ep_idx, 0], TOWER_POS[va_ep_idx, 0]),
        "tower_z": r2(TOWER_POS[tr_ep_idx, 1], TOWER_POS[va_ep_idx, 1]),
        "pillar_count": r2(PILLARS[tr_ep_idx, :, 2].sum(axis=1), PILLARS[va_ep_idx, :, 2].sum(axis=1)),
    }
    # Lighting 3-class linear accuracy
    classes = np.array([1000, 6000, 12000])
    Y_tr_oh = (LIGHTING[tr_ep_idx][:, None] == classes[None, :]).astype(np.float64)
    W_l = G @ Y_tr_oh
    pred_l = classes[np.argmax(X_va @ W_l, axis=1)]
    out["lighting_acc"] = round(float((pred_l == LIGHTING[va_ep_idx]).mean()), 4)
    return out

# Pre-build strided train/val frame slices across ALL 270 train / ALL 30 val episodes
tr_px_list, tr_st_list, tr_ep_list = [], [], []
for e in TRAIN_EPS:
    off, ln = int(EP_OFFSET[e]), int(EP_LEN[e])
    sl = slice(off, off + ln, 3)
    tr_px_list.append(ALL_PIXELS[sl]); tr_st_list.append(ALL_STATES[sl])
    tr_ep_list.append(np.full(len(ALL_STATES[sl]), e, dtype=np.int64))
TR_PX = np.concatenate(tr_px_list); TR_ST = np.concatenate(tr_st_list); TR_EP = np.concatenate(tr_ep_list)

va_px_list, va_st_list, va_ep_list = [], [], []
for e in VAL_EPS:
    off, ln = int(EP_OFFSET[e]), int(EP_LEN[e])
    va_px_list.append(ALL_PIXELS[off:off+ln]); va_st_list.append(ALL_STATES[off:off+ln])
    va_ep_list.append(np.full(ln, e, dtype=np.int64))
VA_PX = np.concatenate(va_px_list); VA_ST = np.concatenate(va_st_list); VA_EP = np.concatenate(va_ep_list)

# 1. Untrained Random-Init ViT baseline on exact same high-DOF probes
torch.manual_seed(SEED)
rand_vit = ViTModel(ViTConfig(image_size=224, patch_size=14, num_channels=3, hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768), add_pooling_layer=False).cuda().eval()
@torch.inference_mode()
def enc_rand(frames, bs=128):
    out = []
    for i in range(0, len(frames), bs):
        px = torch.from_numpy(frames[i:i+bs]).cuda().float().div_(255.0).permute(0, 3, 1, 2)
        px = (px - IMAGENET_MEAN_GPU.squeeze(1)) / IMAGENET_STD_GPU.squeeze(1)
        out.append(rand_vit(pixel_values=px).last_hidden_state[:, 0].float().cpu().numpy())
    return np.concatenate(out, axis=0)

RAND_PROBES = fit_high_dof_probes(enc_rand(TR_PX), TR_EP, TR_ST, enc_rand(VA_PX), VA_EP, VA_ST)
print("[Random-Init ViT High-DOF Probes]", RAND_PROBES)

ALL_V2_SUMMARY = {"untrained_random_vit_probes": RAND_PROBES, "arms": {}}

for arm_name, model in [("sadl_on_v2", model_sadl_on), ("sadl_off_v2", model_sadl_off)]:
    model.eval()
    print(f"\\n--- Evaluating {arm_name} + Training Geodesic Head D_theta ---")
    tr_h, tr_z = encode_frames_batched(model, TR_PX)
    va_h, va_z = encode_frames_batched(model, VA_PX)
    _, goal_z_all = encode_frames_batched(model, CANONICAL_GOALS)

    cov_h = round(effective_rank_torch(torch.from_numpy(va_h).cuda()), 2)
    cov_z = round(effective_rank_torch(torch.from_numpy(va_z).cuda()), 2)
    corr_h = round(correlation_effective_rank_np(va_h), 2)
    corr_z = round(correlation_effective_rank_np(va_z), 2)
    probes_h = fit_high_dof_probes(tr_h, TR_EP, TR_ST, va_h, VA_EP, VA_ST)
    probes_z = fit_high_dof_probes(tr_z, TR_EP, TR_ST, va_z, VA_EP, VA_ST)

    # Encode full per-episode Z for train episodes to train GeodesicDistanceHead
    ep_z_train, ep_zg_train, ep_st_train, ep_pt_train, ep_tc_train = [], [], [], [], []
    for e in TRAIN_EPS:
        off, ln = int(EP_OFFSET[e]), int(EP_LEN[e])
        _, ze = encode_frames_batched(model, ALL_PIXELS[off:off+ln])
        ep_z_train.append(ze)
        ep_zg_train.append(goal_z_all[e])
        ep_st_train.append(ALL_STATES[off:off+ln])
        ep_pt_train.append(int(POLICY_TYPE[e]))
        ep_tc_train.append((float(TOWER_POS[e, 0]), float(TOWER_POS[e, 1])))

    # Train D_theta (3,000 steps, batch 512, ~20s on A100!)
    torch.manual_seed(SEED)
    rng_g = np.random.default_rng(SEED)
    head = GeodesicDistanceHead(192, 512).cuda()
    opt_g = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)

    g_za, g_zb, g_dt, ep_w = [], [], [], []
    for ze, zg, ste, pt, (tcx, tcz) in zip(ep_z_train, ep_zg_train, ep_st_train, ep_pt_train, ep_tc_train):
        ep_w.append(2.5 if pt in (1, 2) else 0.8)
        dists = np.hypot(ste[:, 0] - tcx, ste[:, 2] - tcz)
        arr = np.where(dists <= 4.4)[0]
        if len(arr) > 0:
            ta = int(arr[0])
            for t in range(0, ta + 1, 2):
                g_za.append(ze[t]); g_zb.append(zg); g_dt.append(min(float(ta - t) / FRAMESKIP, 75.0))
            for tc in arr[::4][:6]:
                g_za.append(ze[int(tc)]); g_zb.append(zg); g_dt.append(0.0)
    G_za = np.stack(g_za).astype(np.float32); G_zb = np.stack(g_zb).astype(np.float32); G_dt = np.asarray(g_dt, dtype=np.float32)
    ep_p = np.asarray(ep_w, dtype=np.float64); ep_p /= ep_p.sum()

    head.train()
    for st_g in range(3000):
        n_g = 192; n_t = 320
        za_l, zb_l, dt_l = [], [], []
        for ei in rng_g.choice(len(ep_z_train), size=n_t, p=ep_p):
            ze = ep_z_train[int(ei)]; L = len(ze)
            t1 = int(rng_g.integers(0, L - 1)); t2 = int(rng_g.integers(t1, min(L, t1 + 140)))
            za_l.append(ze[t1]); zb_l.append(ze[t2]); dt_l.append(float(t2 - t1) / FRAMESKIP)
        gi = rng_g.integers(0, len(G_dt), size=n_g)
        za_t = torch.from_numpy(np.concatenate([np.stack(za_l), G_za[gi]]).astype(np.float32)).cuda()
        zb_t = torch.from_numpy(np.concatenate([np.stack(zb_l), G_zb[gi]]).astype(np.float32)).cuda()
        dt_t = torch.from_numpy(np.concatenate([np.asarray(dt_l), G_dt[gi]]).astype(np.float32)).cuda()
        loss_g = F.smooth_l1_loss(head(za_t, zb_t), dt_t, beta=2.0)
        opt_g.zero_grad(set_to_none=True); loss_g.backward(); opt_g.step()
    head.eval()

    # Calibrate latent brake strictly on training episodes
    near_d = []
    with torch.inference_mode():
        for ze, zg, ste, (tcx, tcz) in zip(ep_z_train, ep_zg_train, ep_st_train, ep_tc_train):
            cidx = np.where(np.hypot(ste[:, 0] - tcx, ste[:, 2] - tcz) <= 4.4)[0]
            if len(cidx) == 0: continue
            za = torch.from_numpy(ze[cidx]).cuda()
            zb = torch.from_numpy(np.broadcast_to(zg[None, :], za.shape).copy()).cuda()
            near_d.extend(head(za, zb).cpu().numpy().tolist())
    brake_cfg = {"d_stop": round(float(np.clip(np.quantile(near_d, 0.75), 1.5, 8.0)), 3), "calibration_samples": len(near_d)}
    torch.save({"latent_dim": 192, "state_dict": {k: v.cpu() for k, v in head.state_dict().items()}, "brake_cfg": brake_cfg}, EXPORT_ROOT / arm_name / "geodesic_head.pt")

    # Evaluate Geodesic Spearman rho vs True A* on ALL 30 held-out val episodes (overall + occluded detour pairs!)
    pred_all, true_all, pred_occ, true_occ = [], [], [], []
    per_ep_samples = {}
    with torch.inference_mode():
        cursor = 0
        for e in VAL_EPS:
            ln = int(EP_LEN[e])
            ze = va_z[cursor:cursor+ln]; ste = VA_ST[cursor:cursor+ln]; cursor += ln
            zg = goal_z_all[e]
            za = torch.from_numpy(ze[::2]).cuda()
            zb = torch.from_numpy(np.broadcast_to(zg[None, :], za.shape).copy()).cuda()
            d_pred = head(za, zb).cpu().numpy()
            tc = (float(TOWER_POS[e, 0]), float(TOWER_POS[e, 1]))
            ep_pts = []
            for dp, st_row in zip(d_pred, ste[::2]):
                s_xz = (float(st_row[0]), float(st_row[2]))
                gd = astar_dist_for_ep(e, s_xz, tc)
                if not math.isfinite(gd): continue
                eu = math.hypot(s_xz[0] - tc[0], s_xz[1] - tc[1])
                hit = line_hits_pillar_ep(e, s_xz, tc)
                pred_all.append(float(dp)); true_all.append(gd)
                if hit:
                    pred_occ.append(float(dp)); true_occ.append(gd)
                ep_pts.append([round(s_xz[0], 2), round(s_xz[1], 2), round(gd, 2), round(eu, 2), round(float(dp), 3), int(hit)])
            per_ep_samples[int(e)] = {
                "tower_center": [round(tc[0], 2), round(tc[1], 2)],
                "pillars": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in PILLARS[e] if p[2] > 0.5],
                "lighting": int(LIGHTING[e]),
                "points": ep_pts,
            }
    (EXPORT_ROOT / arm_name / "geodesic_val_samples.json").write_text(json.dumps(per_ep_samples))

    arm_sum = {
        "cov_eff_rank_h": cov_h, "cov_eff_rank_z": cov_z,
        "corr_eff_rank_h": corr_h, "corr_eff_rank_z": corr_z,
        "high_dof_probes_h": probes_h, "high_dof_probes_z": probes_z,
        "geodesic_spearman_overall": spearman_np(pred_all, true_all),
        "geodesic_spearman_occluded_detour": spearman_np(pred_occ, true_occ),
        "geodesic_occluded_pairs": len(pred_occ),
        "brake_cfg": brake_cfg,
    }
    ALL_V2_SUMMARY["arms"][arm_name] = arm_sum
    print(f"[{arm_name}] cov_h={cov_h} corr_h={corr_h} | tower_R2=({probes_h['tower_x']}, {probes_h['tower_z']}) | geodesic_rho={arm_sum['geodesic_spearman_overall']} (occ={arm_sum['geodesic_spearman_occluded_detour']})")

(EXPORT_ROOT / "v2_all_arms_summary.json").write_text(json.dumps(ALL_V2_SUMMARY, indent=2))
print("[OK] Saved", EXPORT_ROOT / "v2_all_arms_summary.json")
"""


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    nb = {
        "cells": [
            _md(CELL_0_MD),
            _code(CELL_1_SETUP),
            _code(CELL_2_DATA),
            _code(CELL_3_MODEL),
            _code(CELL_4_EVAL_GEODESIC),
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU",
            "colab": {
                "gpuType": "A100",
                "machine_shape": "hm",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out = root / "notebooks" / "Minecraft_3D_SADL_v2_Colab_A100.ipynb"
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Generated {out} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
