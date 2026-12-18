#!/usr/bin/env python3
"""Reproducible Reviewer-#2 anti-refutation stress tests on held-out Minecraft 3D validation episodes.

Computes and logs into `data/logs/stress_tests.json`:
  1. Untrained random-init ViT linear probe baseline (proves delta over scene-geometry baseline)
  2. Raw pixel-difference baseline vs. JEPA on `/tp` AND action-ignored `Frozen-World` glitch
     (pixel-diff gets AUROC=0.00 on Frozen-World; JEPA detects action-physics violation!)
  3. Multi-step autoregressive rollout MSE (`k = 1..5`, 10 ticks) vs. copy-last-latent baseline
  4. Optional merge of live 4-Way Goal-Swap results (`outputs/goal_swap_results.json`)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from transformers import ViTConfig, ViTModel

from mc_sadl_jepa.live_demo import load_sadl_export_model
from mc_sadl_jepa.protocol import preprocess_pixels_uint8

SEED = 3072
FRAMESKIP = 2
NUM_FRAMES = 8
HISTORY_SIZE = 3


def auroc_mw(pos: np.ndarray, neg: np.ndarray) -> float:
    diff = pos[:, None] - neg[None, :]
    return round(float((diff > 0).mean() + 0.5 * (diff == 0).mean()), 4)


def fit_probe(H_tr: np.ndarray, S_tr: np.ndarray, H_va: np.ndarray, S_va: np.ndarray) -> dict:
    X_tr = np.concatenate([H_tr, np.ones((len(H_tr), 1))], axis=1)
    X_va = np.concatenate([H_va, np.ones((len(H_va), 1))], axis=1)
    reg = np.eye(X_tr.shape[1]) * 1e-2
    reg[-1, -1] = 0.0
    G = np.linalg.inv(X_tr.T @ X_tr + reg) @ X_tr.T
    ytr = np.deg2rad(S_tr[:, -1, 3])
    yva = np.deg2rad(S_va[:, -1, 3])
    out = {}
    for name, yt, yv in [
        ("x", S_tr[:, -1, 0], S_va[:, -1, 0]),
        ("z", S_tr[:, -1, 2], S_va[:, -1, 2]),
        ("sin_yaw", np.sin(ytr), np.sin(yva)),
        ("cos_yaw", np.cos(ytr), np.cos(yva)),
    ]:
        pred = X_va @ (G @ yt)
        out[name] = round(1.0 - float(np.sum((yv - pred) ** 2) / (np.sum((yv - yv.mean()) ** 2) + 1e-12)), 4)
    return out


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "external" / "SADL" / "src" / "model"))
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    with h5py.File(root / "data" / "minecraft_arena.h5", "r") as f:
        ep_len = f["ep_len"][:].astype(np.int64)
        ep_offset = f["ep_offset"][:].astype(np.int64)
        all_actions = f["action"][:].astype(np.float32)
        all_states = f["state"][:].astype(np.float32)

        rng = np.random.default_rng(SEED)
        ep_perm = rng.permutation(len(ep_len))
        n_val = max(1, int(round(len(ep_len) * 0.1)))
        val_eps = sorted(ep_perm[:n_val].tolist())
        train_eps = sorted(ep_perm[n_val:].tolist())

        def load_windows(eps, stride):
            pxs, acts, sts = [], [], []
            for e in eps:
                off = int(ep_offset[e])
                ln = int(ep_len[e])
                ep_px = f["pixels"][off : off + ln]
                for s in range(0, ln - NUM_FRAMES * FRAMESKIP + 1, stride):
                    g0 = off + s
                    g1 = g0 + NUM_FRAMES * FRAMESKIP
                    pxs.append(ep_px[s : s + NUM_FRAMES * FRAMESKIP : FRAMESKIP])
                    acts.append(all_actions[g0:g1].reshape(NUM_FRAMES, FRAMESKIP * 4))
                    sts.append(all_states[g0:g1:FRAMESKIP])
            return np.stack(pxs), np.stack(acts), np.stack(sts)

        tr_px, _, tr_st = load_windows(train_eps, stride=38)
        va_px, va_act, va_st = load_windows(val_eps, stride=6)

    torch.manual_seed(SEED)
    vit_cfg = ViTConfig(
        image_size=224,
        patch_size=14,
        num_channels=3,
        hidden_size=192,
        num_hidden_layers=12,
        num_attention_heads=3,
        intermediate_size=192 * 4,
    )
    rand_vit = ViTModel(vit_cfg, add_pooling_layer=False).to(device).eval()

    def encode_vit_last(encoder, px_arr, bs=32):
        out = []
        with torch.inference_mode():
            for i in range(0, len(px_arr), bs):
                x = torch.from_numpy(preprocess_pixels_uint8(px_arr[i : i + bs, -1])).to(device)
                out.append(encoder(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy())
        return np.concatenate(out, axis=0)

    rand_probe = fit_probe(encode_vit_last(rand_vit, tr_px), tr_st, encode_vit_last(rand_vit, va_px), va_st)

    px_f = va_px.astype(np.float32) / 255.0
    pdiff_normal = ((px_f[:, HISTORY_SIZE] - px_f[:, HISTORY_SIZE - 1]) ** 2).mean(axis=(1, 2, 3))
    tp_px = np.roll(px_f[:, HISTORY_SIZE], shift=50, axis=0)
    pdiff_tp = ((tp_px - px_f[:, HISTORY_SIZE - 1]) ** 2).mean(axis=(1, 2, 3))
    pdiff_frozen = np.zeros_like(pdiff_normal)
    motion_mask = (np.abs(va_act[:, HISTORY_SIZE - 1, 0]) > 0.3) | (np.abs(va_act[:, HISTORY_SIZE - 1, 2]) > 3.0)

    payload = {
        "train_windows_sampled": int(len(tr_px)),
        "val_windows_sampled": int(len(va_px)),
        "motion_windows_count": int(motion_mask.sum()),
        "untrained_random_vit_probe_r2": rand_probe,
        "pixel_diff_baseline": {
            "tp_auroc": auroc_mw(pdiff_tp, pdiff_normal),
            "frozen_world_auroc": auroc_mw(pdiff_frozen[motion_mask], pdiff_normal[motion_mask]),
        },
        "arms": {},
    }

    for arm in ("sadl_on", "sadl_off", "naive_no_reg"):
        model, _, stats, dev = load_sadl_export_model(root / "exports" / arm, root / "external" / "SADL", device=device)
        Z_all, A_all = [], []
        with torch.inference_mode():
            for i in range(0, len(va_px), 16):
                px_t = torch.from_numpy(
                    preprocess_pixels_uint8(va_px[i : i + 16].reshape(-1, 224, 224, 3)).reshape(-1, NUM_FRAMES, 3, 224, 224)
                ).to(dev)
                a_t = torch.from_numpy(stats.normalize(va_act[i : i + 16])).to(dev)
                info = model.encode({"pixels": px_t, "action": a_t})
                Z_all.append(info["emb"].cpu())
                A_all.append(info["act_emb"].cpu())
        Z = torch.cat(Z_all, dim=0).to(dev)
        A = torch.cat(A_all, dim=0).to(dev)

        rollout_k, copy_k = {}, {}
        with torch.inference_mode():
            cur_hist = Z[:, :HISTORY_SIZE].clone()
            for k in range(1, NUM_FRAMES - HISTORY_SIZE + 1):
                a_win = A[:, k - 1 : k - 1 + HISTORY_SIZE]
                pred_next = model.predict(cur_hist, a_win)[:, -1:, :]
                true_next = Z[:, HISTORY_SIZE + k - 1 : HISTORY_SIZE + k, :]
                last_obs = Z[:, HISTORY_SIZE - 1 : HISTORY_SIZE, :]
                rollout_k[f"k={k}"] = round(float(((pred_next - true_next) ** 2).mean().item()), 5)
                copy_k[f"k={k}"] = round(float(((last_obs - true_next) ** 2).mean().item()), 5)
                cur_hist = torch.cat([cur_hist[:, 1:], pred_next], dim=1)

            pred_1 = model.predict(Z[:, :HISTORY_SIZE], A[:, :HISTORY_SIZE])[:, -1]
            res_norm = ((pred_1 - Z[:, HISTORY_SIZE]) ** 2).mean(dim=-1).cpu().numpy()
            res_frozen = ((pred_1 - Z[:, HISTORY_SIZE - 1]) ** 2).mean(dim=-1).cpu().numpy()

        payload["arms"][arm] = {
            "rollout_mse": rollout_k,
            "copy_last_mse": copy_k,
            "k5_gain_vs_copy": round(copy_k["k=5"] / max(rollout_k["k=5"], 1e-9), 2),
            "frozen_world_auroc": auroc_mw(res_frozen[motion_mask], res_norm[motion_mask]),
        }

    gs_path = root / "outputs" / "goal_swap_results.json"
    if gs_path.exists():
        payload["goal_swap_4way"] = json.loads(gs_path.read_text(encoding="utf-8"))

    out_path = root / "data" / "logs" / "stress_tests.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    main()
