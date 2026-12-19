#!/usr/bin/env python3
"""Unified full-validation offline evaluation + Geodesic Head `D_theta` training for Dynamic v2.

Runs locally on Apple Silicon MPS / CUDA / CPU over `data/minecraft_dynamic_v2.h5` (270 train / 30 val eps):
  1. Covariance + Scale-Invariant Correlation Effective Rank (`h` pre-BN & `z` post-BN) w/ 30-ep cluster 95% CIs
  2. High-DOF Episode-Disjoint Probes (`steve_x/z/yaw`, `moved_tower_x/z`, `pillar_count`, `lighting_acc`)
     for Untrained Random-Init ViT, `sadl_on_v2`, and `sadl_off_v2`
  3. Trains identical `GeodesicDistanceHead` `D_theta(z_a, z_b)` on frozen train embeddings for both arms,
     calibrates zero-GPS latent brake strictly on training episodes, saves `exports_v2/*/geodesic_head.pt`
  4. Evaluates Geodesic Spearman `rho` vs True A* Path (overall + occluded-by-pillar detour pairs)
     and compares against raw latent L2 baseline
  5. Evaluates full-val `k=1..5` autoregressive rollouts + Action-Counterfactual sensitivity (`shuffled / real`)
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import torch
from transformers import ViTConfig, ViTModel

from mc_sadl_jepa.diagnostics import compute_effective_rank, episode_cluster_bootstrap_ci
from mc_sadl_jepa.dynamic_arena import AStarArenaPlanner, DynamicLayout
from mc_sadl_jepa.geodesic import (
    calibrate_latent_brake_from_train,
    compute_correlation_effective_rank,
    save_geodesic_checkpoint,
    spearman_rank_corr,
    train_geodesic_head,
)
from mc_sadl_jepa.live_demo import load_sadl_export_model
from mc_sadl_jepa.protocol import preprocess_pixels_uint8

SEED = 3072
FRAMESKIP = 2
NUM_FRAMES = 8
HISTORY_SIZE = 3
SPAN = NUM_FRAMES * FRAMESKIP  # 16 ticks


def _encode_frames_sadl(model: torch.nn.Module, frames_uint8: np.ndarray, device: str, bs: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    hs, zs = [], []
    with torch.inference_mode():
        for i in range(0, len(frames_uint8), bs):
            px = torch.from_numpy(preprocess_pixels_uint8(frames_uint8[i : i + bs])).to(device).unsqueeze(1)
            info = model.encode({"pixels": px})
            hs.append(info["h_cls"][:, 0].float().cpu().numpy())
            zs.append(info["emb"][:, 0].float().cpu().numpy())
    return np.concatenate(hs, axis=0), np.concatenate(zs, axis=0)


def _encode_frames_vit(encoder: torch.nn.Module, frames_uint8: np.ndarray, device: str, bs: int = 64) -> np.ndarray:
    out = []
    with torch.inference_mode():
        for i in range(0, len(frames_uint8), bs):
            px = torch.from_numpy(preprocess_pixels_uint8(frames_uint8[i : i + bs])).to(device)
            out.append(encoder(pixel_values=px).last_hidden_state[:, 0].float().cpu().numpy())
    return np.concatenate(out, axis=0)


def _fit_high_dof_probes(
    tr_feat: np.ndarray,
    tr_ep: np.ndarray,
    tr_st: np.ndarray,
    va_feat: np.ndarray,
    va_ep: np.ndarray,
    va_st: np.ndarray,
    tower_pos: np.ndarray,
    pillars: np.ndarray,
    lighting: np.ndarray,
) -> Dict[str, float]:
    X_tr = np.concatenate([tr_feat.astype(np.float64), np.ones((len(tr_feat), 1))], axis=1)
    X_va = np.concatenate([va_feat.astype(np.float64), np.ones((len(va_feat), 1))], axis=1)
    reg = np.eye(X_tr.shape[1]) * 1e-2
    reg[-1, -1] = 0.0
    G = np.linalg.inv(X_tr.T @ X_tr + reg) @ X_tr.T

    def _r2(yt: np.ndarray, yv: np.ndarray) -> float:
        pred = X_va @ (G @ yt)
        return round(1.0 - float(np.sum((yv - pred) ** 2) / (np.sum((yv - yv.mean()) ** 2) + 1e-12)), 4)

    ytr = np.deg2rad(tr_st[:, 3].astype(np.float64))
    yva = np.deg2rad(va_st[:, 3].astype(np.float64))
    out: Dict[str, float] = {
        "steve_x": _r2(tr_st[:, 0].astype(np.float64), va_st[:, 0].astype(np.float64)),
        "steve_z": _r2(tr_st[:, 2].astype(np.float64), va_st[:, 2].astype(np.float64)),
        "steve_yaw": round(0.5 * (_r2(np.sin(ytr), np.sin(yva)) + _r2(np.cos(ytr), np.cos(yva))), 4),
        "tower_x": _r2(tower_pos[tr_ep, 0].astype(np.float64), tower_pos[va_ep, 0].astype(np.float64)),
        "tower_z": _r2(tower_pos[tr_ep, 1].astype(np.float64), tower_pos[va_ep, 1].astype(np.float64)),
        "pillar_count": _r2(pillars[tr_ep, :, 2].sum(axis=1).astype(np.float64), pillars[va_ep, :, 2].sum(axis=1).astype(np.float64)),
    }
    classes = np.array([1000, 6000, 12000], dtype=np.int64)
    Y_oh = (lighting[tr_ep][:, None] == classes[None, :]).astype(np.float64)
    pred_l = classes[np.argmax(X_va @ (G @ Y_oh), axis=1)]
    out["lighting_acc"] = round(float((pred_l == lighting[va_ep]).mean()), 4)
    return out


def _layout_from_h5(ep_idx: int, tower_pos: np.ndarray, pillars: np.ndarray, lighting: np.ndarray) -> DynamicLayout:
    tx = int(round(float(tower_pos[ep_idx, 0]) - 1.0))
    tz = int(round(float(tower_pos[ep_idx, 1]) - 1.0))
    pils = [(int(round(float(p[0]) - 1.0)), int(round(float(p[1]) - 1.0))) for p in pillars[ep_idx] if p[2] > 0.5]
    return DynamicLayout(
        layout_id=ep_idx,
        tower_xz=(tx, tz),
        pillars=pils,
        lighting_tick=int(lighting[ep_idx]),
        canonical_goal_pose=(float(tower_pos[ep_idx, 0]), -60.0, float(tower_pos[ep_idx, 1]), 0.0, 0.0),
    )


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "external" / "SADL" / "src" / "model"))
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[v2_eval] Running unified dynamic v2 offline eval + Geodesic D_theta on device={device}")

    h5_path = root / "data" / "minecraft_dynamic_v2.h5"
    with h5py.File(h5_path, "r") as f:
        ep_len = f["ep_len"][:].astype(np.int64)
        ep_offset = f["ep_offset"][:].astype(np.int64)
        all_actions = f["action"][:].astype(np.float32)
        all_states = f["state"][:].astype(np.float32)
        tower_pos = f["tower_pos"][:].astype(np.float32)
        pillars = f["pillars"][:].astype(np.float32)
        lighting = f["lighting"][:].astype(np.int64)
        policy_type = f["policy_type"][:].astype(np.int64)
        canonical_goals = f["canonical_goal_pixels"][:]

        rng = np.random.default_rng(SEED)
        ep_perm = rng.permutation(len(ep_len))
        n_val = max(1, int(round(len(ep_len) * 0.1)))  # 30 val eps
        val_eps = sorted(ep_perm[:n_val].tolist())
        train_eps = sorted(ep_perm[n_val:].tolist())

        # Load ALL unique val frames (30 * 181 = 5,430)
        va_px_l, va_st_l, va_ep_l = [], [], []
        val_ep_slices: Dict[int, Tuple[int, int]] = {}
        cur = 0
        for e in val_eps:
            off, ln = int(ep_offset[e]), int(ep_len[e])
            va_px_l.append(f["pixels"][off : off + ln])
            va_st_l.append(all_states[off : off + ln])
            va_ep_l.append(np.full(ln, e, dtype=np.int64))
            val_ep_slices[e] = (cur, ln)
            cur += ln
        va_px = np.concatenate(va_px_l, axis=0)
        va_st = np.concatenate(va_st_l, axis=0)
        va_ep = np.concatenate(va_ep_l, axis=0)

        # Load strided train frames across ALL 270 train eps (stride=3 -> ~16,470 frames; ~61/ep)
        # Used for BOTH High-DOF probes AND fast Geodesic D_theta training!
        tr_px_l, tr_st_l, tr_ep_l = [], [], []
        tr_ep_slices: Dict[int, Tuple[int, int, int]] = {}
        cur_t = 0
        TR_STRIDE = 3
        for e in train_eps:
            off, ln = int(ep_offset[e]), int(ep_len[e])
            sub_px = f["pixels"][off : off + ln : TR_STRIDE]
            sub_st = all_states[off : off + ln : TR_STRIDE]
            tr_px_l.append(sub_px)
            tr_st_l.append(sub_st)
            tr_ep_l.append(np.full(len(sub_st), e, dtype=np.int64))
            tr_ep_slices[e] = (cur_t, len(sub_st), TR_STRIDE)
            cur_t += len(sub_st)
        tr_px = np.concatenate(tr_px_l, axis=0)
        tr_st = np.concatenate(tr_st_l, axis=0)
        tr_ep = np.concatenate(tr_ep_l, axis=0)

    # Build ALL exact val windows (30 * 166 = 4,980) for k=1..5 rollouts & counterfactuals
    w_idx, w_act, w_ep = [], [], []
    for e in val_eps:
        off, ln = int(ep_offset[e]), int(ep_len[e])
        v0, _ = val_ep_slices[e]
        for s in range(0, ln - SPAN + 1):
            w_idx.append(np.arange(s, s + SPAN, FRAMESKIP, dtype=np.int64) + v0)
            w_act.append(all_actions[off + s : off + s + SPAN].reshape(NUM_FRAMES, FRAMESKIP * 4))
            w_ep.append(e)
    w_idx = np.stack(w_idx, axis=0)
    w_act = np.stack(w_act, axis=0)
    w_ep = np.asarray(w_ep, dtype=np.int64)
    print(f"[v2_eval] Loaded tr_px={len(tr_px):,} (270 eps, stride=3) | va_px={len(va_px):,} (30 eps) | val_windows={len(w_idx):,}")

    # 1. Untrained Random-Init ViT baseline on exact same high-DOF probes
    torch.manual_seed(SEED)
    rand_vit = ViTModel(
        ViTConfig(image_size=224, patch_size=14, num_channels=3, hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768),
        add_pooling_layer=False,
    ).to(device).eval()
    rv_tr = _encode_frames_vit(rand_vit, tr_px, device)
    rv_va = _encode_frames_vit(rand_vit, va_px, device)
    rand_probes = _fit_high_dof_probes(rv_tr, tr_ep, tr_st, rv_va, va_ep, va_st, tower_pos, pillars, lighting)
    print("[v2_eval] Random-Init ViT High-DOF Probes:", rand_probes)

    exp_root = root / "exports_v2"
    summary: Dict[str, Any] = {
        "protocol": {
            "seed": SEED,
            "train_episodes": len(train_eps),
            "val_episodes": len(val_eps),
            "train_frames_probe_stride": TR_STRIDE,
            "val_frames_exact": int(len(va_px)),
            "val_windows_exact": int(len(w_idx)),
            "rank_ci_method": "leave_one_episode_out_jackknife_95",
        },
        "untrained_random_vit_probes": rand_probes,
        "arms": {},
    }

    # Pre-build A* planners for all 30 val episodes once
    val_planners = {e: AStarArenaPlanner(_layout_from_h5(e, tower_pos, pillars, lighting), inflation=1) for e in val_eps}

    for arm in ("sadl_on_v2", "sadl_off_v2"):
        ta = time.perf_counter()
        model, _, stats, dev = load_sadl_export_model(exp_root / arm, root / "external" / "SADL", device=device)
        tr_h, tr_z = _encode_frames_sadl(model, tr_px, dev)
        va_h, va_z = _encode_frames_sadl(model, va_px, dev)
        _, goal_z_all = _encode_frames_sadl(model, canonical_goals, dev)

        cov_h = round(compute_effective_rank(va_h), 2)
        cov_z = round(compute_effective_rank(va_z), 2)
        corr_h = round(compute_correlation_effective_rank(va_h), 2)
        corr_z = round(compute_correlation_effective_rank(va_z), 2)

        # Leave-one-episode-out jackknife 95% CIs on cov_rank_h & corr_rank_h
        # (avoids duplicate-episode downward entropy bias of naive resampling on spectral functionals!)
        ep_rows = [np.where(va_ep == e)[0] for e in val_eps]
        n_ep_val = len(val_eps)
        cov_jk, corr_jk = [], []
        for drop_i in range(n_ep_val):
            sel = np.concatenate([ep_rows[j] for j in range(n_ep_val) if j != drop_i], axis=0)
            cov_jk.append(compute_effective_rank(va_h[sel]))
            corr_jk.append(compute_correlation_effective_rank(va_h[sel]))
        cov_jk_arr = np.asarray(cov_jk, dtype=np.float64)
        corr_jk_arr = np.asarray(corr_jk, dtype=np.float64)
        se_cov = float(math.sqrt(((n_ep_val - 1) / n_ep_val) * np.sum((cov_jk_arr - cov_jk_arr.mean()) ** 2)))
        se_corr = float(math.sqrt(((n_ep_val - 1) / n_ep_val) * np.sum((corr_jk_arr - corr_jk_arr.mean()) ** 2)))
        cov_h_ci = [round(cov_h - 1.96 * se_cov, 2), round(cov_h + 1.96 * se_cov, 2)]
        corr_h_ci = [round(corr_h - 1.96 * se_corr, 2), round(corr_h + 1.96 * se_corr, 2)]

        probes_h = _fit_high_dof_probes(tr_h, tr_ep, tr_st, va_h, va_ep, va_st, tower_pos, pillars, lighting)
        probes_z = _fit_high_dof_probes(tr_z, tr_ep, tr_st, va_z, va_ep, va_st, tower_pos, pillars, lighting)

        # Train identical GeodesicDistanceHead D_theta on frozen train embeddings (note: stride=3 -> dt scaled by 3/2!)
        ep_z_tr, ep_zg_tr, ep_st_tr, ep_pt_tr, ep_tc_tr = [], [], [], [], []
        for e in train_eps:
            t0_i, t_ln, _ = tr_ep_slices[e]
            ep_z_tr.append(tr_z[t0_i : t0_i + t_ln])
            ep_zg_tr.append(goal_z_all[e])
            ep_st_tr.append(tr_st[t0_i : t0_i + t_ln])
            ep_pt_tr.append(int(policy_type[e]))
            ep_tc_tr.append((float(tower_pos[e, 0]), float(tower_pos[e, 1])))

        # Scale frameskip argument cleanly so predicted units = macro-steps (2 ticks): 1 strided step = 3 ticks = 1.5 macro-steps -> frameskip = 2/3
        head, train_info = train_geodesic_head(
            ep_z_tr, ep_zg_tr, ep_st_tr, ep_pt_tr, ep_tc_tr,
            frameskip=2.0 / TR_STRIDE, steps=3000, batch_size=512, lr=1e-3, seed=SEED, device=dev,
        )
        brake_cfg = calibrate_latent_brake_from_train(head, ep_z_tr, ep_zg_tr, ep_st_tr, ep_tc_tr, device=dev)
        save_geodesic_checkpoint(exp_root / arm / "geodesic_head.pt", head, brake_cfg, train_info)

        # Evaluate Geodesic D_theta vs Raw Latent L2 against True A* Path across ALL 30 val episodes!
        pred_all, l2_all, true_all = [], [], []
        pred_occ, l2_occ, true_occ = [], [], []
        per_ep_samples: Dict[int, Any] = {}
        with torch.inference_mode():
            for e in val_eps:
                v0, ln = val_ep_slices[e]
                ze = va_z[v0 : v0 + ln]
                ste = va_st[v0 : v0 + ln]
                zg = goal_z_all[e]
                za = torch.from_numpy(ze[::2]).to(dev)
                zb = torch.from_numpy(np.broadcast_to(zg[None, :], za.shape).copy()).to(dev)
                d_pred = head(za, zb).cpu().numpy()
                d_l2 = torch.norm(za - zb, dim=-1).cpu().numpy()
                tc = (float(tower_pos[e, 0]), float(tower_pos[e, 1]))
                planner = val_planners[e]
                ep_pts = []
                for dp, dl2, st_row in zip(d_pred, d_l2, ste[::2]):
                    s_xz = (float(st_row[0]), float(st_row[2]))
                    gd = planner.geodesic_distance(s_xz, tc)
                    if not math.isfinite(gd):
                        continue
                    eu = math.hypot(s_xz[0] - tc[0], s_xz[1] - tc[1])
                    hit = planner.line_hits_pillar(s_xz, tc)
                    pred_all.append(float(dp))
                    l2_all.append(float(dl2))
                    true_all.append(gd)
                    if hit:
                        pred_occ.append(float(dp))
                        l2_occ.append(float(dl2))
                        true_occ.append(gd)
                    ep_pts.append([round(s_xz[0], 2), round(s_xz[1], 2), round(gd, 2), round(eu, 2), round(float(dp), 3), int(hit)])
                per_ep_samples[int(e)] = {
                    "tower_center": [round(tc[0], 2), round(tc[1], 2)],
                    "pillars": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in pillars[e] if p[2] > 0.5],
                    "lighting": int(lighting[e]),
                    "points": ep_pts,
                }
        (exp_root / arm / "geodesic_val_samples.json").write_text(json.dumps(per_ep_samples), encoding="utf-8")

        # Full-val (4,980 windows) k=1..5 autoregressive rollouts + Action-Counterfactual sensitivity
        Z_all = torch.from_numpy(va_z[w_idx]).to(dev)
        act_real = stats.normalize(w_act).astype(np.float32)
        act_shuf = np.roll(act_real, shift=len(w_idx) // 2, axis=0)

        def _enc_act(arr: np.ndarray) -> torch.Tensor:
            outs = []
            with torch.inference_mode():
                for i in range(0, len(arr), 256):
                    outs.append(model.action_encoder(torch.from_numpy(arr[i : i + 256]).to(dev)).cpu())
            return torch.cat(outs, dim=0).to(dev)

        A_real = _enc_act(act_real)
        A_shuf = _enc_act(act_shuf)

        def _roll(A_t: torch.Tensor) -> Tuple[Dict[str, float], Dict[str, float], np.ndarray]:
            rk, ck = {}, {}
            k1_win = None
            with torch.inference_mode():
                cur_h = Z_all[:, :HISTORY_SIZE].clone()
                for k in range(1, NUM_FRAMES - HISTORY_SIZE + 1):
                    preds = [model.predict(cur_h[i : i + 256], A_t[i : i + 256, k - 1 : k - 1 + HISTORY_SIZE])[:, -1:, :] for i in range(0, len(Z_all), 256)]
                    pn = torch.cat(preds, dim=0)
                    tn = Z_all[:, HISTORY_SIZE + k - 1 : HISTORY_SIZE + k, :]
                    lo = Z_all[:, HISTORY_SIZE - 1 : HISTORY_SIZE, :]
                    ew = ((pn - tn) ** 2).mean(dim=(1, 2)).cpu().numpy()
                    cw = ((lo - tn) ** 2).mean(dim=(1, 2)).cpu().numpy()
                    rk[f"k={k}"] = round(float(ew.mean()), 5)
                    ck[f"k={k}"] = round(float(cw.mean()), 5)
                    if k == 1:
                        k1_win = ew
                    cur_h = torch.cat([cur_h[:, 1:], pn], dim=1)
            assert k1_win is not None
            return rk, ck, k1_win

        roll_real, copy_k, k1_win = _roll(A_real)
        roll_shuf, _, _ = _roll(A_shuf)
        k1_ci = episode_cluster_bootstrap_ci([float(k1_win[w_ep == e].mean()) for e in val_eps], seed=SEED)

        arm_sum = {
            "cov_eff_rank_h": cov_h,
            "cov_eff_rank_h_ci95": cov_h_ci,
            "cov_eff_rank_z": cov_z,
            "corr_eff_rank_h": corr_h,
            "corr_eff_rank_h_ci95": corr_h_ci,
            "corr_eff_rank_z": corr_z,
            "high_dof_probes_h": probes_h,
            "high_dof_probes_z": probes_z,
            "geodesic_spearman_overall": spearman_rank_corr(pred_all, true_all),
            "geodesic_spearman_occluded_detour": spearman_rank_corr(pred_occ, true_occ),
            "latent_l2_spearman_overall": spearman_rank_corr(l2_all, true_all),
            "latent_l2_spearman_occluded_detour": spearman_rank_corr(l2_occ, true_occ),
            "geodesic_occluded_pairs": int(len(pred_occ)),
            "rollout_mse": roll_real,
            "rollout_k1_ci95": list(k1_ci),
            "copy_last_mse": copy_k,
            "k1_gain_vs_copy": round(copy_k["k=1"] / max(roll_real["k=1"], 1e-9), 2),
            "k5_gain_vs_copy": round(copy_k["k=5"] / max(roll_real["k=5"], 1e-9), 2),
            "k1_shuffled_over_real_ratio": round(roll_shuf["k=1"] / max(roll_real["k=1"], 1e-9), 2),
            "brake_cfg": brake_cfg,
            "geodesic_train_info": train_info,
        }
        summary["arms"][arm] = arm_sum
        print(
            f"[v2_eval] {arm} ({time.perf_counter()-ta:.1f}s): cov_h={cov_h} {cov_h_ci} | corr_h={corr_h} {corr_h_ci} | "
            f"tower_R2=({probes_h['tower_x']}, {probes_h['tower_z']}) | geo_rho={arm_sum['geodesic_spearman_overall']} "
            f"(occ={arm_sum['geodesic_spearman_occluded_detour']} vs L2={arm_sum['latent_l2_spearman_occluded_detour']}) | "
            f"k1={roll_real['k=1']} (shuf={arm_sum['k1_shuffled_over_real_ratio']}x)"
        )

    out_logs = root / "data" / "logs" / "v2_all_arms_summary.json"
    out_logs.parent.mkdir(parents=True, exist_ok=True)
    out_logs.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (exp_root / "v2_all_arms_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved {out_logs} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
