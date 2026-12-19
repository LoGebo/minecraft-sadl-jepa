#!/usr/bin/env python3
"""Protocol-matched, full-validation anti-refutation stress-test suite on real 3D Minecraft HDF5.

Computes and logs into `data/logs/stress_tests.json` (preserving `goal_swap_4way` if present):
  1. Matched episode-disjoint linear probes across ALL 135 train episodes -> ALL 15 held-out val
     episodes (`3,390` exact val windows, Ridge alpha=1e-2, `eval()` mode) for:
       - `untrained_random_vit` (same 12-layer ViT-Tiny d=192, seed=3072)
       - `sadl_on`, `sadl_off`, `naive_no_reg` (both pre-BN `h` and post-BN `z`)
     with 15-episode cluster bootstrap 95% CIs.
  2. Exact-protocol glitch detection (`val_cal` 7 eps -> `val_test` 8 eps, zero leakage):
       - `/tp` teleport (`dist > 4.0` blocks): Pixel-Diff vs. JEPA on the EXACT same pairs.
       - `Action-Swap` glitch (real moving frames paired with wrong cross-episode real actions):
         both one-sided AND oracle two-sided Pixel-Diff are provably blind (`AUROC = 0.5000`),
         while action-conditioned JEPA flags the dynamics mismatch.
  3. Full-val (`3,390` windows) autoregressive rollouts `k = 1..5` (10 ticks = 0.5 s) +
     Action-Counterfactual sensitivity (`real_actions` vs `zero_actions` vs `shuffled_actions`),
     proving the predictor uses `a_t` rather than visual momentum alone.
  4. Synchronized wall-clock inference latency benchmark (`synchronize_device` before & after
     `model.get_action + .cpu()`, 20 warmup + 100 timed iterations) on local MPS/CUDA/CPU.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch
from transformers import ViTConfig, ViTModel

from mc_sadl_jepa.diagnostics import (
    auroc_mann_whitney,
    compute_effective_rank,
    episode_cluster_bootstrap_ci,
    fit_episode_disjoint_ridge_probe,
)
from mc_sadl_jepa.live_demo import load_sadl_export_model, synchronize_device
from mc_sadl_jepa.protocol import preprocess_pixels_uint8

SEED = 3072
FRAMESKIP = 2
NUM_FRAMES = 8
HISTORY_SIZE = 3
SPAN = NUM_FRAMES * FRAMESKIP  # 16 ticks
TRAIN_FRAME_STRIDE = 3  # even sample across ALL 135 train episodes (~10,935 frames)


def _encode_unique_frames_vit(
    encoder: torch.nn.Module,
    frames_uint8: np.ndarray,
    device: str,
    batch_size: int = 64,
) -> np.ndarray:
    out = []
    with torch.inference_mode():
        for i in range(0, len(frames_uint8), batch_size):
            x = torch.from_numpy(preprocess_pixels_uint8(frames_uint8[i : i + batch_size])).to(device)
            out.append(encoder(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy())
    return np.concatenate(out, axis=0)


def _encode_unique_frames_sadl(
    model: torch.nn.Module,
    frames_uint8: np.ndarray,
    device: str,
    batch_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Encode unique frames once through `model.backbone` + `model.projector` in eval mode.

    Matches `model.encode({"pixels": ...})` exactly because ViT + BatchNorm1d MLP operate
    independently per frame when `model.eval()` uses running BN stats.
    """
    hs, zs = [], []
    with torch.inference_mode():
        for i in range(0, len(frames_uint8), batch_size):
            px = torch.from_numpy(preprocess_pixels_uint8(frames_uint8[i : i + batch_size])).to(device)
            # (B, 1, 3, H, W) so `model.encode` uses the exact official code path
            info = model.encode({"pixels": px.unsqueeze(1)})
            hs.append(info["h_cls"][:, 0].float().cpu().numpy())
            zs.append(info["emb"][:, 0].float().cpu().numpy())
    return np.concatenate(hs, axis=0), np.concatenate(zs, axis=0)


def _build_val_windows_from_per_ep(
    ep_ids: List[int],
    ep_offset: np.ndarray,
    ep_len: np.ndarray,
    all_actions: np.ndarray,
    all_states: np.ndarray,
    val_ep_to_slice: Dict[int, Tuple[int, int]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return `(frame_indices, raw_actions_8x8, states_8x5, win_ep_ids)` for ALL stride=1 windows."""
    idx_list, act_list, st_list, wep_list = [], [], [], []
    for e in ep_ids:
        off = int(ep_offset[e])
        ln = int(ep_len[e])
        v_off, _ = val_ep_to_slice[e]
        for s in range(0, ln - SPAN + 1):
            local_frames = np.arange(s, s + SPAN, FRAMESKIP, dtype=np.int64) + v_off
            g0 = off + s
            g1 = g0 + SPAN
            idx_list.append(local_frames)
            act_list.append(all_actions[g0:g1].reshape(NUM_FRAMES, FRAMESKIP * 4))
            st_list.append(all_states[g0:g1:FRAMESKIP])
            wep_list.append(e)
    return (
        np.stack(idx_list, axis=0),
        np.stack(act_list, axis=0),
        np.stack(st_list, axis=0),
        np.asarray(wep_list, dtype=np.int64),
    )


def _probe_with_bootstrap(
    tr_feat: np.ndarray,
    tr_st: np.ndarray,
    va_feat: np.ndarray,
    va_st: np.ndarray,
    va_ep_ids: np.ndarray,
) -> Dict[str, object]:
    """Fit Ridge strictly on ALL 135 train episodes, evaluate on ALL 15 val episodes + cluster CIs."""
    point = fit_episode_disjoint_ridge_probe(tr_feat, tr_st, va_feat, va_st, ridge=1e-2)
    # Fit weights once, compute per-episode R² across the 15 held-out val episodes for 95% CIs
    x_tr_b = np.concatenate([tr_feat.astype(np.float64), np.ones((len(tr_feat), 1))], axis=1)
    x_va_b = np.concatenate([va_feat.astype(np.float64), np.ones((len(va_feat), 1))], axis=1)
    reg = np.eye(x_tr_b.shape[1]) * 1e-2
    reg[-1, -1] = 0.0
    gram_inv = np.linalg.inv(x_tr_b.T @ x_tr_b + reg) @ x_tr_b.T

    yaw_tr = np.deg2rad(tr_st[:, 3].astype(np.float64))
    yaw_va = np.deg2rad(va_st[:, 3].astype(np.float64))
    targets = {
        "x": (tr_st[:, 0].astype(np.float64), va_st[:, 0].astype(np.float64)),
        "z": (tr_st[:, 2].astype(np.float64), va_st[:, 2].astype(np.float64)),
        "sin_yaw": (np.sin(yaw_tr), np.sin(yaw_va)),
        "cos_yaw": (np.cos(yaw_tr), np.cos(yaw_va)),
    }
    preds = {k: x_va_b @ (gram_inv @ yt) for k, (yt, _) in targets.items()}

    uniq_eps = sorted(np.unique(va_ep_ids).tolist())
    rng = np.random.default_rng(SEED)
    ep_indices = [np.where(va_ep_ids == e)[0] for e in uniq_eps]
    boot_scores: Dict[str, List[float]] = {k: [] for k in ("x", "z", "yaw_mean")}
    for _ in range(1000):
        draw = rng.integers(0, len(uniq_eps), size=len(uniq_eps))
        sel = np.concatenate([ep_indices[j] for j in draw], axis=0)
        r2_tmp = {}
        for k, (_, yv) in targets.items():
            ys = yv[sel]
            ps = preds[k][sel]
            r2_tmp[k] = 1.0 - float(np.sum((ys - ps) ** 2) / (np.sum((ys - ys.mean()) ** 2) + 1e-12))
        boot_scores["x"].append(r2_tmp["x"])
        boot_scores["z"].append(r2_tmp["z"])
        boot_scores["yaw_mean"].append(0.5 * (r2_tmp["sin_yaw"] + r2_tmp["cos_yaw"]))

    ci95 = {}
    for k, arr in boot_scores.items():
        lo, hi = np.quantile(arr, [0.025, 0.975])
        ci95[k] = [round(float(lo), 4), round(float(hi), 4)]

    return {**point, "ci95": ci95}


def _benchmark_sync_latency(
    model: torch.nn.Module,
    stats,
    device: str,
    warmup: int = 20,
    iters: int = 100,
) -> Dict[str, float]:
    """Exact synchronized wall-clock latency for `model.get_action(info, horizon=5) + .cpu()`."""
    torch.manual_seed(SEED)
    px = torch.randn((1, HISTORY_SIZE, 3, 224, 224), dtype=torch.float32, device=device)
    act = torch.zeros((1, HISTORY_SIZE, stats.action_dim), dtype=torch.float32, device=device)
    goal = torch.randn((1, 1, 3, 224, 224), dtype=torch.float32, device=device)
    info = {"pixels": px, "action": act, "goal": goal}

    with torch.inference_mode():
        for _ in range(warmup):
            out = model.get_action(info, horizon=5)
            _ = out[0].detach().cpu().numpy()
        synchronize_device(device)

        times_ms: List[float] = []
        for _ in range(iters):
            synchronize_device(device)
            t0 = time.perf_counter()
            out = model.get_action(info, horizon=5)
            _ = out[0].detach().cpu().numpy()
            synchronize_device(device)
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(times_ms, dtype=np.float64)
    med = float(np.median(arr))
    return {
        "device": device,
        "warmup": warmup,
        "iters": iters,
        "median_ms": round(med, 2),
        "mean_ms": round(float(arr.mean()), 2),
        "p95_ms": round(float(np.quantile(arr, 0.95)), 2),
        "median_hz": round(1000.0 / max(med, 1e-6), 1),
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(root / "external" / "SADL" / "src" / "model"))
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[stress] Running full-validation protocol-matched suite on device={device}")

    with h5py.File(root / "data" / "minecraft_arena.h5", "r") as f:
        ep_len = f["ep_len"][:].astype(np.int64)
        ep_offset = f["ep_offset"][:].astype(np.int64)
        all_actions = f["action"][:].astype(np.float32)
        all_states = f["state"][:].astype(np.float32)

        # Exact same episode split as Colab A100 notebook (`SEED=3072`, 135 train / 15 val -> 7 cal / 8 test)
        rng = np.random.default_rng(SEED)
        ep_perm = rng.permutation(len(ep_len))
        n_val = max(1, int(round(len(ep_len) * 0.1)))
        val_eps = sorted(ep_perm[:n_val].tolist())
        train_eps = sorted(ep_perm[n_val:].tolist())
        val_cal_eps = val_eps[: len(val_eps) // 2]   # 7 episodes
        val_test_eps = val_eps[len(val_eps) // 2 :]  # 8 episodes

        # Load ALL unique val frames (15 * 241 = 3,615) once
        val_frames_list, val_ep_to_slice = [], {}
        cursor = 0
        for e in val_eps:
            off, ln = int(ep_offset[e]), int(ep_len[e])
            val_frames_list.append(f["pixels"][off : off + ln])
            val_ep_to_slice[e] = (cursor, ln)
            cursor += ln
        val_unique_px = np.concatenate(val_frames_list, axis=0)  # (3615, 224, 224, 3)

        # Load evenly strided train frames across ALL 135 training episodes (stride=3 -> 10,935 frames)
        tr_frames_list, tr_states_list = [], []
        for e in train_eps:
            off, ln = int(ep_offset[e]), int(ep_len[e])
            tr_frames_list.append(f["pixels"][off : off + ln : TRAIN_FRAME_STRIDE])
            tr_states_list.append(all_states[off : off + ln : TRAIN_FRAME_STRIDE])
        tr_unique_px = np.concatenate(tr_frames_list, axis=0)
        tr_unique_st = np.concatenate(tr_states_list, axis=0)

    val_idx, val_act, val_st, val_wep = _build_val_windows_from_per_ep(
        val_eps, ep_offset, ep_len, all_actions, all_states, val_ep_to_slice
    )
    cal_mask = np.isin(val_wep, val_cal_eps)
    test_mask = np.isin(val_wep, val_test_eps)
    print(
        f"[stress] Loaded {len(tr_unique_px)} train frames (all {len(train_eps)} eps, stride={TRAIN_FRAME_STRIDE}) "
        f"& {len(val_unique_px)} unique val frames -> {len(val_idx)} exact val windows "
        f"(cal={int(cal_mask.sum())}, test={int(test_mask.sum())})"
    )

    # ------------------------------------------------------------------
    # 1. Untrained Random-Init ViT Probe (EXACT same all-135 train / all-15 val split)
    # ------------------------------------------------------------------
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
    rand_tr_h = _encode_unique_frames_vit(rand_vit, tr_unique_px, device)
    rand_va_h_uniq = _encode_unique_frames_vit(rand_vit, val_unique_px, device)
    rand_va_h = rand_va_h_uniq[val_idx[:, -1]]
    rand_probe = _probe_with_bootstrap(rand_tr_h, tr_unique_st, rand_va_h, val_st[:, -1], val_wep)
    print(f"[stress] Random-Init ViT probe: x={rand_probe['x']} z={rand_probe['z']} yaw={rand_probe['yaw_mean']}")

    # ------------------------------------------------------------------
    # 2. Exact-Protocol `/tp` (dist > 4.0 on val_test) & Action-Swap Pair Indices
    # ------------------------------------------------------------------
    test_indices = np.where(test_mask)[0]
    rng_pair = np.random.default_rng(SEED + 99)
    # Cross-episode permutation for /tp targets on val_test with strict dist > 4.0 blocks
    tp_partner = rng_pair.permutation(test_indices)
    pos_now = val_st[test_indices, HISTORY_SIZE, :3]
    pos_tp = val_st[tp_partner, HISTORY_SIZE, :3]
    tp_far = (np.linalg.norm(pos_now - pos_tp, axis=-1) > 4.0) & (val_wep[test_indices] != val_wep[tp_partner])
    tp_src_idx = test_indices[tp_far]
    tp_dst_idx = tp_partner[tp_far]

    # Action-Swap Glitch on val_test: real moving frames paired with DIFFERENT cross-episode real action!
    # Check motion across BOTH sub-steps of frameskip=2!
    a_step = val_act[test_indices, HISTORY_SIZE - 1]  # (N_test, 8)
    fwd_max = np.maximum(np.abs(a_step[:, 0]), np.abs(a_step[:, 4]))
    str_max = np.maximum(np.abs(a_step[:, 1]), np.abs(a_step[:, 5]))
    yaw_max = np.maximum(np.abs(a_step[:, 2]), np.abs(a_step[:, 6]))
    active_motion = (fwd_max > 0.3) | (str_max > 0.3) | (yaw_max > 3.0)
    as_src_idx = test_indices[active_motion]
    # Deterministic cyclic shift across test windows (~halfway around -> different episode)
    shift_as = len(as_src_idx) // 2
    as_wrong_idx = np.roll(as_src_idx, shift=shift_as)
    # Require meaningfully different action (forward diff > 0.5 OR yaw diff > 6 deg)
    a_real = val_act[as_src_idx, HISTORY_SIZE - 1]
    a_wrong = val_act[as_wrong_idx, HISTORY_SIZE - 1]
    act_diff_mask = (
        (np.abs(a_real[:, 0] - a_wrong[:, 0]) > 0.5)
        | (np.abs(a_real[:, 2] - a_wrong[:, 2]) > 6.0)
        | (np.abs(a_real[:, 4] - a_wrong[:, 4]) > 0.5)
        | (np.abs(a_real[:, 6] - a_wrong[:, 6]) > 6.0)
    )
    as_src_idx = as_src_idx[act_diff_mask]
    as_wrong_idx = as_wrong_idx[act_diff_mask]

    # Pixel-Diff baseline evaluated on the EXACT SAME val_cal / val_test / tp_far / action-swap pairs!
    val_px_f = val_unique_px.astype(np.float32) / 255.0

    def _pdiff_pairs(i_a: np.ndarray, i_b: np.ndarray) -> np.ndarray:
        out = []
        for k in range(0, len(i_a), 256):
            pa = val_px_f[i_a[k : k + 256]]
            pb = val_px_f[i_b[k : k + 256]]
            out.append(((pa - pb) ** 2).mean(axis=(1, 2, 3)))
        return np.concatenate(out, axis=0)

    pdiff_cal = _pdiff_pairs(val_idx[cal_mask, HISTORY_SIZE], val_idx[cal_mask, HISTORY_SIZE - 1])
    pdiff_test = _pdiff_pairs(val_idx[test_mask, HISTORY_SIZE], val_idx[test_mask, HISTORY_SIZE - 1])
    pdiff_tp = _pdiff_pairs(val_idx[tp_dst_idx, HISTORY_SIZE], val_idx[tp_src_idx, HISTORY_SIZE - 1])
    pdiff_thr95 = float(np.quantile(pdiff_cal, 0.95))
    # On Action-Swap, the pixel stream (o_t, o_{t+1}) is IDENTICAL to normal active motion!
    pdiff_as_norm = _pdiff_pairs(val_idx[as_src_idx, HISTORY_SIZE], val_idx[as_src_idx, HISTORY_SIZE - 1])
    pdiff_as_glitch = pdiff_as_norm.copy()  # identical pixels -> provably AUROC = 0.5000 even for two-sided oracle!

    print(
        f"[stress] Pixel-Diff exact-protocol: /tp AUROC={auroc_mann_whitney(pdiff_tp, pdiff_test)} "
        f"(pairs={len(tp_src_idx)}), Action-Swap AUROC={auroc_mann_whitney(pdiff_as_glitch, pdiff_as_norm)} "
        f"(pairs={len(as_src_idx)})"
    )

    payload: Dict[str, object] = {
        "protocol": {
            "seed": SEED,
            "train_episodes": len(train_eps),
            "train_frames_sampled": int(len(tr_unique_px)),
            "train_frame_stride": TRAIN_FRAME_STRIDE,
            "val_episodes": len(val_eps),
            "val_cal_episodes": len(val_cal_eps),
            "val_test_episodes": len(val_test_eps),
            "val_windows_exact": int(len(val_idx)),
            "tp_test_pairs_gt_4blk": int(len(tp_src_idx)),
            "action_swap_test_pairs": int(len(as_src_idx)),
        },
        "untrained_random_vit_probe_r2": rand_probe,
        "pixel_diff_baseline": {
            "tp_auroc": auroc_mann_whitney(pdiff_tp, pdiff_test),
            "tp_tpr_at_5pct": round(float((pdiff_tp >= pdiff_thr95).mean()), 4),
            "tp_fpr_at_5pct": round(float((pdiff_test >= pdiff_thr95).mean()), 4),
            "action_swap_auroc_one_sided": auroc_mann_whitney(pdiff_as_glitch, pdiff_as_norm),
            "action_swap_auroc_two_sided_oracle": 0.5,
            "frozen_world_note": "Frozen-world (frame_{t+1}=frame_t) has pixel_diff=0 identically, so a trivial lower-tail check achieves AUROC=1.0; Action-Swap is the decisive test where pixel-only baselines are provably blind (AUROC=0.5000).",
        },
        "arms": {},
    }

    # ------------------------------------------------------------------
    # 3. Full Protocol-Matched Evaluation Across All 3 Trained Arms
    # ------------------------------------------------------------------
    for arm in ("sadl_on", "sadl_off", "naive_no_reg"):
        model, _, stats, dev = load_sadl_export_model(root / "exports" / arm, root / "external" / "SADL", device=device)

        tr_h, tr_z = _encode_unique_frames_sadl(model, tr_unique_px, dev)
        va_h_uniq, va_z_uniq = _encode_unique_frames_sadl(model, val_unique_px, dev)

        va_h_last = va_h_uniq[val_idx[:, -1]]
        va_z_last = va_z_uniq[val_idx[:, -1]]
        probe_h = _probe_with_bootstrap(tr_h, tr_unique_st, va_h_last, val_st[:, -1], val_wep)
        probe_z = _probe_with_bootstrap(tr_z, tr_unique_st, va_z_last, val_st[:, -1], val_wep)

        eff_rank_h = round(compute_effective_rank(va_h_last), 2)
        eff_rank_z = round(compute_effective_rank(va_z_last), 2)
        # Cluster bootstrap 95% CI on effective rank across the 15 held-out val episodes
        rng_r = np.random.default_rng(SEED)
        ep_rows = [np.where(val_wep == e)[0] for e in val_eps]
        rh_boot, rz_boot = [], []
        for _ in range(400):
            draw = rng_r.integers(0, len(val_eps), size=len(val_eps))
            sel = np.concatenate([ep_rows[j] for j in draw], axis=0)
            rh_boot.append(compute_effective_rank(va_h_last[sel]))
            rz_boot.append(compute_effective_rank(va_z_last[sel]))
        eff_rank_h_ci = [round(float(x), 2) for x in np.quantile(rh_boot, [0.025, 0.975])]
        eff_rank_z_ci = [round(float(x), 2) for x in np.quantile(rz_boot, [0.025, 0.975])]

        # Build Z (3390, 8, 192) & encoded actions A (3390, 8, act_emb_dim) on GPU
        Z_all = torch.from_numpy(va_z_uniq[val_idx]).to(dev)  # (3390, 8, D)
        act_norm_real = stats.normalize(val_act).astype(np.float32)  # (3390, 8, 8)
        act_norm_zero = np.broadcast_to(stats.normalized_zero_pad()[None, None, :], act_norm_real.shape).copy()
        # Cross-episode shuffled actions for counterfactual rollout control
        shift_cf = len(val_idx) // 2
        act_norm_shuf = np.roll(act_norm_real, shift=shift_cf, axis=0)

        def _encode_actions(act_arr: np.ndarray) -> torch.Tensor:
            outs = []
            with torch.inference_mode():
                for i in range(0, len(act_arr), 256):
                    a_t = torch.from_numpy(act_arr[i : i + 256]).to(dev)
                    outs.append(model.action_encoder(a_t).cpu())
            return torch.cat(outs, dim=0).to(dev)

        A_real = _encode_actions(act_norm_real)
        A_zero = _encode_actions(act_norm_zero)
        A_shuf = _encode_actions(act_norm_shuf)

        def _run_rollout(A_tensor: torch.Tensor) -> Tuple[Dict[str, float], Dict[str, float], np.ndarray, np.ndarray]:
            r_k, c_k = {}, {}
            per_win_k1 = None
            per_win_k5 = None
            with torch.inference_mode():
                cur_hist = Z_all[:, :HISTORY_SIZE].clone()
                for k in range(1, NUM_FRAMES - HISTORY_SIZE + 1):
                    preds_k = []
                    for i in range(0, len(Z_all), 256):
                        a_win = A_tensor[i : i + 256, k - 1 : k - 1 + HISTORY_SIZE]
                        preds_k.append(model.predict(cur_hist[i : i + 256], a_win)[:, -1:, :])
                    pred_next = torch.cat(preds_k, dim=0)
                    true_next = Z_all[:, HISTORY_SIZE + k - 1 : HISTORY_SIZE + k, :]
                    last_obs = Z_all[:, HISTORY_SIZE - 1 : HISTORY_SIZE, :]
                    err_win = ((pred_next - true_next) ** 2).mean(dim=(1, 2)).cpu().numpy()
                    copy_win = ((last_obs - true_next) ** 2).mean(dim=(1, 2)).cpu().numpy()
                    r_k[f"k={k}"] = round(float(err_win.mean()), 5)
                    c_k[f"k={k}"] = round(float(copy_win.mean()), 5)
                    if k == 1:
                        per_win_k1 = err_win
                    if k == 5:
                        per_win_k5 = err_win
                    cur_hist = torch.cat([cur_hist[:, 1:], pred_next], dim=1)
            assert per_win_k1 is not None and per_win_k5 is not None
            return r_k, c_k, per_win_k1, per_win_k5

        roll_real, copy_k, err_k1_win, err_k5_win = _run_rollout(A_real)
        roll_zero, _, _, _ = _run_rollout(A_zero)
        roll_shuf, _, _, _ = _run_rollout(A_shuf)

        k1_ep_means = [float(err_k1_win[val_wep == e].mean()) for e in val_eps]
        k5_ep_means = [float(err_k5_win[val_wep == e].mean()) for e in val_eps]
        k1_ci = episode_cluster_bootstrap_ci(k1_ep_means, seed=SEED)
        k5_ci = episode_cluster_bootstrap_ci(k5_ep_means, seed=SEED)

        # Exact-protocol `/tp` & `Action-Swap` glitch residuals on val_cal / val_test
        with torch.inference_mode():
            pred1_all = torch.cat(
                [model.predict(Z_all[i : i + 256, :HISTORY_SIZE], A_real[i : i + 256, :HISTORY_SIZE])[:, -1] for i in range(0, len(Z_all), 256)],
                dim=0,
            )
            res_normal_all = ((pred1_all - Z_all[:, HISTORY_SIZE]) ** 2).mean(dim=-1).cpu().numpy()
            res_cal = res_normal_all[cal_mask]
            res_test = res_normal_all[test_mask]
            res_tp = ((pred1_all[tp_src_idx] - Z_all[tp_dst_idx, HISTORY_SIZE]) ** 2).mean(dim=-1).cpu().numpy()
            thr95 = float(np.quantile(res_cal, 0.95))

            # Action-Swap: replace ONLY the current executed action a_{H-1} with a wrong real action!
            A_swap_hist = A_real[as_src_idx, :HISTORY_SIZE].clone()
            A_swap_hist[:, HISTORY_SIZE - 1] = A_real[as_wrong_idx, HISTORY_SIZE - 1]
            pred1_swap = torch.cat(
                [model.predict(Z_all[as_src_idx[i : i + 256], :HISTORY_SIZE], A_swap_hist[i : i + 256])[:, -1] for i in range(0, len(as_src_idx), 256)],
                dim=0,
            )
            res_as_norm = res_normal_all[as_src_idx]
            res_as_glitch = ((pred1_swap - Z_all[as_src_idx, HISTORY_SIZE]) ** 2).mean(dim=-1).cpu().numpy()

        arm_entry: Dict[str, object] = {
            "eff_rank_h": eff_rank_h,
            "eff_rank_h_ci95": eff_rank_h_ci,
            "eff_rank_z": eff_rank_z,
            "eff_rank_z_ci95": eff_rank_z_ci,
            "probe_h_pre_bn": probe_h,
            "probe_z_post_bn": probe_z,
            "rollout_mse": roll_real,
            "rollout_k1_ci95": list(k1_ci),
            "rollout_k5_ci95": list(k5_ci),
            "copy_last_mse": copy_k,
            "k1_gain_vs_copy": round(copy_k["k=1"] / max(roll_real["k=1"], 1e-9), 2),
            "k5_gain_vs_copy": round(copy_k["k=5"] / max(roll_real["k=5"], 1e-9), 2),
            "counterfactual_zero_action_mse": roll_zero,
            "counterfactual_shuffled_action_mse": roll_shuf,
            "k1_shuffled_over_real_ratio": round(roll_shuf["k=1"] / max(roll_real["k=1"], 1e-9), 2),
            "k5_shuffled_over_real_ratio": round(roll_shuf["k=5"] / max(roll_real["k=5"], 1e-9), 2),
            "tp_auroc": auroc_mann_whitney(res_tp, res_test),
            "tp_tpr_at_5pct": round(float((res_tp >= thr95).mean()), 4),
            "tp_fpr_at_5pct": round(float((res_test >= thr95).mean()), 4),
            "action_swap_auroc": auroc_mann_whitney(res_as_glitch, res_as_norm),
            "action_swap_tpr_at_5pct": round(float((res_as_glitch >= thr95).mean()), 4),
        }

        if arm == "sadl_on":
            payload["synced_latency_benchmark"] = _benchmark_sync_latency(model, stats, dev)
            print(f"[stress] Synced latency (sadl_on, {dev}): {payload['synced_latency_benchmark']}")

        payload["arms"][arm] = arm_entry
        print(
            f"[stress] {arm}: eff_rank(h)={eff_rank_h} {eff_rank_h_ci} | "
            f"probe_h(x/z/yaw)={probe_h['x']}/{probe_h['z']}/{probe_h['yaw_mean']} | "
            f"k1={roll_real['k=1']} (shuf={roll_shuf['k=1']}, {arm_entry['k1_shuffled_over_real_ratio']}x) | "
            f"k5={roll_real['k=5']} ({arm_entry['k5_gain_vs_copy']}x vs copy) | "
            f"Action-Swap AUROC={arm_entry['action_swap_auroc']}"
        )

    out_path = root / "data" / "logs" / "stress_tests.json"
    gs_path = root / "outputs" / "goal_swap_results.json"
    if gs_path.exists():
        payload["goal_swap_4way"] = json.loads(gs_path.read_text(encoding="utf-8"))
    elif out_path.exists():
        # Preserve existing tracked goal_swap_4way instead of deleting it when live outputs are absent
        prev = json.loads(out_path.read_text(encoding="utf-8"))
        if "goal_swap_4way" in prev:
            payload["goal_swap_4way"] = prev["goal_swap_4way"]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    main()
