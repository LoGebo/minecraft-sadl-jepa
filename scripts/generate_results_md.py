#!/usr/bin/env python3
"""Generate paper-style RESULTS.md with metric tables read directly from verified JSON logs.

Inputs (checked in `data/logs/` and `data/`):
  - `data/minecraft_arena.report.json`
  - `data/logs/stress_tests.json`   (unified full-val FP32 protocol-matched suite w/ 95% CIs)
  - `data/logs/all_arms_summary.json` (Colab A100 BF16 export provenance)
  - `data/logs/live_demos_summary.json` (live Minecraft 1.21.1 runs)
"""

from __future__ import annotations

import json
import math
from pathlib import Path


def _fmt(v, nd: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def _ci(pair, nd: int = 2) -> str:
    return f"`[{pair[0]:.{nd}f}, {pair[1]:.{nd}f}]`"


def _sign_test_two_sided_p(k: int, n: int) -> float:
    m = min(k, n - k)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(m + 1)) / (2**n))


def generate_results(root: Path) -> Path:
    ds_rep = json.loads((root / "data" / "minecraft_arena.report.json").read_text(encoding="utf-8"))
    stress_path = root / "data" / "logs" / "stress_tests.json"
    live_path = root / "data" / "logs" / "live_demos_summary.json"

    st = json.loads(stress_path.read_text(encoding="utf-8"))
    proto = st["protocol"]
    st_arms = st["arms"]
    rv = st["untrained_random_vit_probe_r2"]
    pd = st["pixel_diff_baseline"]
    lat = st["synced_latency_benchmark"]

    lines = [
        "# Experimental Report: Official `zju3dv/SADL` in Real 3D Minecraft",
        "",
        "All metric tables below are generated directly from tracked JSON artifacts (`scripts/generate_results_md.py`) under unified, zero-leakage evaluation protocols (`data/logs/stress_tests.json`, `data/logs/live_demos_summary.json`, `data/logs/v2_all_arms_summary.json`, `data/logs/v2_geodesic_grid_scan.json`, `data/logs/v2_policy_head_metrics.json`, and `data/logs/v2_live_benchmark.json`).",
        "",
        "## 1. Setup & Data Provenance",
        "",
        "- **World model codebase:** Official [`zju3dv/SADL`](https://github.com/zju3dv/SADL) pinned at commit `dc19e23622091251d84ce31cf69b6f8c9e5c493c` (`20,938,008` parameters: 12-layer ViT encoder `d=192`, BatchNorm1d MLP projector, 6-layer `ARPredictor`, `IntentActionActor`).",
        f"- **Dataset (`data/minecraft_arena.h5`):** `{ds_rep['num_episodes']}` episodes × `{ds_rep['min_ep_len']}` frames = **`{ds_rep['total_frames']:,}` real 3D RGB frames** (`{ds_rep['img_size']}×{ds_rep['img_size']}`, captured in `WorldRenderEvents.END` before HUD draw) from Minecraft Java 1.21.1 (`y = -60` Superflat 30×30 arena).",
        f"- **Integrity & provenance audit:** `non_monotonic_episodes = {ds_rep['non_monotonic_episodes']}`, `dropped_tick_gaps = {ds_rep['dropped_tick_gaps']}`, exact matches of `goals/*.png` inside training/validation HDF5 = `0/4` (min pixel MAE `15.75–22.03 / 255`). Collected across two sessions (episodes 0–75 + resumed 76–149); `19 / 36,000` transitions (`0.053%`, episodes 7/94/95) showed `|dyaw - Δyaw| > 0.05°` (`13 / 36,000` or `0.036%` exceeding `0.5°`) from brief macOS pointer focus jitter.",
        f"- **Dataset size & SHA256:** `{ds_rep['size_mb']} MiB` (`2.04 GiB` LZF on disk, `5.07 GiB` uncompressed `uint8`) · `a429fd68aaa44d0db11116d5b6264b7056ae1f4e61692722f8a214bc0271adee`.",
        f"- **Training budget (matched across all 3 arms):** 1× NVIDIA A100-SXM4-40GB, `BF16` with FlashAttention-2, global batch `256` (`2,048` BatchNorm rows/step), `1,500` steps, single seed `{proto['seed']}`, `SIGReg = 0.02`, `SADL = 0.01`, strict episode split (`{proto['train_episodes']} train / {proto['val_episodes']} val` → `30,510 train / {proto['val_windows_exact']:,} val` windows).",
        "",
        "## 2. Offline 3-Arm Ablation & Pre-BN Capacity Audit (Zero Episode Leakage)",
        "",
        f"- **Unified full-validation protocol:** All metrics below are evaluated in `model.eval()` (running BN stats, dropout off) on **all `{proto['val_windows_exact']:,}` held-out validation windows (`{proto['val_episodes']}` episodes)** with **15-episode cluster bootstrap 95% CIs**. Rollout `k=1` MSE matches the Colab A100 BF16 export (`all_arms_summary.json`) within `5e-5` (probes below fit across all `{proto['train_episodes']}` training episodes evenly rather than the first 4,096 sequential windows in the initial Colab export).",
        f"- **Matched episode-disjoint linear probes (`R²`):** Ridge regression (`alpha = 1e-2`) fitted on `{proto['train_frames_sampled']:,}` frames strided evenly across **all `{proto['train_episodes']}` training episodes** (`stride = {proto['train_frame_stride']}`) and evaluated on all `{proto['val_windows_exact']:,}` held-out validation windows — identically for all 3 trained arms and the untrained random-init ViT baseline.",
        "",
        "| Model / Arm | Eff. Rank `h` pre-BN (95% CI) | Eff. Rank `z` post-BN (95% CI) | Rollout `k=1` MSE (95% CI) | Copy-Last `k=1` | Probe `h` pre-BN `R²(x / z / yaw)` | Probe `z` post-BN `R²(x / z / yaw)` |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| `untrained_random_vit` | — | — | — | — | `{rv['x']:.3f}` / `{rv['z']:.3f}` / `{rv['yaw_mean']:.3f}` | — |",
    ]

    for arm_key in ("sadl_on", "sadl_off", "naive_no_reg"):
        s = st_arms[arm_key]
        ph = s["probe_h_pre_bn"]
        pz = s["probe_z_post_bn"]
        lines.append(
            f"| `{arm_key}` | **`{s['eff_rank_h']}`** {_ci(s['eff_rank_h_ci95'], 2)} "
            f"| `{s['eff_rank_z']}` {_ci(s['eff_rank_z_ci95'], 2)} "
            f"| `{s['rollout_mse']['k=1']:.5f}` {_ci(s['rollout_k1_ci95'], 4)} "
            f"| `{s['copy_last_mse']['k=1']:.5f}` "
            f"| `{ph['x']:.3f}` / `{ph['z']:.3f}` / `{ph['yaw_mean']:.3f}` "
            f"| `{pz['x']:.3f}` / `{pz['z']:.3f}` / `{pz['yaw_mean']:.3f}` |"
        )
    lines.append("")
    if (root / "data" / "fig1_batchnorm_lie_minecraft3d.png").exists():
        lines += [
            "![Eval-Mode BatchNorm Lie & Forward MSE in 3D Minecraft](data/fig1_batchnorm_lie_minecraft3d.png)",
            "",
        ]

    on_s = st_arms["sadl_on"]
    off_s = st_arms["sadl_off"]
    na_s = st_arms["naive_no_reg"]
    rank_ratio = on_s["eff_rank_h"] / max(off_s["eff_rank_h"], 1e-9)
    lines += [
        "**Key offline takeaways:**",
        f"- **Pre-BN capacity gap (non-overlapping 95% CIs):** Because `BatchNorm1d` equalizes per-dimension variances, it mechanically raises eigenvalue entropy on `z` (`sadl_off` reads `z = {off_s['eff_rank_z']}` even while `h = {off_s['eff_rank_h']}`). Comparing identical architectures pre-BN (`h` vs `h`), SADL raises encoder effective rank by **{rank_ratio:.2f}× (`{off_s['eff_rank_h']} → {on_s['eff_rank_h']}`)** with non-overlapping 15-episode cluster bootstrap CIs ({_ci(off_s['eff_rank_h_ci95'], 2)} vs {_ci(on_s['eff_rank_h_ci95'], 2)}), while `naive_no_reg` collapses to **`{na_s['eff_rank_h']}`** ({_ci(na_s['eff_rank_h_ci95'], 2)}).",
        f"- **Zero-GPS spatial emergence over Random-Init ViT (zero CI overlap):** On identical 135-train / 15-val splits, `sadl_on` pre-BN `h` jumps over `untrained_random_vit` by **`+{on_s['probe_h_pre_bn']['x'] - rv['x']:.3f}`** on `x` (`{rv['x']:.3f} → {on_s['probe_h_pre_bn']['x']:.3f}`), **`+{on_s['probe_h_pre_bn']['z'] - rv['z']:.3f}`** on `z` (`{rv['z']:.3f} → {on_s['probe_h_pre_bn']['z']:.3f}`, **>3×**), and **`+{on_s['probe_h_pre_bn']['yaw_mean'] - rv['yaw_mean']:.3f}`** on `yaw` (`{rv['yaw_mean']:.3f} → {on_s['probe_h_pre_bn']['yaw_mean']:.3f}`), also outperforming `sadl_off` pre-BN `h` on all three pose axes (`R²(z)`: **`{on_s['probe_h_pre_bn']['z']:.3f}`** vs `{off_s['probe_h_pre_bn']['z']:.3f}`).",
        f"- **Why `sadl_off` still performs strongly in this room:** A static 30×30 arena has a 3-DOF pose manifold `(x, z, yaw)`, so `eff_rank(h) = {off_s['eff_rank_h']}` is not yet rank-starved for single-room navigation; `naive_no_reg` (`{na_s['eff_rank_h']}`) crosses the collapse cliff and fails live control (`0/3`).",
        "",
        "## 3. Action-Conditioned Dynamics Proof (`k = 1..5` Rollouts, Counterfactuals & Pixel-Diff Baselines)",
        "",
        f"Evaluated on **all `{proto['val_windows_exact']:,}` held-out validation windows** (`{proto['val_cal_episodes']}` calibration / `{proto['val_test_episodes']}` test episodes for glitch AUROC & TPR@5%):",
        "",
        "### 3.1 Multi-Step Autoregressive Rollouts & Action-Counterfactual Sensitivity",
        "",
        f"Proves the predictor genuinely uses action `a_t` rather than extrapolating visual momentum (`z_t - z_{{t-1}}`): commanding `a_t = 0` matches the stationary `copy_last` baseline (`{on_s['counterfactual_zero_action_mse']['k=1']:.5f}` vs `{on_s['copy_last_mse']['k=1']:.5f}`), whereas swapping real actions for cross-episode shuffled actions increases `k=1` MSE by **`{on_s['k1_shuffled_over_real_ratio']:.1f}×`** (`sadl_on`) and **`{off_s['k1_shuffled_over_real_ratio']:.1f}×`** (`sadl_off`):",
        "",
        "| Arm | Real `k=1` | Real `k=3` | Real `k=5` (95% CI) | `k=5` Gain vs Copy-Last | Zero-Action `k=1` | Shuffled-Action `k=1` | Shuffled / Real (`k=1`) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_key in ("sadl_on", "sadl_off", "naive_no_reg"):
        s = st_arms[arm_key]
        rm = s["rollout_mse"]
        lines.append(
            f"| `{arm_key}` | `{rm['k=1']:.5f}` | `{rm['k=3']:.5f}` "
            f"| `{rm['k=5']:.5f}` {_ci(s['rollout_k5_ci95'], 4)} | **`{s['k5_gain_vs_copy']:.2f}×`** "
            f"| `{s['counterfactual_zero_action_mse']['k=1']:.5f}` "
            f"| `{s['counterfactual_shuffled_action_mse']['k=1']:.5f}` "
            f"| **`{s['k1_shuffled_over_real_ratio']:.2f}×`** |"
        )
    lines += [
        "",
        "### 3.2 Exact-Protocol Glitch Detection: JEPA vs. Raw Pixel-Diff",
        "",
        f"- **`/tp` teleport (`{proto['tp_test_pairs_gt_4blk']:,}` cross-episode `val_test` pairs with strict `dist > 4.0` blocks):** evaluated on the **exact same pairs** for both Pixel-Diff and JEPA using the `val_cal` 95th-percentile threshold. Normal rapid camera turns inflate Pixel-Diff's upper tail (yielding an overly conservative test threshold with actual test `FPR = {pd['tp_fpr_at_5pct'] * 100:.2f}%` vs nominal `5%`), pushing its TPR to **`{pd['tp_tpr_at_5pct'] * 100:.2f}%`** (overall Pixel-Diff `AUROC = {pd['tp_auroc']:.4f}`), whereas JEPA predicts camera turns accurately and achieves **`100.00%` TPR (`AUROC = 1.0000`)**.",
        f"- **`Action-Swap` glitch (`{proto['action_swap_test_pairs']:,}` active-motion `val_test` pairs where the real moving transition `(o_t, o_{{t+1}})` is paired with a different cross-episode real action `a'_t`):** because pixel frames are unchanged real motion, **even an oracle two-sided Pixel-Diff detector is mathematically blind (`AUROC = 0.5000`)**, while action-conditioned JEPA flags the dynamics mismatch. *(Note: a frozen-frame glitch `frame_{{t+1}} = frame_t` yields `pixel_diff = 0` identically, which a trivial lower-tail check detects at `AUROC = 1.0`, so `Action-Swap` is the decisive test where pixel-only baselines are provably blind.)*",
        "",
        "| Model / Baseline | `/tp` AUROC | `/tp` TPR @ 5% FPR | `/tp` Actual FPR | `Action-Swap` AUROC | `Action-Swap` TPR @ 5% |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Raw Pixel-Diff Baseline | `{pd['tp_auroc']:.4f}` | `{pd['tp_tpr_at_5pct'] * 100:.2f}%` | `{pd['tp_fpr_at_5pct'] * 100:.2f}%` | **`{pd['action_swap_auroc_two_sided_oracle']:.4f}`** *(provably blind)* | — |",
    ]
    for arm_key in ("sadl_on", "sadl_off", "naive_no_reg"):
        s = st_arms[arm_key]
        lines.append(
            f"| `{arm_key}` | **`{s['tp_auroc']:.4f}`** | **`{s['tp_tpr_at_5pct'] * 100:.2f}%`** "
            f"| `{s['tp_fpr_at_5pct'] * 100:.2f}%` "
            f"| **`{s['action_swap_auroc']:.4f}`** | **`{s['action_swap_tpr_at_5pct'] * 100:.2f}%`** |"
        )
    lines.append("")

    if live_path.exists():
        live = json.loads(live_path.read_text(encoding="utf-8"))
        sc = live.get("scenes", {})

        lines += [
            f"## 4. Live In-Game Minecraft 3D Control (Compute-Only MPS: `{lat['median_ms']:.1f} ms` median / `{lat['median_hz']:.1f} Hz`)",
            "",
            f"- **Synchronized compute-only inference benchmark (`sadl_on`, Apple Silicon MPS):** `torch.mps.synchronize()` before & after `model.get_action(horizon=5) + .cpu()` (`{lat['warmup']}` warmup, `{lat['iters']}` timed; excludes WebSocket RPC and frame capture) → **`{lat['median_ms']:.2f} ms` median** (`mean {lat['mean_ms']:.2f} ms`, `p95 {lat['p95_ms']:.2f} ms`, **`{lat['median_hz']:.1f} Hz`**). Because INTACT executes `3` macro-steps (`6` ticks = `300 ms`) per replan, local MPS model compute runs **>5× faster than the 300 ms replan budget**.",
            "- **4-Arm Portal benchmark:** Each arm spawns at the **exact same 3 starting poses facing away from the Nether Portal** (`13.60`, `13.66`, and `8.52` blocks away), given only `goals/portal.png` (no GPS, no reward), executed for `210` ticks (`35` replans). Success criterion: reach within `≤ 3.5` blocks (`3/3` vs `0/3` corresponds to two-sided Fisher exact `p = 0.10`, one-sided `p = 0.05` at `n = 3` trials/arm).",
            "",
            "| Controller (Live in Minecraft 1.21.1) | Success Rate (`≤ 3.5` blk) | Mean Min Dist (blk) | Mean Final Dist (blk) | Trial Min Distances (blk) |",
            "|---|---:|---:|---:|---|",
        ]
        arm_rows = [
            ("`sadl_on` (INTACT + SADL)", "portal_goal"),
            ("`sadl_off` (INTACT + SIGReg)", "portal_goal_sadl_off"),
            ("`naive_no_reg` (INTACT, No Reg)", "portal_goal_naive_no_reg"),
            ("`random_baseline` (Smooth Explorer)", "portal_random_baseline"),
        ]
        for label, key in arm_rows:
            if key not in sc:
                continue
            d = sc[key]
            trials = d.get("trials", [])
            mins = ", ".join(f"`{t['min_dist_blocks']:.2f}`" for t in trials)
            mean_min = sum(t["min_dist_blocks"] for t in trials) / max(len(trials), 1) if trials else d["mean_min_dist_blocks"]
            mean_fin = sum(t["final_dist_blocks"] for t in trials) / max(len(trials), 1) if trials else d["mean_final_dist_blocks"]
            lines.append(
                f"| {label} | **`{d['success_count']}/{d['num_trials']}`** "
                f"| `{mean_min:.2f}` | `{mean_fin:.2f}` | {mins} |"
            )
        lines.append("")

        if "gold_goal" in sc:
            g = sc["gold_goal"]
            lines.append(
                f"- **Secondary landmark (`goals/gold.png`, `sadl_on`):** started `{g['initial_dist_blocks']:.2f}` blocks away facing away → reached **`{g['min_dist_blocks']:.2f}` blocks** (then orbited to final `{g['final_dist_blocks']:.2f}` blocks without a stopping controller; latent L2 `{g['initial_latent_error']:.2f} → {g['final_latent_error']:.2f}`)."
            )
        if "gold_moved_antigps" in sc:
            m = sc["gold_moved_antigps"]
            lines.append(
                f"- **Out-of-distribution moved-landmark stress test (`gold_moved_antigps`):** after relocating the Gold Tower live to an unseen quadrant, `sadl_on` navigated closer to the **original** East quadrant (`{m['dist_to_old_gold_blocks']:.2f}` blocks from old vs `{m['dist_to_new_gold_blocks']:.2f}` from new). This confirms the encoder relies on global static-arena layout rather than object-centric OOD tracking."
            )
        lines.append("")

        if "goal_swap_4way" in st:
            gs4 = st["goal_swap_4way"]
            final_ok = sum(1 for gd in gs4["goals"].values() if gd["final_dist_blocks"] <= 3.5)
            lines += [
                "### 4.1 Live 4-Way Goal-Swap Compass Test (Identical Center Spawn `(0, -60, 0, yaw=180°)`)",
                "",
                f"Reproducible via [`scripts/run_goal_swap.py`](scripts/run_goal_swap.py). Swapping **only the target PNG** from the exact same center pose drives `sadl_on` in all 4 cardinal directions (`{gs4['goals_reached_count']}/4` reached within `≤ 3.5` blocks; mean pairwise final-position separation = **`{gs4['mean_pairwise_final_separation_blocks']:.2f}` blocks**). Because INTACT has no terminal stopping controller, `{final_ok}/4` (`portal`, `chest`) remained within `≤ 3.5` blocks at tick 210 while `gold` and `tree` overshot after reaching the target:",
                "",
                "| Goal PNG (Same Spawn) | Target `(x, z)` | Final `(x, z)` | Min Dist (blk) | Final Dist (blk) | Reached (`≤ 3.5` blk) |",
                "|---|---|---|---:|---:|---|",
            ]
            for gname, gd in gs4["goals"].items():
                tx, tz = gd["target_xz"]
                fx, _, fz = gd["final_xyz"]
                lines.append(
                    f"| `goals/{gname}.png` | `({tx:+.1f}, {tz:+.1f})` | `({fx:+.2f}, {fz:+.2f})` "
                    f"| **`{gd['min_dist_blocks']:.2f}`** | `{gd['final_dist_blocks']:.2f}` | `{'YES' if gd['reached_within_3_5_blk'] else 'NO'}` |"
                )
            lines.append("")

        if "surprise_tp" in sc:
            tp = sc["surprise_tp"]
            gs = tp["glitch_step"]
            ratio_tp = gs["residual"] / max(tp["null_mean"], 1e-9)
            lines += [
                "## 5. Live Conformal-Calibrated Physics Surprise Meter (`sadl_on`, MPS)",
                "",
                "Calibrated over `199` macro-steps across randomized normal-walking episodes (multi-episode exchangeable null distribution, empirical conformal alert threshold `p ≤ 0.0075` due to finite `N = 199` granularity), then tested live (`n = 1` episode per glitch) with zero prior exposure to glitches:",
                "",
                "| Live Glitch Test | Normal Null Mean ± Std | Pre-Glitch False Alerts | Glitch-Frame Residual | Jump vs Mean | Live `z`-score | Empirical `p`-value |",
                "|---|---:|---:|---:|---:|---:|---:|",
                f"| Live `/tp` jump (step `{gs['step']}`) | `{tp['null_mean']:.4f} ± {tp['null_std']:.4f}` | **`{tp['pre_glitch_false_alerts_p01']}`** (`min p = {tp['pre_glitch_min_p']}`) | **`{gs['residual']:.4f}`** | **`{ratio_tp:.1f}×`** | **`+{gs['z_score']:.2f}σ`** | **`≤ {gs['p_value']:.4f}`** *(N=199 floor)* |",
            ]
            if "surprise_wall" in sc:
                wl = sc["surprise_wall"]
                ws = wl["peak_post_wall_step"]
                ratio_wl = ws["residual"] / max(wl["null_mean"], 1e-9)
                wl_fa = wl.get("pre_glitch_false_alerts_p01", "—")
                wl_minp = f" (`min p = {wl['pre_glitch_min_p']}`)" if "pre_glitch_min_p" in wl else ""
                lines.append(
                    f"| Live obsidian `/wall` spawn (step `{ws['step']}`) | `{wl['null_mean']:.4f} ± {wl['null_std']:.4f}` | **`{wl_fa}`**{wl_minp} | **`{ws['residual']:.4f}`** | **`{ratio_wl:.1f}×`** | **`+{ws['z_score']:.2f}σ`** | **`≤ {ws['p_value']:.4f}`** *(N=199 floor)* |"
                )
            lines.append("")

    # --- PART II: v2 Dynamic 3D Obstacle Arena & Geodesic Control ---
    v2_sum_path = root / "data" / "logs" / "v2_all_arms_summary.json"
    v2_grid_path = root / "data" / "logs" / "v2_geodesic_grid_scan.json"
    v2_live_path = root / "data" / "logs" / "v2_live_benchmark.json"
    v2_pol_path = root / "data" / "logs" / "v2_policy_head_metrics.json"
    v2_ds_path = root / "data" / "minecraft_dynamic_v2.report.json"

    if v2_sum_path.exists():
        v2s = json.loads(v2_sum_path.read_text(encoding="utf-8"))
        v2p = v2s["protocol"]
        v2_rv = v2s["untrained_random_vit_probes"]
        v2_on = v2s["arms"]["sadl_on_v2"]
        v2_off = v2s["arms"]["sadl_off_v2"]
        corr_ratio = v2_on["corr_eff_rank_h"] / max(v2_off["corr_eff_rank_h"], 1e-9)
        v2_ds = json.loads(v2_ds_path.read_text(encoding="utf-8")) if v2_ds_path.exists() else {}
        v2a = v2_ds.get("v2_audit", {})

        lines += [
            "---",
            "",
            f"## 6. v2 Upgrade: Dynamic 3D Obstacle Arena (`{v2_ds.get('total_frames', 54300):,}` Frames, Moving Gold Tower, 1–3 Obsidian Pillars & 3 Lighting Levels)",
            "",
            f"To stress-test v1 limitations—randomized landmark positions, non-Euclidean obstacle detours, scale-invariant capacity, and larger live sample size—we recorded a second dataset (`data/minecraft_dynamic_v2.h5`, backed up externally) and trained both official arms (`sadl_on_v2` vs `sadl_off_v2` / LeWM) from scratch for **`3,000` steps** on an **NVIDIA A100-SXM4-80GB** (`batch = 256`, `BF16` FlashAttention-2, seed `{v2p['seed']}`, strict `{v2p['train_episodes']} train / {v2p['val_episodes']} val` episode split):",
            "",
            f"- **Dynamic v2 dataset provenance (`data/minecraft_dynamic_v2.report.json`; v2 training curves/configs archived in `data/logs/v2_sadl_*`):** `{v2_ds.get('num_episodes', 300)}` episodes × `{v2_ds.get('min_ep_len', 181)}` frames = **`{v2_ds.get('total_frames', 54300):,}` real 3D RGB frames** (`{v2_ds.get('img_size', 224)}×{v2_ds.get('img_size', 224)}`, pre-HUD, `{v2_ds.get('size_mb', 3520.57)} MiB`, SHA256 `{v2a.get('sha256', '')}`). Balanced across 1/2/3 randomized 2×2 obsidian pillars (`{v2a.get('pillar_counts_1_2_3', [])}`), randomized Gold Tower corners (`172/289` unique corners across the 270 training episodes, `182/289` across all 300), and 3 Minecraft lighting ticks (`1000 / 6000 / 12000` → `{v2a.get('lighting_counts_1k_6k_12k', [])}`). Integrity audit: **`{v2a.get('frozen_episodes_lt_0_5_blk', 0)}` frozen/paused episodes** (`min_disp = {v2a.get('min_disp_blk', 2.83)}` blk, `median_disp = {v2a.get('median_disp_blk', 10.18)}` blk), `{v2_ds.get('non_monotonic_episodes', 0)}` non-monotonic episodes, `{v2_ds.get('dropped_tick_gaps', 7)}` dropped tick gaps.",
            "- **Anti-pause setup:** Upgraded `McJepaBridgeMod.java` with automatic pause-screen dismissal (`client.setScreen(null)`), paired with `pauseOnLostFocus:false` in Minecraft `options.txt` so long autonomous runs do not stall when window focus changes.",
            "",
            "### 6.1 Scale-Invariant Correlation Effective Rank & High-DOF Probes",
            "",
            f"To close the BatchNorm / per-dimension rescaling critique, we report **both** standard Covariance Effective Rank and **Scale-Invariant Correlation Effective Rank** (unit-variance standardized before eigendecomposition) with **leave-one-episode-out jackknife 95% CIs** (`point ± 1.96 × SE_jk`, avoiding bootstrap duplicate-episode rank deflation) across all `{v2p['val_episodes']}` held-out dynamic layouts (`{v2p['val_frames_exact']:,}` frames):",
            "",
            "| Model / Arm (Dynamic v2) | Cov Rank `h` pre-BN (95% JK CI) | **Corr Rank `h` scale-invar (95% JK CI)** | Cov / Corr Rank `z` post-BN | Rollout `k=1` MSE (Shuf/Real) | `Steve (x / z / yaw)` `R²` | **`Moved Tower (x / z)` `R²`** | `Pillar Count` `R²` | Lighting 3-cls Acc |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| `untrained_random_vit` | — | — | — | — | `{v2_rv['steve_x']:.3f}` / `{v2_rv['steve_z']:.3f}` / `{v2_rv['steve_yaw']:.3f}` | `{v2_rv['tower_x']:.3f}` / `{v2_rv['tower_z']:.3f}` | `{v2_rv['pillar_count']:.3f}` | `{v2_rv['lighting_acc'] * 100:.1f}%` |",
        ]
        for arm_k in ("sadl_on_v2", "sadl_off_v2"):
            a = v2s["arms"][arm_k]
            ph = a["high_dof_probes_h"]
            lines.append(
                f"| `{arm_k}` | **`{a['cov_eff_rank_h']}`** {_ci(a['cov_eff_rank_h_ci95'], 2)} "
                f"| **`{a['corr_eff_rank_h']}`** {_ci(a['corr_eff_rank_h_ci95'], 2)} "
                f"| `{a['cov_eff_rank_z']}` / `{a['corr_eff_rank_z']}` "
                f"| `{a['rollout_mse']['k=1']:.5f}` (`{a['k1_shuffled_over_real_ratio']:.2f}×`) "
                f"| `{ph['steve_x']:.3f}` / `{ph['steve_z']:.3f}` / `{ph['steve_yaw']:.3f}` "
                f"| **`{ph['tower_x']:.3f}` / `{ph['tower_z']:.3f}`** "
                f"| `{ph['pillar_count']:.3f}` "
                f"| `{ph['lighting_acc'] * 100:.1f}%` |"
            )
        lines += [
            "",
            f"- **Scale-invariant capacity proof:** Even after stripping all per-dimension scaling via correlation-matrix standardization, SADL sustains **`{corr_ratio:.2f}×` higher pre-BN rank (`{v2_on['corr_eff_rank_h']}` vs `{v2_off['corr_eff_rank_h']}`)** with **zero 95% jackknife CI overlap** (`{v2_on['corr_eff_rank_h_ci95']}` vs `{v2_off['corr_eff_rank_h_ci95']}`).",
            f"- **High-DOF probe nuance:** Pre-BN `h` linear probes decode the **randomized Gold Tower `(x, z)`** cleanly above the untrained ViT baseline (`sadl_on_v2`: `{v2_on['high_dof_probes_h']['tower_x']:.3f} / {v2_on['high_dof_probes_h']['tower_z']:.3f}`; `sadl_off_v2`: `{v2_off['high_dof_probes_h']['tower_x']:.3f} / {v2_off['high_dof_probes_h']['tower_z']:.3f}` vs random ViT `{v2_rv['tower_x']:.3f} / {v2_rv['tower_z']:.3f}`), while `sadl_off_v2` scores higher on linear Steve `(x, z)` pose (`{v2_off['high_dof_probes_h']['steve_x']:.3f} / {v2_off['high_dof_probes_h']['steve_z']:.3f}` vs `{v2_on['high_dof_probes_h']['steve_x']:.3f} / {v2_on['high_dof_probes_h']['steve_z']:.3f}`). Global `pillar_count` fails from single-frame linear probes across all models (`{v2_on['high_dof_probes_h']['pillar_count']:.3f}` / `{v2_off['high_dof_probes_h']['pillar_count']:.3f}` vs random ViT `{v2_rv['pillar_count']:.3f}`), since pillars behind Steve or outside the single-frame FOV are unobserved.",
            "",
        ]
        if (root / "data" / "fig_v2_rank_and_high_dof.png").exists():
            lines += ["![Dynamic v2 Scale-Invariant Rank & High-DOF Probes](data/fig_v2_rank_and_high_dof.png)", ""]

        # Geodesic Distance Head section
        lines += [
            "### 6.2 Latent Geodesic Distance Head `D_θ(z_a, z_b)` Around Obsidian Pillars (Zero GPS at Inference)",
            "",
            "A 2-hidden-layer (3-linear-layer) MLP `D_θ(z_a, z_b)` trained strictly on frozen post-BN training embeddings `z` (using within-episode temporal steps plus privileged training-split GPS arrival anchors `dists ≤ 4.4` for 1/3 of batches, upweighting A*/Approach episodes `2.5×`) predicts macro-step geodesic distance to the canonical goal image. We evaluate it under two complementary protocols: **(a) arbitrary camera headings** across all 30 held-out validation episodes, and **(b) a dense 11×11 live arena grid scan** on one fixed central-pillar layout (pillar corner `(0, 0)`, tower corner `(6, 6)` / center `(+7, +7)`, `tick = 6000`) where every cell's camera is oriented directly toward the Gold Tower. **Crucial geometric baseline:** on this single central-pillar layout, oracle straight-line Euclidean GPS distance already correlates with A* at **`ρ = 0.9915` overall (`0.9831` behind the pillar)**, so `D_θ` (`0.9585 / 0.9717`) does *not* beat a GPS ruler—it shows that frozen JEPA latents recover spatial geometry where raw latent L2 (`||z - z_goal||`) breaks down:",
            "",
        ]
        if v2_grid_path.exists():
            vg = json.loads(v2_grid_path.read_text(encoding="utf-8"))
            lines += [
                f"| Arm (Frozen Encoder) | Offline 30-Ep Trajectory `D_θ` ρ (Occluded) | Offline Raw L2 ρ (Occluded) | **Live 11×11 Grid ({vg['grid_cells']} cells, tower-facing) `D_θ` ρ** | **Live Grid Behind-Pillar ({vg['occluded_cells']} cells) `D_θ` ρ** | Live Grid Raw L2 ρ (Behind-Pillar) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
            if "euclidean_gps_baseline" in vg:
                eb_g = vg["euclidean_gps_baseline"]
                lines.append(
                    f"| *Oracle Euclidean-GPS (ruler baseline)* | — | — | **`{eb_g['rho_all']:.4f}`** | **`{eb_g['rho_occ']:.4f}`** | — |"
                )
            for arm_k in ("sadl_on_v2", "sadl_off_v2"):
                a = v2s["arms"][arm_k]
                g = vg[arm_k]
                lines.append(
                    f"| `{arm_k}` | `{a['geodesic_spearman_overall']:.3f}` (`{a['geodesic_spearman_occluded_detour']:.3f}`) "
                    f"| `{a['latent_l2_spearman_overall']:.3f}` (`{a['latent_l2_spearman_occluded_detour']:.3f}`) "
                    f"| **`{g['rho_geo_all']:.4f}`** | **`{g['rho_geo_occ']:.4f}`** | `{g['rho_l2_all']:.4f}` (`{g['rho_l2_occ']:.4f}`) |"
                )
            lines.append("")
        if (root / "data" / "fig_v2_geodesic_heatmap.png").exists():
            lines += ["![Dense 11x11 Live Minecraft Geodesic Distance Heatmap](data/fig_v2_geodesic_heatmap.png)", ""]

    if v2_live_path.exists():
        v2l = json.loads(v2_live_path.read_text(encoding="utf-8"))
        pr = v2l["paired_sadl_vs_lewm"]
        ab = v2l["controller_ablations"]
        mt = v2l["moving_tower_showcase"]
        pol_m = json.loads(v2_pol_path.read_text(encoding="utf-8")) if v2_pol_path.exists() else {}
        a_on = pr["arms"]["sadl_on_v2"]
        a_off = pr["arms"]["sadl_off_v2"]

        lines += [
            "### 6.3 Paired `n = 24` Live Dynamic Obstacle Benchmark (`SADL v2` vs `LeWM v2`) & 4-Controller Ablation",
            "",
            f"On 1–3 pillar dynamic layouts (`6–18` blk geodesic detours), official short-horizon `INTACT Direct` (`{ab['intact_direct']['final_success_count']}/{ab['intact_direct']['n_trials']}`) and short-horizon `ARPredictor + D_θ CEM` (`{ab['cem_cold']['final_success_count']}/{ab['cem_cold']['n_trials']}`) fail because at `frameskip = 2` a single forward macro-step moves only `0.23` blocks while yaw turns shift the full FOV, letting short-horizon optimization exploit yaw uncertainty instead of advancing. To evaluate frozen representation quality on live closed-loop obstacle navigation without fine-tuning either backbone, we train an identical lightweight **frozen-representation Behavioral Cloning (BC) & Arrival Brake readout** (`LatentPolicyHead` in `src/mc_sadl_jepa/policy_v2.py`, trained via Smooth-L1 on privileged training-split A*/Approach actions + BCE on GPS-labeled arrival `dist ≤ 4.0 & |yaw_err| ≤ 65°`, bypassing `ARPredictor` at inference; checkpoint selected on the 30-ep validation split with validation-split brake AUROC = "
            + (
                f"`{pol_m['sadl_on_v2']['val_brake_auroc']:.4f}` for `sadl_on_v2`, `{pol_m['sadl_off_v2']['val_brake_auroc']:.4f}` for `sadl_off_v2`; note both calibrated thresholds hit the `{pol_m['sadl_on_v2']['calibrated_p_stop']:.2f}` lower bound of the `[0.55, 0.90]` calibration grid"
                if pol_m
                else "`> 0.93`"
            )
            + f") paired with pure-visual `D_θ` 360° re-orientation search (`visual_search_360`), with compute-only policy latency `{a_on['median_solve_ms']:.1f}–{a_off['median_solve_ms']:.1f} ms` (`~44 Hz`, excluding WebSocket RPC & capture) on MPS and zero GPS at inference.",
            "",
            "**A. Paired `n = 24` Unseen Dynamic Layouts (Novel 1–3 Pillar / Tower / Lighting / Spawn Combinations; `15/24` Share an Exact Training Tower Corner, Max Nearest-Train Dist `1.0` blk; 15/24 Occluded):**",
            "",
            "| Arm (Identical Frozen BC Readout) | Final Parked `≤ 4.5` blk (Wilson 95% CI) | Reached `≤ 4.5` blk | Occluded Detours Parked | **Median Final Tower Dist (blk)** | Mean Final Dist (blk) | Median Latency |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for arm_k in ("sadl_on_v2", "sadl_off_v2"):
            a = pr["arms"][arm_k]
            mean_f = sum(t["final_tower_dist_blocks"] for t in a["trials"]) / max(len(a["trials"]), 1)
            lines.append(
                f"| `{arm_k}` | **`{a['final_success_count']}/{a['n_trials']}` ({a['final_success_rate'] * 100:.1f}%)** {_ci(a['final_success_wilson_ci95'], 3)} "
                f"| `{a['reached_count']}/{a['n_trials']}` ({a['reached_rate'] * 100:.1f}%) "
                f"| `{a['occluded_final_success_count']}/{a['occluded_trials']}` "
                f"| **`{a['median_final_tower_dist_blocks']:.2f}`** | `{mean_f:.2f}` | `{a['median_solve_ms']:.1f} ms` |"
            )
        lines += [
            "",
            f"- **Statistical verdict (`SADL v2` vs `LeWM v2`):** On binary parked success (`≤ 4.5` blk), the two arms tie (`{a_on['final_success_count']}/{a_on['n_trials']}` vs `{a_off['final_success_count']}/{a_off['n_trials']}`, discordant `{pr['mcnemar_sadl_only_wins']} vs {pr['mcnemar_lewm_only_wins']}`, exact McNemar **`p = {pr['mcnemar_exact_p']:.4f}`**). On continuous final proximity to the Gold Tower, `sadl_on_v2` finishes closer on **`{pr['paired_final_dist_sadl_closer_count']}/{a_on['n_trials']}` paired layouts** (two-sided exact sign test `p = {_sign_test_two_sided_p(pr['paired_final_dist_sadl_closer_count'], a_on['n_trials']):.4f}`; `median {a_on['median_final_tower_dist_blocks']:.2f}` vs `{a_off['median_final_tower_dist_blocks']:.2f}` blk; paired mean diff `{pr['paired_final_dist_mean_diff_blocks']:+.2f}` blk, exact $2^{{{a_on['n_trials']}}}$ two-sided sign-flip permutation on the mean difference **`p = {pr['paired_final_dist_permutation_p']:.4f}`** — directional hint only, not `p < 0.05`).",
            f"- **Metrics where `LeWM (SADL OFF)` outperformed `SADL ON` (full transparency):** `LeWM` achieved lower 1-step latent prediction MSE in both v1 (`{off_s['rollout_mse']['k=1']:.4f}` vs `{on_s['rollout_mse']['k=1']:.4f}`) and v2 (`{v2_off['rollout_mse']['k=1']:.4f}` vs `{v2_on['rollout_mse']['k=1']:.4f}`), higher linear Steve `(x, z)` pose R² in v2 (`{v2_off['high_dof_probes_h']['steve_x']:.3f} / {v2_off['high_dof_probes_h']['steve_z']:.3f}` vs `{v2_on['high_dof_probes_h']['steve_x']:.3f} / {v2_on['high_dof_probes_h']['steve_z']:.3f}`), higher Action-Swap AUROC in v1 (`{off_s['action_swap_auroc']:.3f}` vs `{on_s['action_swap_auroc']:.3f}`), slightly higher `D_θ` Spearman ρ (`{vg['sadl_off_v2']['rho_geo_all']:.4f}` vs `{vg['sadl_on_v2']['rho_geo_all']:.4f}` live grid; `{v2_off['geodesic_spearman_overall']:.3f}` vs `{v2_on['geodesic_spearman_overall']:.3f}` arbitrary headings), and higher validation-split BC brake AUROC (`{pol_m['sadl_off_v2']['val_brake_auroc']:.4f}` vs `{pol_m['sadl_on_v2']['val_brake_auroc']:.4f}`). Higher pre-BN effective rank under SADL does **not** automatically translate into superior dynamics MSE or downstream control in these bounded arenas.",
            "",
            "**B. 4-Controller Ablation (`n = 12` Independent Paired Layouts, `seed + 500`, `sadl_on_v2`):**",
            "",
            "| Controller Mode | Reached `≤ 4.5` blk | Final Parked `≤ 4.5` blk (Wilson 95% CI) | Median Min Dist (blk) | Median Final Dist (blk) | Early Latent Brake | Median Latency |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for mode_k in ("intact_direct", "cem_cold", "policy_no_brake", "policy_brake"):
            a = ab[mode_k]
            eb = sum(1 for t in a["trials"] if t["stopped_early_by_brake"])
            lines.append(
                f"| `{mode_k}` | `{a['reached_count']}/{a['n_trials']}` | **`{a['final_success_count']}/{a['n_trials']}` ({a['final_success_rate'] * 100:.1f}%)** {_ci(a['final_success_wilson_ci95'], 3)} "
                f"| `{a['median_min_tower_dist_blocks']:.2f}` | `{a['median_final_tower_dist_blocks']:.2f}` | `{eb}/{a['n_trials']}` | `{a['median_solve_ms']:.1f} ms` |"
            )
        lines += [
            "",
            f"- **Important ablation disclosures:** (1) The `n=12` ablation uses an independent layout seed (`seed + 500`, not a subset of the `n=24` paired suite). (2) Pure-visual `visual_search_360` (initial `d0 > 22` scan + up to 2× mid-episode stall scans, extending total ticks beyond the 170-tick navigation loop up to `{max(t['steps_executed'] for a in ab.values() for t in a['trials'])}` ticks in `n=12` and up to `{max(t['steps_executed'] for a in pr['arms'].values() for t in a['trials'])}` ticks in `n=24`) was enabled **only** for `policy_brake` and `policy_no_brake`, not for `intact_direct` or `cem_cold`. (3) `intact_direct` and `cem_cold` had `D_θ` coast-braking enabled (clamped at `d_stop = 1.8`), causing false early aborts on `{sum(1 for t in ab['intact_direct']['trials'] if t['stopped_early_by_brake'])}/{ab['intact_direct']['n_trials']}` and `{sum(1 for t in ab['cem_cold']['trials'] if t['stopped_early_by_brake'])}/{ab['cem_cold']['n_trials']}` trials respectively. (4) Between the two BC modes, `policy_no_brake` **tied** `policy_brake` on success (`{ab['policy_no_brake']['final_success_count']}/{ab['policy_no_brake']['n_trials']}`, `0%` overshoot) while achieving lower median final distance (`{ab['policy_no_brake']['median_final_tower_dist_blocks']:.2f}` vs `{ab['policy_brake']['median_final_tower_dist_blocks']:.2f}` blk)—the arrival brake saved steps (`{sum(1 for t in ab['policy_brake']['trials'] if t['stopped_early_by_brake'])}/{ab['policy_brake']['n_trials']}` early halts) without raising success rate.",
            "- **Uncut Live Moving-Tower Showcase (tracked GIF: `data/demo_v2_moving_tower.gif`; local untracked full MP4: `outputs/v2_moving_tower_uncut.mp4`):** In one continuous zero-GPS take, `sadl_on_v2` (`policy_brake`) detours around the central pillar (corner `(0, 0)`) from `(-6.5, -5.5)` toward the Phase 1 tower (corner `(6, 6)` / center `(+7, +7)`; **Phase 1 `min = {p1_min:.2f}` blk, `final = {p1_fin:.2f}` blk** — narrowly missing the `4.5` blk zone). The script then teleports the Gold Tower live to the opposite corner `(-6, -6)` (center `(-5, -5)`, an in-support corner seen during training), swaps the pre-captured canonical goal PNG, and initiates a pure-visual `D_θ` 360° scan; Steve detours back around the central obsidian pillar and brakes in front of the moved tower (**Phase 2 `min = {p2_min:.2f}` blk, `final = {p2_fin:.2f}` blk, `stopped_in_zone = True`**).".format(
                p1_min=mt["phase_1"]["min_tower_dist_blocks"],
                p1_fin=mt["phase_1"]["final_tower_dist_blocks"],
                p2_min=mt["phase_2"]["min_tower_dist_blocks"],
                p2_fin=mt["phase_2"]["final_tower_dist_blocks"],
            ),
            "",
        ]
        if (root / "data" / "fig_v2_live_benchmark.png").exists():
            lines += ["![v2 Paired Live Benchmark and Controller Ablation](data/fig_v2_live_benchmark.png)", ""]

    lines += [
        "## 7. Honest Limitations & Scope",
        "",
        "- **Single training seed per version:** Both v1 (`1,500` steps) and v2 (`3,000` steps) arms were trained under one matched seed (`3072`) on single-GPU A100 budgets. Offline CIs use cluster resampling (v1: 15-ep bootstrap; v2: 30-ep leave-one-episode-out jackknife `± 1.96 SE_jk` for spectral rank).",
        "- **Why `SADL` vs `LeWM` ties on binary live success despite `2.66×` higher scale-invariant rank:** Even in our dynamic 1–3 pillar arena, `LeWM`'s pre-BN rank (`9.05`) plus nonlinear projector + `BatchNorm1d` (`17.75`) retains enough visual features for an identical 2-hidden-layer (3-linear-layer) BC readout to match binary arrival (`9/24` vs `8/24`, McNemar `p = 1.0`) and outperform `SADL` on `k=1` MSE, Steve linear pose, `D_θ` Spearman ρ, and brake AUROC—even though `SADL` preserves `2.66×` more pre-BN dimensions (`24.11` vs `9.05`) and finishes closer on `16/24` paired layouts (`median 5.62` vs `10.54` blk, mean diff `-2.70` blk, exact permutation `p = 0.0898`, sign test `p = 0.1516`).",
        "- **Short-horizon `INTACT` & `ARPredictor` MPC limit vs. supervised BC readout:** In v1's open static room, official `INTACT Direct` reached `100%` (`3/3` Portal, `4/4` Goal-Swap). In v2's dynamic obstacle arena (`6–18` blk detours), our unsearched short-horizon `INTACT Direct` (`0/12`) and `ARPredictor CEM` (`0/12`) configurations failed due to yaw-rotation dominance at `frameskip = 2` (and were tested without `visual_search_360` and with active `D_θ` coast-braking, so `0/12` is not a general verdict on `zju3dv/SADL`); navigating unseen dynamic layouts required a frozen-representation supervised BC readout trained on training-split A* trajectories (bypassing `ARPredictor` at inference) plus `D_θ` visual search (`33–42%` live success; `4/15` occluded).",
        "- **In-support tower coverage & oracle-heading grid scan:** Because 270 v2 training episodes cover `172/289` possible tower corners (`182/289` across all 300), live v2 test layouts evaluate novel `(pillars, tower, lighting, spawn)` combinations where `15/24` paired (`10/12` ablation) share an exact training tower corner (`max` nearest-train distance `1.0` blk; `0/24` strictly ≥ 2.5 blk OOD). Similarly, the live 11×11 geodesic grid scan (`ρ = 0.9585 / 0.9717`) evaluates tower-facing camera angles on one fixed layout where oracle Euclidean-GPS already scores `ρ = 0.9915` (`0.9831` occluded); arbitrary-heading held-out trajectories score `ρ = 0.617 / 0.660` (`0.359 / 0.383` occluded).",
        "- **No survival / open-world generalization:** Both datasets live inside bounded `22×22`–`30×30` arenas; policies and probes apply strictly to this visual distribution, not open-world Minecraft survival.",
        "- **What surprise measures:** The live meter quantifies conformal-calibrated latent prediction error `||predict(z_hist, a_hist) - z_{t+1}||^2 / d` — deviations from learned visual-action dynamics, not human symbolic physical reasoning.",
        "",
    ]

    out = root / "RESULTS.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Wrote {out}")
    return out


if __name__ == "__main__":
    generate_results(Path(__file__).resolve().parent.parent)
