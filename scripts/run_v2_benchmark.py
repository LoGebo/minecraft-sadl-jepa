#!/usr/bin/env python3
"""v2 Paired Live Benchmark (`SADL` vs `LeWM`), Planner Ablations & Uncut Moving-Tower Showcase.

Runs against unseen dynamic layout combinations (1..3 obsidian pillars, randomized Gold Tower
positions overlapping training arena support, 3 lighting levels) using zero GPS at inference.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Tuple
import warnings

import h5py
import imageio.v2 as imageio
import numpy as np
import torch

from mc_sadl_jepa.controller_v2 import V2LatentPlanner, run_v2_navigation_trial, visual_search_360
from mc_sadl_jepa.dynamic_arena import (
    DynamicLayout,
    build_layout_commands,
    build_shell_commands,
    compute_canonical_goal_pose,
    sample_dynamic_layout,
    sample_valid_spawn,
)
from mc_sadl_jepa.geodesic import load_geodesic_checkpoint
from mc_sadl_jepa.live_demo import load_sadl_export_model, render_hud_frame
from mc_sadl_jepa.mc_client import MinecraftBridgeClient, MockMinecraftArenaClient
from mc_sadl_jepa.policy_v2 import load_policy_checkpoint
from mc_sadl_jepa.protocol import ACTION_DIM_RAW, ArenaBounds, preprocess_pixels_uint8


def mcnemar_exact_p(b: int, c: int) -> float:
    """Two-sided exact McNemar binomial p-value for paired discordant counts `(b, c)`."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return round(min(1.0, 2.0 * tail), 5)


def wilson_ci95(k: int, n: int) -> Tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.959964
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _load_train_towers(h5_path: Path) -> List[Tuple[int, int]]:
    if not h5_path.exists():
        return []
    with h5py.File(h5_path, "r") as f:
        if "tower_pos" not in f:
            return []
        tp = f["tower_pos"][:]
        return [(int(round(x - 1.0)), int(round(z - 1.0))) for x, z in tp]


def _generate_unseen_test_suite(
    n_trials: int,
    seed: int,
    forbidden_towers: List[Tuple[int, int]],
    layout_id_base: int = 10000,
) -> List[Tuple[DynamicLayout, Tuple[float, float, float, float, float]]]:
    rng = np.random.default_rng(seed)
    suite = []
    fallback_count = 0
    for i in range(n_trials):
        lid = layout_id_base + i
        try:
            layout = sample_dynamic_layout(
                layout_id=lid,
                rng=rng,
                num_pillars=1 + (i % 3),
                forbidden_towers=forbidden_towers,
                min_forbidden_dist=2.5,
            )
        except RuntimeError:
            fallback_count += 1
            layout = sample_dynamic_layout(layout_id=lid, rng=rng, num_pillars=1 + (i % 3))
        spawn = sample_valid_spawn(
            layout,
            rng=rng,
            min_goal_dist=8.0,
            prefer_pillar_between=(i % 2 == 0),
            in_fov_prob=0.75,
        )
        suite.append((layout, spawn))
    if fallback_count > 0:
        warnings.warn(
            f"Tower exclusion min_forbidden_dist=2.5 was unsatisfiable for {fallback_count}/{n_trials} "
            "layouts given dense training tower coverage; fell back to unrestricted tower corners "
            "(novel pillar/lighting/spawn combinations).",
            RuntimeWarning,
            stacklevel=2,
        )
    return suite


def _summarize_trials(trials: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(trials)
    reach_k = sum(1 for t in trials if t["reached_within_4_5_tower"])
    final_k = sum(1 for t in trials if t["final_within_4_5_tower"])
    over_k = sum(1 for t in trials if t["overshot"])
    occ = [t for t in trials if t["pillar_between_start_and_goal"]]
    occ_k = sum(1 for t in occ if t["final_within_4_5_tower"])
    return {
        "n_trials": n,
        "reached_count": reach_k,
        "reached_rate": round(reach_k / max(n, 1), 4),
        "final_success_count": final_k,
        "final_success_rate": round(final_k / max(n, 1), 4),
        "final_success_wilson_ci95": list(wilson_ci95(final_k, n)),
        "occluded_trials": len(occ),
        "occluded_final_success_count": occ_k,
        "occluded_final_success_rate": round(occ_k / max(len(occ), 1), 4) if occ else None,
        "median_final_tower_dist_blocks": round(float(np.median([t["final_tower_dist_blocks"] for t in trials])), 3),
        "median_min_tower_dist_blocks": round(float(np.median([t["min_tower_dist_blocks"] for t in trials])), 3),
        "median_final_dist_blocks": round(float(np.median([t["final_dist_blocks"] for t in trials])), 3),
        "overshoot_rate": round(over_k / max(n, 1), 4),
        "median_solve_ms": round(float(np.median([t["median_solve_ms"] for t in trials])), 2),
        "trials": trials,
    }


async def run_moving_tower_uncut_showcase(
    client,
    model: torch.nn.Module,
    stats,
    head,
    brake_cfg: Dict[str, float],
    policy_head,
    policy_metrics: Dict[str, Any],
    device: str,
    output_mp4: Path,
    use_mock: bool = False,
) -> Dict[str, Any]:
    """Single uncut live video: route around central pillar -> brake at Gold Tower ->
    TELEPORT Gold Tower LIVE to opposite side of pillar -> visual search -> re-route & brake!
    """
    arena = ArenaBounds(x_min=-10.8, x_max=10.8, z_min=-10.8, z_max=10.8, y_ground=-60.0)
    rng = np.random.default_rng(777)
    pillar = (0, 0)

    layout_1 = DynamicLayout(
        layout_id=9001,
        tower_xz=(6, 6),
        pillars=[pillar],
        lighting_tick=6000,
        canonical_goal_pose=compute_canonical_goal_pose((6, 6), [pillar], standoff=3.4) or (4.5, -60.0, 4.5, -45.0, 0.0),
    )
    # Phase 2: LIVE TELEPORT Gold Tower to (-6, -6) (symmetric opposite side of central pillar!)
    layout_2 = DynamicLayout(
        layout_id=9002,
        tower_xz=(-6, -6),
        pillars=[pillar],
        lighting_tick=6000,
        canonical_goal_pose=compute_canonical_goal_pose((-6, -6), [pillar], standoff=3.4) or (-3.0, -60.0, -3.0, 135.0, 0.0),
    )

    if not use_mock:
        for cmd in build_shell_commands():
            await client.command(cmd)
            await asyncio.sleep(0.04)

    async def _prep_goal(ly: DynamicLayout) -> Tuple[np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
        if use_mock:
            client.landmarks = [
                (ly.tower_center[0], ly.tower_center[1], 1.6, (240, 200, 35)),
                (pillar[0] + 1.0, pillar[1] + 1.0, 1.5, (45, 25, 60)),
            ]
        else:
            for cmd in build_layout_commands(ly):
                await client.command(cmd)
                await asyncio.sleep(0.035)
            await asyncio.sleep(0.12)
        gx, gy, gz, gyaw, gpitch = ly.canonical_goal_pose
        await client.teleport(gx, gy, gz, gyaw, gpitch)
        if not use_mock:
            await asyncio.sleep(0.10)
        g_rgb = (await client.capture()).frame_rgb.copy()
        g_t = torch.from_numpy(preprocess_pixels_uint8(g_rgb)).unsqueeze(0).unsqueeze(0).to(device)
        with torch.inference_mode():
            enc = model.encode({"pixels": g_t})
            zg = enc["emb"][0, 0]
            hg = enc["h_cls"][0, 0]
        return g_rgb, g_t, zg, hg

    g1_rgb, g1_t, z_g1, h_g1 = await _prep_goal(layout_1)
    g2_rgb, g2_t, z_g2, h_g2 = await _prep_goal(layout_2)

    if use_mock:
        client.landmarks = [
            (layout_1.tower_center[0], layout_1.tower_center[1], 1.6, (240, 200, 35)),
            (pillar[0] + 1.0, pillar[1] + 1.0, 1.5, (45, 25, 60)),
        ]
    else:
        for cmd in build_layout_commands(layout_1):
            await client.command(cmd)
            await asyncio.sleep(0.035)
        await asyncio.sleep(0.12)

    # Spawn Steve at (-6.5, -5.5) facing across central pillar toward (+7, +7)
    await client.teleport(-6.5, -60.0, -5.5, -45.0, 0.0)
    if not use_mock:
        await asyncio.sleep(0.10)
    cur = await client.capture()
    for _ in range(2):
        cur = await client.step([0.0, 0.0, 0.0, 0.0], arena)

    planner = V2LatentPlanner(
        model, stats, head, brake_cfg, device=device,
        mode="policy_brake", policy_head=policy_head, policy_metrics=policy_metrics,
    )
    zero_norm = stats.normalized_zero_pad()
    frame_hist = deque([cur.frame_rgb] * 3, maxlen=3)
    act_hist = deque([zero_norm.copy()] * 3, maxlen=3)
    video_frames: List[np.ndarray] = []
    d_trace: List[float] = []
    phase_metrics: Dict[str, Any] = {}
    step_counter = [0]

    for p_idx, (ly, g_rgb, g_t, z_g, h_g, label) in enumerate(
        [
            (layout_1, g1_rgb, g1_t, z_g1, h_g1, "PHASE 1: DETOUR AROUND PILLAR"),
            (layout_2, g2_rgb, g2_t, z_g2, h_g2, "PHASE 2: TOWER MOVED LIVE!"),
        ],
        start=1,
    ):
        if p_idx == 2:
            if use_mock:
                client.landmarks[0] = (ly.tower_center[0], ly.tower_center[1], 1.6, (240, 200, 35))
            else:
                for cmd in build_layout_commands(ly):
                    await client.command(cmd)
                    await asyncio.sleep(0.035)
                await asyncio.sleep(0.12)
            cur = await client.capture()
            planner.reset()
            for _ in range(12):
                video_frames.append(
                    render_hud_frame(
                        cur.frame_rgb,
                        title="SADL v2 | TOWER TELEPORTED LIVE!",
                        step_idx=step_counter[0],
                        action_raw=np.zeros(4),
                        surprise_history=d_trace or [10.0],
                        goal_rgb=g_rgb,
                        latent_dist=d_trace[-1] if d_trace else 10.0,
                        event_banner="TOWER MOVED!",
                    )
                )
            # Pure-visual 360 search to find the newly teleported Gold Tower (zero GPS!)
            cur = await visual_search_360(
                client, model, head, z_g, arena, device,
                video_frames=video_frames, goal_rgb=g_rgb, d_trace=d_trace,
                title="SADL v2 | LOCATING MOVED TOWER", step_counter=step_counter,
            )
            for _ in range(3):
                frame_hist.append(cur.frame_rgb)
                act_hist.append(zero_norm.copy())

        tcx, tcz = ly.tower_center
        min_d = math.hypot(cur.state[0] - tcx, cur.state[2] - tcz)
        brake_streak = 0
        recent_d: deque = deque(maxlen=15)
        researches = 0
        for mstep in range(95):
            px_t = torch.from_numpy(preprocess_pixels_uint8(np.stack(list(frame_hist), axis=0))).unsqueeze(0).to(device)
            act_t = torch.from_numpy(np.stack(list(act_hist), axis=0)).unsqueeze(0).to(device)
            raw_grouped, solve_ms, cur_d, p_arr, braked = planner.plan_next_macro_action(
                px_t, act_t, g_t, z_g, rng=rng, h_goal=h_g, mstep=mstep,
            )
            d_trace.append(cur_d)
            recent_d.append(cur_d)

            if not braked and len(recent_d) == 15 and (recent_d[0] - recent_d[-1]) < 0.8 and cur_d > 8.0 and researches < 2:
                researches += 1
                cur = await visual_search_360(
                    client, model, head, z_g, arena, device,
                    video_frames=video_frames, goal_rgb=g_rgb, d_trace=d_trace,
                    title=f"SADL v2 | {label}", step_counter=step_counter,
                )
                for _ in range(3):
                    frame_hist.append(cur.frame_rgb)
                    act_hist.append(zero_norm.copy())
                recent_d.clear()
                continue

            brake_streak = brake_streak + 1 if braked else 0
            raw_2x4 = raw_grouped.reshape(int(stats.frameskip), ACTION_DIM_RAW)
            exec_raw = []
            for sub in range(int(stats.frameskip)):
                a_cmd = np.zeros(4, dtype=np.float32) if braked else planner.smooth_raw_action(raw_2x4[sub], arena)
                cur = await client.step(a_cmd, arena)
                exec_raw.append(cur.action_applied)
                step_counter[0] += 1
                video_frames.append(
                    render_hud_frame(
                        cur.frame_rgb,
                        title=f"SADL v2 | {label} ({solve_ms:.0f}ms)",
                        step_idx=step_counter[0],
                        action_raw=a_cmd,
                        surprise_history=d_trace,
                        goal_rgb=g_rgb,
                        latent_dist=cur_d,
                        event_banner="LATENT BRAKE" if braked else None,
                    )
                )
            frame_hist.append(cur.frame_rgb)
            act_hist.append(stats.normalize(np.concatenate(exec_raw, axis=0)).astype(np.float32))
            min_d = min(min_d, math.hypot(cur.state[0] - tcx, cur.state[2] - tcz))
            if brake_streak >= 2:
                for _ in range(12):
                    cur = await client.step([0.0, 0.0, 0.0, 0.0], arena)
                    step_counter[0] += 1
                    video_frames.append(
                        render_hud_frame(
                            cur.frame_rgb,
                            title=f"SADL v2 | PHASE {p_idx} ARRIVED!",
                            step_idx=step_counter[0],
                            action_raw=np.zeros(4),
                            surprise_history=d_trace,
                            goal_rgb=g_rgb,
                            latent_dist=cur_d,
                            event_banner=f"ARRIVED P{p_idx}",
                        )
                    )
                break

        fin_d = math.hypot(cur.state[0] - tcx, cur.state[2] - tcz)
        phase_metrics[f"phase_{p_idx}"] = {
            "tower_center": list(ly.tower_center),
            "min_tower_dist_blocks": round(min_d, 3),
            "final_tower_dist_blocks": round(fin_d, 3),
            "reached": bool(min_d <= 4.5),
            "stopped_in_zone": bool(fin_d <= 4.5),
        }

    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(output_mp4, video_frames, fps=20, macro_block_size=1)
    print(f"[OK] Saved uncut moving-tower showcase: {output_mp4} | {phase_metrics}")
    return {"video_path": "outputs/v2_moving_tower_uncut.mp4", **phase_metrics}


async def main_async(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parent.parent
    exp_root = root / args.exports_dir
    sadl_repo = root / "external" / "SADL"
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    arena = ArenaBounds(x_min=-10.8, x_max=10.8, z_min=-10.8, z_max=10.8, y_ground=-60.0)

    client = (
        MockMinecraftArenaClient(img_size=224, bounds=arena)
        if args.mock
        else MinecraftBridgeClient(uri=args.uri, img_size=224, timeout=12.0)
    )
    await client.connect()

    try:
        if not args.mock:
            for cmd in build_shell_commands():
                await client.command(cmd)
                await asyncio.sleep(0.04)

        train_towers = _load_train_towers(root / args.h5)
        out_payload: Dict[str, Any] = {"device": device, "mode": args.mode, "seed": args.seed}

        if args.mode in ("paired", "all"):
            suite = _generate_unseen_test_suite(args.n_trials, seed=args.seed, forbidden_towers=train_towers)
            arm_results: Dict[str, Any] = {}
            for arm in ("sadl_on_v2", "sadl_off_v2"):
                model, _, stats, dev = load_sadl_export_model(exp_root / arm, sadl_repo, device=device)
                head, brake_cfg = load_geodesic_checkpoint(exp_root / arm / "geodesic_head.pt", device=dev)
                pi_head, pi_metrics = load_policy_checkpoint(exp_root / arm / "policy_head.pt", device=dev)
                trials = []
                for idx, (layout, spawn) in enumerate(suite):
                    rec = (root / "outputs" / f"v2_paired_{arm}_t{idx + 1}.mp4") if idx < 3 else None
                    res = await run_v2_navigation_trial(
                        client, model, stats, head, brake_cfg, dev, layout, spawn,
                        mode="policy_brake", policy_head=pi_head, policy_metrics=pi_metrics,
                        max_macro_steps=args.max_steps, seed=args.seed + idx,
                        use_mock=args.mock, record_mp4=rec, title_prefix=arm,
                    )
                    trials.append(res)
                arm_results[arm] = _summarize_trials(trials)
                print(
                    f"[v2_paired] {arm}: final_success={arm_results[arm]['final_success_count']}/{args.n_trials} "
                    f"({arm_results[arm]['final_success_rate'] * 100:.1f}%) | "
                    f"reached={arm_results[arm]['reached_count']}/{args.n_trials} | "
                    f"occ={arm_results[arm]['occluded_final_success_count']}/{arm_results[arm]['occluded_trials']} | "
                    f"median_final_tower={arm_results[arm]['median_final_tower_dist_blocks']} blk"
                )

            t_on = arm_results["sadl_on_v2"]["trials"]
            t_off = arm_results["sadl_off_v2"]["trials"]
            b = sum(1 for a, o in zip(t_on, t_off) if a["final_within_4_5_tower"] and not o["final_within_4_5_tower"])
            c = sum(1 for a, o in zip(t_on, t_off) if (not a["final_within_4_5_tower"]) and o["final_within_4_5_tower"])
            d_on = np.asarray([t["final_tower_dist_blocks"] for t in t_on], dtype=np.float64)
            d_off = np.asarray([t["final_tower_dist_blocks"] for t in t_off], dtype=np.float64)
            diff = d_on - d_off
            obs_mean_diff = float(diff.mean())
            obs_med_diff = float(np.median(d_on) - np.median(d_off))
            if len(diff) <= 24:
                # Exact 2^n paired sign-flip permutation test via Gray-code/bitmask chunking
                abs_obs = abs(obs_mean_diff) - 1e-12
                half = len(diff) // 2
                d1, d2 = diff[:half], diff[half:]
                m1 = ((np.arange(1 << len(d1))[:, None] >> np.arange(len(d1))) & 1) * 2.0 - 1.0
                s1 = m1 @ d1
                m2 = ((np.arange(1 << len(d2))[:, None] >> np.arange(len(d2))) & 1) * 2.0 - 1.0
                s2 = np.sort(m2 @ d2)
                thr = abs_obs * len(diff)
                ge_cnt = int(
                    np.sum(len(s2) - np.searchsorted(s2, thr - s1, side="left"))
                    + np.sum(np.searchsorted(s2, -thr - s1, side="right"))
                )
                perm_p = float(ge_cnt / (1 << len(diff)))
            else:
                rng_p = np.random.default_rng(3072)
                signs = rng_p.choice([-1.0, 1.0], size=(50000, len(diff)))
                perm_p = float((np.abs((signs * diff[None, :]).mean(axis=1)) >= abs(obs_mean_diff)).mean())
            out_payload["paired_sadl_vs_lewm"] = {
                "arms": arm_results,
                "mcnemar_sadl_only_wins": b,
                "mcnemar_lewm_only_wins": c,
                "mcnemar_exact_p": mcnemar_exact_p(b, c),
                "paired_final_dist_sadl_closer_count": int((d_on < d_off).sum()),
                "paired_final_dist_mean_diff_blocks": round(obs_mean_diff, 3),
                "paired_final_dist_median_diff_blocks": round(obs_med_diff, 3),
                "paired_final_dist_permutation_p": round(perm_p, 4),
            }

        if args.mode in ("ablations", "all"):
            suite_ab = _generate_unseen_test_suite(
                min(12, args.n_trials),
                seed=args.seed + 500,
                forbidden_towers=train_towers,
                layout_id_base=20000,
            )
            model, _, stats, dev = load_sadl_export_model(exp_root / "sadl_on_v2", sadl_repo, device=device)
            head, brake_cfg = load_geodesic_checkpoint(exp_root / "sadl_on_v2" / "geodesic_head.pt", device=dev)
            pi_head, pi_metrics = load_policy_checkpoint(exp_root / "sadl_on_v2" / "policy_head.pt", device=dev)
            ab_res = {}
            for ctrl_mode in ("intact_direct", "cem_cold", "policy_no_brake", "policy_brake"):
                trials = []
                for idx, (layout, spawn) in enumerate(suite_ab):
                    res = await run_v2_navigation_trial(
                        client, model, stats, head, brake_cfg, dev, layout, spawn,
                        mode=ctrl_mode, policy_head=pi_head, policy_metrics=pi_metrics,
                        max_macro_steps=args.max_steps, seed=args.seed + 500 + idx,
                        use_mock=args.mock, title_prefix=ctrl_mode,
                    )
                    trials.append(res)
                ab_res[ctrl_mode] = _summarize_trials(trials)
                print(
                    f"[v2_ablation] {ctrl_mode}: reached={ab_res[ctrl_mode]['reached_count']}/{len(suite_ab)} | "
                    f"final={ab_res[ctrl_mode]['final_success_count']}/{len(suite_ab)} | "
                    f"overshoot={ab_res[ctrl_mode]['overshoot_rate'] * 100:.1f}% | "
                    f"median_ms={ab_res[ctrl_mode]['median_solve_ms']}"
                )
            out_payload["controller_ablations"] = ab_res

        if args.mode in ("moving_tower", "all"):
            model, _, stats, dev = load_sadl_export_model(exp_root / "sadl_on_v2", sadl_repo, device=device)
            head, brake_cfg = load_geodesic_checkpoint(exp_root / "sadl_on_v2" / "geodesic_head.pt", device=dev)
            pi_head, pi_metrics = load_policy_checkpoint(exp_root / "sadl_on_v2" / "policy_head.pt", device=dev)
            out_payload["moving_tower_showcase"] = await run_moving_tower_uncut_showcase(
                client, model, stats, head, brake_cfg, pi_head, pi_metrics, dev,
                output_mp4=root / "outputs" / "v2_moving_tower_uncut.mp4", use_mock=args.mock,
            )

        out_json = root / "data" / "logs" / "v2_live_benchmark.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Saved {out_json}")
    finally:
        await client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2 paired live benchmark (SADL vs LeWM) & moving-tower showcase")
    parser.add_argument("--mode", choices=["paired", "ablations", "moving_tower", "all"], default="all")
    parser.add_argument("--exports-dir", default="exports_v2")
    parser.add_argument("--h5", default="data/minecraft_dynamic_v2.h5")
    parser.add_argument("--n-trials", type=int, default=24)
    parser.add_argument("--max-steps", type=int, default=85)
    parser.add_argument("--uri", default="ws://127.0.0.1:8765")
    parser.add_argument("--seed", type=int, default=4096)
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
