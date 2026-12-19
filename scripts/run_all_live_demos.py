#!/usr/bin/env python3
"""Run the complete verified live Minecraft 3D demo suite on Apple Silicon MPS / CUDA.

Executes reproducible, zero-trick live experiments inside Minecraft 1.21.1 Java Edition
against exported official `zju3dv/SADL` checkpoints (`exports/sadl_on/`):
  1. `portal_goal`            — INTACT Direct visual goal-reaching to Nether Portal PNG
  2. `portal_random_baseline` — Matched smooth-random baseline from identical start pose
  3. `gold_goal`              — INTACT Direct visual goal-reaching to Gold Tower PNG
  4. `gold_moved_antigps`     — Live world edit: move Gold Tower to a new quadrant and test pixel-only policy
  5. `surprise_tp`            — Conformal-calibrated latent surprise meter + live `/tp` glitch
  6. `surprise_wall`          — Conformal-calibrated latent surprise meter + live obsidian wall spawn

All trajectories, latencies, distances (in blocks), and p-values are written verbatim to
`outputs/live_demos_summary.json`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from mc_sadl_jepa.live_demo import run_live_goal_demo, run_live_surprise_demo
from mc_sadl_jepa.mc_client import MinecraftBridgeClient
from mc_sadl_jepa.protocol import ArenaBounds


def load_arena_bounds(meta_path: Path) -> ArenaBounds:
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        yg = float(meta.get("y_ground", -60.0))
    else:
        yg = -60.0
    return ArenaBounds(
        x_min=-8.5,
        x_max=8.5,
        z_min=-6.5,
        z_max=8.5,
        y_ground=yg,
        max_dyaw_deg=12.0,
        max_dpitch_deg=4.0,
    )


async def _run_commands(uri: str, commands: List[str]) -> None:
    client = MinecraftBridgeClient(uri=uri)
    await client.connect()
    try:
        for cmd in commands:
            await client.command(cmd)
            await asyncio.sleep(0.08)
    finally:
        await client.close()


async def run_suite(
    export_dir: Path,
    sadl_repo: Path,
    uri: str,
    scenes: List[str],
    ablation_arms: Optional[List[str]] = None,
    use_mock: bool = False,
) -> Dict[str, Any]:
    bounds = load_arena_bounds(Path("data/arena_meta.json"))
    yg = int(round(bounds.y_ground))
    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {
        "export_dir": str(export_dir),
        "y_ground": bounds.y_ground,
        "use_mock": use_mock,
        "scenes": {},
    }

    # Scene 1A & 1B: 3-trial seeded comparison INTACT Direct vs Matched Random Baseline -> Nether Portal
    portal_spawns = [
        (-4.0, bounds.y_ground, -4.0, 145.0, 0.0),
        (5.5, bounds.y_ground, -3.5, -130.0, 0.0),
        (-5.5, bounds.y_ground, 2.5, 95.0, 0.0),
    ]
    success_radius = 3.5

    if "portal_goal" in scenes:
        trials = []
        for t_idx, sp in enumerate(portal_spawns):
            print(f"\n[demo] Running portal_goal trial {t_idx + 1}/3 (INTACT Direct)...")
            mp4 = out_dir / (f"live_portal_goal.mp4" if t_idx == 0 else f"live_portal_goal_t{t_idx + 1}.mp4")
            res = await run_live_goal_demo(
                export_dir=export_dir,
                sadl_repo_dir=sadl_repo,
                goal_image_path=Path("goals/portal.png"),
                output_mp4=mp4,
                uri=uri,
                max_chunks=35,
                horizon=5,
                execute_steps_per_replan=3,
                use_mock=use_mock,
                bounds=bounds,
                start_pose=sp,
                target_xz=(0.0, 9.0),
                random_baseline=False,
                seed=7 + t_idx,
            )
            row = {k: v for k, v in res.items() if k != "logs"}
            row["success"] = bool(row.get("min_dist_blocks", 999.0) <= success_radius)
            trials.append(row)
        results["scenes"]["portal_goal"] = {
            "num_trials": len(trials),
            "success_radius_blocks": success_radius,
            "success_count": sum(1 for t in trials if t["success"]),
            "mean_final_dist_blocks": round(float(np.mean([t["final_dist_blocks"] for t in trials])), 3),
            "mean_min_dist_blocks": round(float(np.mean([t["min_dist_blocks"] for t in trials])), 3),
            "trials": trials,
        }

    if "portal_random_baseline" in scenes:
        trials = []
        for t_idx, sp in enumerate(portal_spawns):
            print(f"\n[demo] Running portal_random_baseline trial {t_idx + 1}/3 (matched start pose)...")
            mp4 = out_dir / (f"live_portal_random_baseline.mp4" if t_idx == 0 else f"live_portal_random_baseline_t{t_idx + 1}.mp4")
            res = await run_live_goal_demo(
                export_dir=export_dir,
                sadl_repo_dir=sadl_repo,
                goal_image_path=Path("goals/portal.png"),
                output_mp4=mp4,
                uri=uri,
                max_chunks=35,
                horizon=5,
                execute_steps_per_replan=3,
                use_mock=use_mock,
                bounds=bounds,
                start_pose=sp,
                target_xz=(0.0, 9.0),
                random_baseline=True,
                seed=7 + t_idx,
            )
            row = {k: v for k, v in res.items() if k != "logs"}
            row["success"] = bool(row.get("min_dist_blocks", 999.0) <= success_radius)
            trials.append(row)
        results["scenes"]["portal_random_baseline"] = {
            "num_trials": len(trials),
            "success_radius_blocks": success_radius,
            "success_count": sum(1 for t in trials if t["success"]),
            "mean_final_dist_blocks": round(float(np.mean([t["final_dist_blocks"] for t in trials])), 3),
            "mean_min_dist_blocks": round(float(np.mean([t["min_dist_blocks"] for t in trials])), 3),
            "trials": trials,
        }

    # Optional extra ablation arms (e.g. `sadl_off`, `naive_no_reg`) on the exact same 3 Portal spawns
    for arm_name in (ablation_arms or []):
        arm_dir = export_dir.parent / arm_name
        if not arm_dir.exists():
            print(f"[demo] Skipping ablation arm {arm_name}: {arm_dir} not found")
            continue
        trials = []
        for t_idx, sp in enumerate(portal_spawns):
            print(f"\n[demo] Running portal_goal_{arm_name} trial {t_idx + 1}/3...")
            mp4 = out_dir / f"live_portal_{arm_name}_t{t_idx + 1}.mp4"
            res = await run_live_goal_demo(
                export_dir=arm_dir,
                sadl_repo_dir=sadl_repo,
                goal_image_path=Path("goals/portal.png"),
                output_mp4=mp4,
                uri=uri,
                max_chunks=35,
                horizon=5,
                execute_steps_per_replan=3,
                use_mock=use_mock,
                bounds=bounds,
                start_pose=sp,
                target_xz=(0.0, 9.0),
                random_baseline=False,
                seed=7 + t_idx,
            )
            row = {k: v for k, v in res.items() if k != "logs"}
            row["success"] = bool(row.get("min_dist_blocks", 999.0) <= success_radius)
            trials.append(row)
        results["scenes"][f"portal_goal_{arm_name}"] = {
            "num_trials": len(trials),
            "success_radius_blocks": success_radius,
            "success_count": sum(1 for t in trials if t["success"]),
            "mean_final_dist_blocks": round(float(np.mean([t["final_dist_blocks"] for t in trials])), 3),
            "mean_min_dist_blocks": round(float(np.mean([t["min_dist_blocks"] for t in trials])), 3),
            "trials": trials,
        }

    # Scene 1C: INTACT Direct -> Gold Tower
    if "gold_goal" in scenes:
        print("\n[demo] Running gold_goal (INTACT Direct)...")
        res = await run_live_goal_demo(
            export_dir=export_dir,
            sadl_repo_dir=sadl_repo,
            goal_image_path=Path("goals/gold.png"),
            output_mp4=out_dir / "live_gold_goal.mp4",
            uri=uri,
            max_chunks=35,
            horizon=5,
            execute_steps_per_replan=3,
            use_mock=use_mock,
            bounds=bounds,
            start_pose=(-5.0, bounds.y_ground, 4.0, 60.0, 0.0),
            target_xz=(9.0, 0.0),
            random_baseline=False,
        )
        results["scenes"]["gold_goal"] = {k: v for k, v in res.items() if k != "logs"}

    # Scene 1D: Anti-GPS Moved Landmark Test (move Gold Tower from East to South-West live!)
    if "gold_moved_antigps" in scenes and not use_mock:
        print("\n[demo] Running gold_moved_antigps (moving Gold Tower live)...")
        move_cmds = [
            f"fill 10 {yg} -1 11 {yg + 5} 1 air",
            f"fill -7 {yg} -6 -6 {yg + 5} -4 gold_block",
        ]
        restore_cmds = [
            f"fill -7 {yg} -6 -6 {yg + 5} -4 air",
            f"fill 10 {yg} -1 11 {yg + 5} 1 gold_block",
        ]
        await _run_commands(uri, move_cmds)
        try:
            res = await run_live_goal_demo(
                export_dir=export_dir,
                sadl_repo_dir=sadl_repo,
                goal_image_path=Path("goals/gold.png"),
                output_mp4=out_dir / "live_gold_moved_antigps.mp4",
                uri=uri,
                max_chunks=35,
                horizon=5,
                execute_steps_per_replan=3,
                use_mock=False,
                bounds=bounds,
                start_pose=(1.0, bounds.y_ground, 2.0, -35.0, 0.0),
                target_xz=(-6.5, -5.0),
                random_baseline=False,
            )
            final_x, _, final_z = res["final_xyz"]
            res_summary = {k: v for k, v in res.items() if k != "logs"}
            res_summary["dist_to_old_gold_blocks"] = round(float(math.hypot(final_x - 9.0, final_z - 0.0)), 3)
            res_summary["dist_to_new_gold_blocks"] = res_summary.get("final_dist_blocks")
            results["scenes"]["gold_moved_antigps"] = res_summary
        finally:
            await _run_commands(uri, restore_cmds)

    # Scene 2A: Live Physics Surprise Meter + `/tp` Glitch
    if "surprise_tp" in scenes:
        print("\n[demo] Running surprise_tp (conformal calibration + /tp glitch)...")
        res = await run_live_surprise_demo(
            export_dir=export_dir,
            sadl_repo_dir=sadl_repo,
            output_mp4=out_dir / "live_surprise_tp.mp4",
            uri=uri,
            calibration_steps=199,
            demo_steps=80,
            glitch_at_step=36,
            glitch_command=f"tp @p 7.5 {bounds.y_ground:.1f} 7.5 180 0",
            use_mock=use_mock,
            bounds=bounds,
            seed=123,
        )
        steps = res["steps"]
        glitch_step = next((s for s in steps if s["is_glitch_step"]), None)
        normal_p = [s["p_value"] for s in steps if s["step"] < 36]
        results["scenes"]["surprise_tp"] = {
            "device": res["device"],
            "null_mean": res["null_mean"],
            "null_std": res["null_std"],
            "glitch_step": glitch_step,
            "pre_glitch_min_p": min(normal_p) if normal_p else None,
            "pre_glitch_false_alerts_p01": sum(1 for p in normal_p if p <= 0.01),
            "video_path": res["video_path"],
        }

    # Scene 2B: Live "Hacked World" Surprise Meter + Instant Obsidian Wall Spawn
    if "surprise_wall" in scenes and not use_mock:
        print("\n[demo] Running surprise_wall (instant obsidian wall spawn)...")
        # Spawn a tall obsidian wall right across the arena center z=0 (then remove after demo)
        wall_cmd = f"fill -3 {yg} 0 3 {yg + 4} 0 obsidian"
        clear_cmd = f"fill -3 {yg} 0 3 {yg + 4} 0 air"
        try:
            res = await run_live_surprise_demo(
                export_dir=export_dir,
                sadl_repo_dir=sadl_repo,
                output_mp4=out_dir / "live_surprise_wall.mp4",
                uri=uri,
                calibration_steps=199,
                demo_steps=80,
                glitch_at_step=36,
                glitch_command=wall_cmd,
                use_mock=False,
                bounds=bounds,
                seed=456,
            )
            steps = res["steps"]
            pre_wall = [s for s in steps if s["step"] < 36]
            window_after = [s for s in steps if 36 <= s["step"] <= 42]
            peak = max(window_after, key=lambda s: s["residual"]) if window_after else None
            results["scenes"]["surprise_wall"] = {
                "device": res["device"],
                "null_mean": res["null_mean"],
                "null_std": res["null_std"],
                "peak_post_wall_step": peak,
                "pre_glitch_min_p": min((s["p_value"] for s in pre_wall), default=1.0),
                "pre_glitch_false_alerts_p01": sum(1 for s in pre_wall if s["p_value"] <= 0.01),
                "video_path": res["video_path"],
            }
        finally:
            await _run_commands(uri, [clear_cmd])

    summary_path = out_dir / "live_demos_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[OK] Unified live demo summary written to {summary_path}")
    return results


def main() -> None:
    all_scenes = [
        "portal_goal",
        "portal_random_baseline",
        "gold_goal",
        "gold_moved_antigps",
        "surprise_tp",
        "surprise_wall",
    ]
    parser = argparse.ArgumentParser(description="Run verified live Minecraft 3D SADL demos")
    parser.add_argument("--export-dir", default="exports/sadl_on")
    parser.add_argument("--sadl-repo", default="external/SADL")
    parser.add_argument("--uri", default="ws://127.0.0.1:8765")
    parser.add_argument("--scenes", nargs="+", default=all_scenes, choices=all_scenes)
    parser.add_argument("--ablation-arms", nargs="*", default=[], help="Extra arms to benchmark on Portal spawns (e.g. sadl_off naive_no_reg)")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()

    asyncio.run(
        run_suite(
            export_dir=Path(args.export_dir),
            sadl_repo=Path(args.sadl_repo),
            uri=args.uri,
            scenes=args.scenes,
            ablation_arms=args.ablation_arms,
            use_mock=args.mock,
        )
    )


if __name__ == "__main__":
    main()
