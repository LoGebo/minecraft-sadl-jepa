#!/usr/bin/env python3
"""Reproducible Live 4-Way Goal-Swap Compass Test in real 3D Minecraft 1.21.1.

Spawns Steve at the exact same center pose `(0, -60, 0, yaw=180, pitch=0)` 4 times,
swapping ONLY the target goal PNG (`portal`, `gold`, `chest`, `tree`), runs
`sadl_on` live via INTACT Direct, logs `outputs/goal_swap_results.json`, and renders
both the 2x2 split-screen MP4 (`outputs/live_goalswap_2x2.mp4`) and lightweight
GitHub README GIF (`data/demo_goalswap_2x2.gif`).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Tuple

import imageio_ffmpeg
import numpy as np

from mc_sadl_jepa.live_demo import run_live_goal_demo

CENTER_SPAWN: Tuple[float, float, float, float, float] = (0.0, -60.0, 0.0, 180.0, 0.0)
GOALS: List[Tuple[str, str, Tuple[float, float]]] = [
    ("portal", "goals/portal.png", (0.0, 9.0)),
    ("gold", "goals/gold.png", (9.0, 0.0)),
    ("chest", "goals/chest.png", (0.0, -7.5)),
    ("tree", "goals/tree.png", (-9.0, 0.0)),
]


def render_2x2_media(root: Path) -> None:
    """Compose the 4 recorded MP4s into a 2x2 split-screen MP4 + lightweight GIF."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    mp4_out = root / "outputs" / "live_goalswap_2x2.mp4"
    gif_out = root / "data" / "demo_goalswap_2x2.gif"

    inputs: List[str] = []
    for name, _, _ in GOALS:
        inputs.extend(["-i", str(root / "outputs" / f"live_goalswap_{name}.mp4")])

    filter_mp4 = (
        "[0:v]scale=480:360[v0];[1:v]scale=480:360[v1];"
        "[2:v]scale=480:360[v2];[3:v]scale=480:360[v3];"
        "[v0][v1]hstack=inputs=2[top];[v2][v3]hstack=inputs=2[bot];"
        "[top][bot]vstack=inputs=2[out]"
    )
    subprocess.run(
        [
            ffmpeg,
            "-y",
            *inputs,
            "-filter_complex",
            filter_mp4,
            "-map",
            "[out]",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "20",
            str(mp4_out),
        ],
        check=True,
    )

    filter_gif = (
        "fps=10,scale=540:-1:flags=lanczos,split[s0][s1];"
        "[s0]palettegen=max_colors=128[p];"
        "[s1][p]paletteuse=dither=bayer"
    )
    subprocess.run(
        [ffmpeg, "-y", "-i", str(mp4_out), "-vf", filter_gif, str(gif_out)],
        check=True,
    )
    print(f"[OK] Rendered {mp4_out} and {gif_out}")


async def run_all(args: argparse.Namespace) -> None:
    root = Path(__file__).resolve().parent.parent
    results: Dict[str, object] = {
        "spawn_pose": list(CENTER_SPAWN),
        "goals": {},
    }
    final_xy: List[np.ndarray] = []

    for name, goal_rel, target_xz in GOALS:
        out_mp4 = root / "outputs" / f"live_goalswap_{name}.mp4"
        summary = await run_live_goal_demo(
            export_dir=root / "exports" / args.arm,
            sadl_repo=root / "external" / "SADL",
            goal_image_path=root / goal_rel,
            output_mp4=out_mp4,
            uri=args.uri,
            use_mock=args.mock,
            max_chunks=args.max_chunks,
            execute_steps_per_replan=args.exec_steps,
            start_pose=CENTER_SPAWN,
            target_xz=target_xz,
            seed=args.seed,
        )
        final_xyz = summary["final_xyz"]
        final_xy.append(np.array([final_xyz[0], final_xyz[2]], dtype=np.float64))
        results["goals"][name] = {
            "target_xz": list(target_xz),
            "initial_dist_blocks": round(float(summary["initial_dist_blocks"]), 3),
            "min_dist_blocks": round(float(summary["min_dist_blocks"]), 3),
            "final_dist_blocks": round(float(summary["final_dist_blocks"]), 3),
            "final_xyz": [round(float(v), 3) for v in final_xyz],
            "initial_latent_l2": round(float(summary["initial_latent_error"]), 3),
            "final_latent_l2": round(float(summary["final_latent_error"]), 3),
            "reached_within_3_5_blk": bool(summary["min_dist_blocks"] <= 3.5),
            "final_within_3_5_blk": bool(summary["final_dist_blocks"] <= 3.5),
            "video_path": f"outputs/live_goalswap_{name}.mp4",
        }

    dists = [
        float(np.linalg.norm(final_xy[i] - final_xy[j]))
        for i in range(len(final_xy))
        for j in range(i + 1, len(final_xy))
    ]
    results["mean_pairwise_final_separation_blocks"] = round(float(np.mean(dists)), 3)
    results["goals_reached_count"] = sum(
        1 for g in results["goals"].values() if g["reached_within_3_5_blk"]
    )
    results["goals_final_count"] = sum(
        1 for g in results["goals"].values() if g["final_within_3_5_blk"]
    )

    out_json = root / "outputs" / "goal_swap_results.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved {out_json}")

    if not args.skip_media:
        render_2x2_media(root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Live 4-Way Goal-Swap Compass Test in Minecraft 3D")
    parser.add_argument("--arm", default="sadl_on")
    parser.add_argument("--uri", default="ws://127.0.0.1:8765")
    parser.add_argument("--max-chunks", type=int, default=35)
    parser.add_argument("--exec-steps", type=int, default=3)
    parser.add_argument("--seed", type=int, default=3072)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--skip-media", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
