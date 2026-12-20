"""Crash-safe dynamic v2 HDF5 collector for Minecraft 3D (obstacles + moving Gold Tower + lighting).

Writes an exact `zju3dv/SADL` HDF5 (`pixels`, `action`, `state`, `tick_id`, `ep_len`, `ep_offset`)
PLUS eval-only per-episode metadata (`tower_pos`, `pillars`, `lighting`, `policy_type`,
`canonical_goal_pixels`) for high-DOF probes and geodesic distance head evaluation.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from pathlib import Path
from typing import Dict, List

import h5py
import numpy as np

from .collect import SmoothExplorationPolicy
from .dynamic_arena import (
    AStarArenaPlanner,
    DynamicLayout,
    build_layout_commands,
    build_shell_commands,
    sample_dynamic_layout,
    sample_valid_spawn,
)
from .hdf5_dataset import MinecraftHDF5Writer, validate_sadl_hdf5
from .mc_client import MinecraftBridgeClient, MockMinecraftArenaClient
from .protocol import ArenaBounds


class DynamicMinecraftHDF5Writer(MinecraftHDF5Writer):
    """Extends crash-safe `MinecraftHDF5Writer` with v2 per-episode eval metadata."""

    def __init__(
        self,
        path: str | Path,
        img_size: int = 224,
        compression: str = "lzf",
        resume: bool = False,
        flush_per_episode: bool = True,
    ) -> None:
        super().__init__(
            path=path,
            img_size=img_size,
            compression=compression,
            resume=resume,
            flush_per_episode=flush_per_episode,
        )
        with h5py.File(self.path, "a") as f:
            if "tower_pos" not in f:
                f.create_dataset("tower_pos", shape=(0, 2), maxshape=(None, 2), dtype=np.float32)
                f.create_dataset("pillars", shape=(0, 3, 3), maxshape=(None, 3, 3), dtype=np.float32)
                f.create_dataset("lighting", shape=(0,), maxshape=(None,), dtype=np.int64)
                f.create_dataset("policy_type", shape=(0,), maxshape=(None,), dtype=np.int64)
                f.create_dataset(
                    "canonical_goal_pixels",
                    shape=(0, self.img_size, self.img_size, 3),
                    maxshape=(None, self.img_size, self.img_size, 3),
                    dtype=np.uint8,
                    chunks=(10, self.img_size, self.img_size, 3),
                    compression=self.compression,
                )
                f.attrs["arena_version"] = "dynamic_v2_obstacles_moving_tower_lighting"

    def add_dynamic_episode(
        self,
        pixels: np.ndarray,
        actions: np.ndarray,
        states: np.ndarray,
        tick_ids: np.ndarray,
        layout: DynamicLayout,
        policy_type: int,
        canonical_goal_rgb: np.ndarray,
    ) -> None:
        self.add_episode(pixels=pixels, actions=actions, states=states, tick_ids=tick_ids)
        ep_idx = self.num_episodes - 1

        pil_arr = np.zeros((3, 3), dtype=np.float32)
        for i, (px, pz) in enumerate(layout.pillars[:3]):
            pil_arr[i] = [float(px) + 1.0, float(pz) + 1.0, 1.0]

        with h5py.File(self.path, "a") as f:
            n_eps = self.num_episodes
            f["tower_pos"].resize(n_eps, axis=0)
            f["pillars"].resize(n_eps, axis=0)
            f["lighting"].resize(n_eps, axis=0)
            f["policy_type"].resize(n_eps, axis=0)
            f["canonical_goal_pixels"].resize(n_eps, axis=0)

            f["tower_pos"][ep_idx] = np.asarray(layout.tower_center, dtype=np.float32)
            f["pillars"][ep_idx] = pil_arr
            f["lighting"][ep_idx] = int(layout.lighting_tick)
            f["policy_type"][ep_idx] = int(policy_type)
            f["canonical_goal_pixels"][ep_idx] = canonical_goal_rgb.astype(np.uint8)
            f.flush()


async def collect_dynamic_v2_dataset(
    output_h5: str | Path,
    num_episodes: int = 300,
    steps_per_episode: int = 180,
    img_size: int = 224,
    uri: str = "ws://127.0.0.1:8765",
    use_mock: bool = False,
    seed: int = 2026,
    resume: bool = False,
) -> Dict:
    """Collect crash-safe dynamic v2 trajectories (35% OU, 40% noisy A*, 25% approach)."""
    arena = ArenaBounds(x_min=-10.8, x_max=10.8, z_min=-10.8, z_max=10.8, y_ground=-60.0)
    rng = np.random.default_rng(seed)
    ou_policy = SmoothExplorationPolicy(arena, rng)

    client = (
        MockMinecraftArenaClient(img_size=img_size, bounds=arena)
        if use_mock
        else MinecraftBridgeClient(uri=uri, img_size=img_size, timeout=12.0)
    )
    pong = await client.connect()
    print(f"[collect_v2] Connected: {pong}")

    # Build outer directional shell once
    if not use_mock:
        for cmd in build_shell_commands():
            await client.command(cmd)
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.3)

    t0 = time.perf_counter()
    with DynamicMinecraftHDF5Writer(output_h5, img_size=img_size, resume=resume) as writer:
        start_ep = writer.num_episodes if resume else 0
        if start_ep > 0:
            print(f"[collect_v2] Resuming from episode {start_ep}/{num_episodes}")

        try:
            for ep in range(num_episodes):
                # Always advance RNG deterministically per episode so resume produces identical layouts!
                ep_rng = np.random.default_rng(seed * 1000 + ep)
                layout = sample_dynamic_layout(layout_id=ep, rng=ep_rng)
                p_draw = float(ep_rng.random())
                if p_draw < 0.35:
                    policy_type = 0  # Smooth OU exploration
                elif p_draw < 0.75:
                    policy_type = 1  # Noisy A* obstacle-routing toward Gold Tower
                else:
                    policy_type = 2  # Noisy approach & settle near Gold Tower

                spawn_pose = sample_valid_spawn(
                    layout,
                    rng=ep_rng,
                    min_goal_dist=8.0 if policy_type == 1 else (5.0 if policy_type == 2 else 4.0),
                    prefer_pillar_between=(policy_type == 1),
                    in_fov_prob=0.80 if policy_type == 2 else 0.65,
                )
                if ep < start_ep:
                    continue

                if use_mock:
                    # Update mock landmarks dynamically so mock tests exercise changing layouts
                    client.landmarks = [
                        (layout.tower_center[0], layout.tower_center[1], 1.6, (240, 200, 35)),
                        *[(px + 1.0, pz + 1.0, 1.5, (45, 25, 60)) for px, pz in layout.pillars],
                    ]
                else:
                    for cmd in build_layout_commands(layout):
                        await client.command(cmd)
                        await asyncio.sleep(0.035)
                    await asyncio.sleep(0.12)

                # 1. Capture exact canonical goal photo facing the Gold Tower (zero tick cost!)
                gx, gy, gz, gyaw, gpitch = layout.canonical_goal_pose
                await client.teleport(gx, gy, gz, gyaw, gpitch)
                if not use_mock:
                    await asyncio.sleep(0.10)
                goal_cap = await client.capture()
                canonical_goal_rgb = goal_cap.frame_rgb.copy()

                # 2. Spawn Steve at episode start & settle 2 no-op ticks
                sx, sy, sz, syaw, spitch = spawn_pose
                await client.teleport(sx, sy, sz, syaw, spitch)
                if not use_mock:
                    await asyncio.sleep(0.10)
                cur = await client.capture()
                for _ in range(2):
                    cur = await client.step([0.0, 0.0, 0.0, 0.0], arena)

                planner = AStarArenaPlanner(layout, inflation=1)
                ou_policy.rng = ep_rng
                ou_policy.reset_episode()

                frames: List[np.ndarray] = [cur.frame_rgb]
                actions: List[np.ndarray] = []
                states: List[np.ndarray] = [cur.state]
                tick_ids: List[int] = [cur.tick_id]

                for _step in range(steps_per_episode):
                    if policy_type == 0:
                        act = ou_policy.act(cur.state)
                    elif policy_type == 1:
                        act = planner.next_noisy_action(
                            cur.state, (gx, gz), ep_rng, arena, yaw_noise_std=1.8, fwd_noise_std=0.14, stop_dist=0.9
                        )
                    else:
                        act = planner.next_noisy_action(
                            cur.state, (gx, gz), ep_rng, arena, yaw_noise_std=2.4, fwd_noise_std=0.18, stop_dist=0.7
                        )
                    nxt = await client.step(act, arena)
                    actions.append(nxt.action_applied)
                    frames.append(nxt.frame_rgb)
                    states.append(nxt.state)
                    tick_ids.append(nxt.tick_id)
                    cur = nxt

                actions.append(np.zeros((4,), dtype=np.float32))
                st_arr = np.stack(states, axis=0)
                if not use_mock:
                    max_disp = float(np.hypot(st_arr[:, 0] - st_arr[0, 0], st_arr[:, 2] - st_arr[0, 2]).max())
                    if max_disp < 0.5:
                        raise RuntimeError(
                            f"Minecraft appears paused/frozen on ep {ep} (max_disp={max_disp:.3f} blk < 0.5). "
                            "Ensure pauseOnLostFocus:false and unpause before resuming with --resume."
                        )
                writer.add_dynamic_episode(
                    pixels=np.stack(frames, axis=0),
                    actions=np.stack(actions, axis=0),
                    states=st_arr,
                    tick_ids=np.asarray(tick_ids, dtype=np.int64),
                    layout=layout,
                    policy_type=policy_type,
                    canonical_goal_rgb=canonical_goal_rgb,
                )

                if (ep + 1) % 10 == 0 or (ep + 1) == num_episodes:
                    elapsed = time.perf_counter() - t0
                    done_eps = (ep + 1) - start_ep
                    fps = (done_eps * (steps_per_episode + 1)) / max(elapsed, 1e-6)
                    eta_m = ((num_episodes - (ep + 1)) * (elapsed / max(done_eps, 1))) / 60.0
                    print(
                        f"[collect_v2] ep {ep + 1:3d}/{num_episodes} | frames={writer.total_frames:,} "
                        f"| {fps:.1f} fps | ETA={eta_m:.1f}m | layout=({len(layout.pillars)} pil, light={layout.lighting_tick})"
                    )
        finally:
            await client.close()

    report = validate_sadl_hdf5(output_h5, expected_img_size=img_size)
    report["arena_version"] = "dynamic_v2_obstacles_moving_tower_lighting"
    report["use_mock"] = use_mock

    # Compute reproducible v2 dataset provenance & displacement audit directly into the report
    h_sha = hashlib.sha256()
    with open(output_h5, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h_sha.update(chunk)
    with h5py.File(output_h5, "r") as hf:
        ep_len = hf["ep_len"][:]
        ep_off = hf["ep_offset"][:]
        st_all = hf["state"][:]
        disps = [
            float(np.hypot(st_all[o : o + l, 0] - st_all[o, 0], st_all[o : o + l, 2] - st_all[o, 2]).max())
            for o, l in zip(ep_off, ep_len)
        ]
        n_pil = hf["num_pillars"][:] if "num_pillars" in hf else np.array([], dtype=np.int64)
        l_tks = hf["lighting_tick"][:] if "lighting_tick" in hf else np.array([], dtype=np.int64)
        p_ty = hf["policy_type"][:] if "policy_type" in hf else np.array([], dtype=np.int64)
    report["v2_audit"] = {
        "sha256": h_sha.hexdigest(),
        "frozen_episodes_lt_0_5_blk": int(sum(1 for d in disps if d < 0.5)),
        "min_disp_blk": round(float(min(disps)) if disps else 0.0, 2),
        "median_disp_blk": round(float(np.median(disps)) if disps else 0.0, 2),
        "pillar_counts_1_2_3": [int((n_pil == k).sum()) for k in (1, 2, 3)],
        "lighting_counts_1k_6k_12k": [int((l_tks == tk).sum()) for tk in (1000, 6000, 12000)],
        "policy_counts_0_1_2": [int((p_ty == pt).sum()) for pt in (0, 1, 2)],
    }

    rep_path = Path(output_h5).with_suffix(".report.json")
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[collect_v2] Validated dynamic v2 HDF5 saved: {output_h5} ({report['size_mb']} MiB)")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect dynamic v2 3D Minecraft trajectories (obstacles + moving tower)")
    parser.add_argument("--output", default="data/minecraft_dynamic_v2.h5")
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--uri", default="ws://127.0.0.1:8765")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    asyncio.run(
        collect_dynamic_v2_dataset(
            output_h5=args.output,
            num_episodes=args.episodes,
            steps_per_episode=args.steps,
            img_size=args.img_size,
            uri=args.uri,
            use_mock=args.mock,
            seed=args.seed,
            resume=args.resume,
        )
    )
