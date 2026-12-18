"""Hands-free continuous-action trajectory collector inside Real 3D Minecraft Arena.

Produces `minecraft_arena.h5` matching the exact `stable_worldmodel` & `zju3dv/SADL`
HDF5 contract:
  - 60% smooth goal-directed navigation between randomized arena waypoints
  - 40% smooth Ornstein-Uhlenbeck exploratory arcs + in-place scanning
  - Strict tick alignment (`o_t` paired with `a_t` that transitions `o_t -> o_{t+1}`)
  - Automatic tick-drop detection and integrity validation
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .hdf5_dataset import MinecraftHDF5Writer, validate_sadl_hdf5
from .mc_client import MinecraftBridgeClient, MockMinecraftArenaClient
from .protocol import ACTION_DIM_RAW, ArenaBounds, clip_raw_action


def _wrap_angle_deg(delta: float) -> float:
    return ((delta + 180.0) % 360.0) - 180.0


def _desired_yaw_to_target(x: float, z: float, tx: float, tz: float) -> float:
    """Minecraft yaw convention: 0 deg = +Z (South), 90 deg = -X (West), -90 deg = +X (East)."""
    dx = tx - x
    dz = tz - z
    return math.degrees(math.atan2(-dx, dz))


class SmoothExplorationPolicy:
    """Generates clean, non-jittery 4D continuous actions [forward, strafe, dyaw, dpitch]."""

    def __init__(self, bounds: ArenaBounds, rng: np.random.Generator) -> None:
        self.bounds = bounds
        self.rng = rng
        self.mode = "waypoint"
        self.target_x = 0.0
        self.target_z = 0.0
        self.ou_state = np.zeros((ACTION_DIM_RAW,), dtype=np.float32)

    def reset_episode(self) -> None:
        self.mode = "waypoint" if self.rng.random() < 0.65 else "ou_explore"
        self._pick_new_waypoint()
        self.ou_state = np.zeros((ACTION_DIM_RAW,), dtype=np.float32)

    def _pick_new_waypoint(self) -> None:
        margin = 1.5
        self.target_x = float(self.rng.uniform(self.bounds.x_min + margin, self.bounds.x_max - margin))
        self.target_z = float(self.rng.uniform(self.bounds.z_min + margin, self.bounds.z_max - margin))

    def act(self, state: np.ndarray) -> np.ndarray:
        x, _y, z, yaw, pitch = [float(v) for v in state]

        # Pull back smoothly if near arena boundary
        near_wall = (
            x < self.bounds.x_min + 1.2
            or x > self.bounds.x_max - 1.2
            or z < self.bounds.z_min + 1.2
            or z > self.bounds.z_max - 1.2
        )
        if near_wall:
            self.target_x = float(self.rng.uniform(-4.0, 4.0))
            self.target_z = float(self.rng.uniform(-4.0, 4.0))
            mode = "waypoint"
        else:
            mode = self.mode

        if mode == "waypoint":
            dist = math.hypot(self.target_x - x, self.target_z - z)
            if dist < 1.8:
                self._pick_new_waypoint()
            desired_yaw = _desired_yaw_to_target(x, z, self.target_x, self.target_z)
            err_yaw = _wrap_angle_deg(desired_yaw - yaw)
            dyaw = float(np.clip(err_yaw * 0.28 + self.rng.normal(0.0, 0.8), -self.bounds.max_dyaw_deg, self.bounds.max_dyaw_deg))
            # Slow down while turning sharply, walk forward smoothly when aligned
            align = max(0.0, math.cos(math.radians(err_yaw)))
            forward = float(np.clip(0.85 * align + self.rng.normal(0.0, 0.08), -0.3, 1.0))
            strafe = float(np.clip(self.rng.normal(0.0, 0.18), -0.6, 0.6))
            dpitch = float(np.clip(-0.15 * pitch + self.rng.normal(0.0, 0.5), -self.bounds.max_dpitch_deg, self.bounds.max_dpitch_deg))
            return clip_raw_action([forward, strafe, dyaw, dpitch], self.bounds)

        # Smooth Ornstein-Uhlenbeck exploratory trajectory
        theta = np.array([0.15, 0.25, 0.18, 0.30], dtype=np.float32)
        sigma = np.array([0.28, 0.25, 3.2, 0.9], dtype=np.float32)
        mean = np.array([0.45, 0.0, 0.0, -0.1 * pitch], dtype=np.float32)
        noise = self.rng.normal(0.0, 1.0, size=(ACTION_DIM_RAW,)).astype(np.float32)
        self.ou_state = self.ou_state + theta * (mean - self.ou_state) + sigma * noise
        return clip_raw_action(self.ou_state, self.bounds)


async def collect_dataset(
    output_h5: str | Path,
    num_episodes: int = 200,
    steps_per_episode: int = 240,
    img_size: int = 224,
    uri: str = "ws://127.0.0.1:8765",
    use_mock: bool = False,
    bounds: Optional[ArenaBounds] = None,
    seed: int = 42,
    settle_ticks: int = 2,
    resume: bool = False,
) -> Dict:
    """Collect `num_episodes` clean continuous-action episodes into a validated SADL HDF5.

    Crash-safe: each episode is flushed and cleanly closed to disk immediately upon completion.
    When `resume=True` and `output_h5` is a valid partial HDF5, resumes from `writer.num_episodes`.
    """
    arena = bounds or ArenaBounds()
    rng = np.random.default_rng(seed)
    policy = SmoothExplorationPolicy(arena, rng)

    client = (
        MockMinecraftArenaClient(img_size=img_size, bounds=arena)
        if use_mock
        else MinecraftBridgeClient(uri=uri, img_size=img_size)
    )
    info = await client.connect()
    print(f"[collect] Connected: {info}")

    t0 = time.perf_counter()
    dropped_tick_warnings = 0

    try:
        with MinecraftHDF5Writer(output_h5, img_size=img_size, resume=resume, flush_per_episode=True) as writer:
            start_ep = writer.num_episodes
            if start_ep > 0:
                print(f"[collect] Resuming from episode {start_ep}/{num_episodes} ({writer.total_frames:,} frames on disk)")
                rng = np.random.default_rng(seed + start_ep * 1009)
                policy = SmoothExplorationPolicy(arena, rng)

            for ep in range(start_ep, num_episodes):
                policy.reset_episode()
                sx = float(rng.uniform(arena.x_min + 2.0, arena.x_max - 2.0))
                sz = float(rng.uniform(arena.z_min + 2.0, arena.z_max - 2.0))
                syaw = float(rng.uniform(-180.0, 180.0))
                await client.teleport(sx, arena.y_ground, sz, syaw, 0.0)

                # Wait `settle_ticks` zero-action ticks so teleport frame renders cleanly
                for _ in range(settle_ticks):
                    await client.step([0.0, 0.0, 0.0, 0.0], arena)

                cur = await client.capture()
                frames: List[np.ndarray] = []
                actions: List[np.ndarray] = []
                states: List[np.ndarray] = []
                ticks: List[int] = []

                for _step in range(steps_per_episode):
                    a_t = policy.act(cur.state)
                    nxt = await client.step(a_t, arena)
                    if not use_mock and cur.tick_id > 0 and (nxt.tick_id - cur.tick_id) > 3:
                        dropped_tick_warnings += 1

                    # Align o_t with a_t that transitioned o_t -> o_{t+1}
                    frames.append(cur.frame_rgb)
                    actions.append(nxt.action_applied)
                    states.append(cur.state)
                    ticks.append(cur.tick_id)
                    cur = nxt

                # Append final terminal frame with zero action so window spans include o_T
                frames.append(cur.frame_rgb)
                actions.append(np.zeros((ACTION_DIM_RAW,), dtype=np.float32))
                states.append(cur.state)
                ticks.append(cur.tick_id)

                writer.add_episode(
                    pixels=np.stack(frames, axis=0),
                    actions=np.stack(actions, axis=0),
                    states=np.stack(states, axis=0),
                    tick_ids=np.asarray(ticks, dtype=np.int64),
                )
                ep_recorded = writer.num_episodes
                if ep_recorded % max(1, num_episodes // 18) == 0 or ep_recorded == num_episodes:
                    elapsed = time.perf_counter() - t0
                    new_f = (ep_recorded - start_ep) * (steps_per_episode + 1)
                    print(
                        f"[collect] Episode {ep_recorded:4d}/{num_episodes} | TotalFrames={writer.total_frames:,} "
                        f"| {new_f/max(elapsed,1e-6):.1f} FPS | Elapsed={elapsed:.1f}s"
                    )
    finally:
        await client.close()

    report = validate_sadl_hdf5(output_h5, expected_img_size=img_size)
    report["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    report["dropped_tick_warnings"] = dropped_tick_warnings
    report["use_mock"] = use_mock

    rep_path = Path(output_h5).with_suffix(".report.json")
    rep_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[collect] Validated HDF5 saved: {output_h5} ({report['size_mb']} MB)")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Collect continuous 3D Minecraft arena trajectories in SADL HDF5 format")
    parser.add_argument("--output", default="data/minecraft_arena.h5")
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--uri", default="ws://127.0.0.1:8765")
    parser.add_argument("--mock", action="store_true", help="Use built-in 3D raycasted mock arena")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from an existing crash-safe HDF5")
    args = parser.parse_args()

    asyncio.run(
        collect_dataset(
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
