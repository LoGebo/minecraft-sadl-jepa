"""v2 Closed-Loop Controller:
  - `intact_direct`: Official `zju3dv/SADL` short-horizon INTACT actor (zero candidate search)
  - `cem_cold`: Short-horizon `ARPredictor + D_theta` CEM (documents yaw-drift limitation at frameskip=2)
  - `policy_no_brake`: Frozen-JEPA `LatentPolicyHead(h_{t-2:t}, h_goal)` without latent arrival brake
  - `policy_brake`: Frozen-JEPA `LatentPolicyHead(h_{t-2:t}, h_goal)` + zero-GPS calibrated Arrival Brake
    (`p_arrived >= p_stop`) + optional pure-visual `D_theta` re-orientation search when occluded/stalled.

Zero GPS coordinates are ever fed to any controller at inference.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
import torch

from .dynamic_arena import (
    AStarArenaPlanner,
    DynamicLayout,
    build_layout_commands,
    minecraft_yaw_toward,
    wrap_angle_deg,
)
from .geodesic import GeodesicDistanceHead
from .live_demo import render_hud_frame, synchronize_device
from .policy_v2 import LatentPolicyHead
from .protocol import ACTION_DIM_RAW, ActionStats, ArenaBounds, clip_raw_action, preprocess_pixels_uint8


class V2LatentPlanner:
    """Unified zero-GPS controller supporting `intact_direct`, `cem_cold`, `intact_cem_warm`,
    `policy_no_brake`, and `policy_brake` on frozen `zju3dv/SADL` / `LeWM` checkpoints.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        stats: ActionStats,
        geodesic_head: Optional[GeodesicDistanceHead],
        brake_cfg: Dict[str, float],
        device: str,
        mode: str = "policy_brake",
        policy_head: Optional[LatentPolicyHead] = None,
        policy_metrics: Optional[Dict[str, Any]] = None,
        horizon: int = 3,
        cem_samples: int = 48,
        cem_iters: int = 2,
        cem_elites: int = 8,
        yaw_ema: float = 0.65,
    ) -> None:
        self.model = model
        self.stats = stats
        self.head = geodesic_head
        self.policy_head = policy_head
        self.policy_metrics = policy_metrics or {}
        self.brake_cfg = brake_cfg
        self.device = device
        self.mode = mode
        self.horizon = int(horizon)
        self.cem_samples = int(cem_samples)
        self.cem_iters = int(cem_iters)
        self.cem_elites = int(cem_elites)
        self.yaw_ema = float(yaw_ema)
        self.prev_plan_norm: Optional[np.ndarray] = None
        self.prev_dyaw: float = 0.0
        self.zero_act_norm = torch.from_numpy(stats.normalized_zero_pad()).to(device=device, dtype=torch.float32)

    def reset(self) -> None:
        self.prev_plan_norm = None
        self.prev_dyaw = 0.0

    def _terminal_cost(self, z_cand: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
        zg = z_goal.expand_as(z_cand)
        if self.head is not None:
            return self.head(z_cand, zg)
        return torch.norm(z_cand - zg, dim=-1)

    def _rollout_batch(
        self,
        z_hist: torch.Tensor,
        a_hist: torch.Tensor,
        cand_actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N = cand_actions.shape[0]
        H = z_hist.shape[1]
        cur_z = z_hist.expand(N, -1, -1).clone()
        a_seq_norm = torch.cat([a_hist[:, 1:, :].expand(N, -1, -1), cand_actions], dim=1)
        a_seq_emb = self.model.action_encoder(a_seq_norm)

        z_prev = cur_z[:, -1, :]
        for k in range(self.horizon):
            a_win = a_seq_emb[:, k : k + H, :]
            pred_next = self.model.predict(cur_z, a_win)[:, -1:, :]
            z_prev = cur_z[:, -1, :]
            cur_z = torch.cat([cur_z[:, 1:, :], pred_next], dim=1)
        return cur_z[:, -1, :], z_prev

    def coast_check_should_brake(
        self,
        z_hist: torch.Tensor,
        a_hist: torch.Tensor,
        z_goal: torch.Tensor,
        coast_steps: int = 2,
    ) -> Tuple[bool, float]:
        d_stop = float(self.brake_cfg.get("d_stop", 2.0))
        with torch.inference_mode():
            noop_plan = self.zero_act_norm.view(1, 1, -1).expand(1, coast_steps, -1)
            H = z_hist.shape[1]
            cur_z = z_hist.clone()
            a_seq_norm = torch.cat([a_hist[:, 1:, :], noop_plan], dim=1)
            a_seq_emb = self.model.action_encoder(a_seq_norm)
            for k in range(coast_steps):
                pred_next = self.model.predict(cur_z, a_seq_emb[:, k : k + H, :])[:, -1:, :]
                cur_z = torch.cat([cur_z[:, 1:, :], pred_next], dim=1)
            d_coast = float(self._terminal_cost(cur_z[:, -1, :], z_goal.unsqueeze(0)).item())
        return (d_coast <= d_stop), d_coast

    def plan_next_macro_action(
        self,
        px_t: torch.Tensor,
        act_t: torch.Tensor,
        goal_t: torch.Tensor,
        z_goal: torch.Tensor,
        rng: np.random.Generator,
        sigma_boost: float = 1.0,
        h_goal: Optional[torch.Tensor] = None,
        mstep: int = 0,
    ) -> Tuple[np.ndarray, float, float, float, bool]:
        """Plan one macro-step action. Returns `(raw_grouped_8d, solve_ms, cur_d, aux_score, braked)`."""
        synchronize_device(self.device)
        t0 = time.perf_counter()
        frameskip = int(self.stats.frameskip)

        with torch.inference_mode():
            info = {"pixels": px_t, "action": act_t, "goal": goal_t}
            enc = self.model.encode({"pixels": px_t, "action": act_t})
            z_hist = enc["emb"]   # (1, H, D)
            h_hist = enc["h_cls"] # (1, H, D)
            cur_d = float(self._terminal_cost(z_hist[:, -1, :], z_goal.unsqueeze(0)).item())

            if self.mode in ("policy_brake", "policy_no_brake"):
                if self.policy_head is None or h_goal is None:
                    raise RuntimeError(f"Mode '{self.mode}' requires a loaded LatentPolicyHead and h_goal.")
                raw_4d, p_arr = self.policy_head.predict_action_and_brake(
                    h_hist[:, 0, :], h_hist[:, 1, :], h_hist[:, 2, :], h_goal.unsqueeze(0)
                )
                p_stop = float(self.policy_metrics.get("calibrated_p_stop", 0.55))
                braked = bool(self.mode == "policy_brake" and mstep >= 4 and p_arr >= p_stop)
                if braked:
                    raw_4d = np.zeros(4, dtype=np.float32)
                raw_grouped = np.tile(raw_4d, frameskip).astype(np.float32)
                synchronize_device(self.device)
                solve_ms = (time.perf_counter() - t0) * 1000.0
                return raw_grouped, solve_ms, cur_d, p_arr, braked

            # Legacy / ablation world-model modes: intact_direct, cem_cold, intact_cem_warm, intact_cem_no_brake
            use_brake = self.mode != "intact_cem_no_brake"
            braked = False
            coast_d = cur_d
            d_stop = max(float(self.brake_cfg.get("d_stop", 1.8)), 1.8)
            if use_brake and self.head is not None and mstep >= 4 and cur_d <= d_stop:
                _, coast_d = self.coast_check_should_brake(z_hist, act_t, z_goal, coast_steps=2)
                braked = bool(cur_d <= d_stop and coast_d <= d_stop)

            if braked:
                best_norm = self.zero_act_norm.detach().cpu().numpy()
                synchronize_device(self.device)
                solve_ms = (time.perf_counter() - t0) * 1000.0
                return self.stats.denormalize(best_norm), solve_ms, cur_d, coast_d, True

            if self.mode == "intact_direct":
                plan_norm = self.model.get_action(info, horizon=self.horizon)[0].detach().cpu().numpy()
                self.prev_plan_norm = plan_norm
                best_norm = plan_norm[0]
            else:
                A_dim = int(self.stats.action_dim)
                if self.mode in ("intact_cem_warm", "intact_cem_no_brake"):
                    mean = self.model.get_action(info, horizon=self.horizon)[0].clone()
                else:
                    mean = torch.zeros((self.horizon, A_dim), device=self.device, dtype=torch.float32)

                std = torch.full((self.horizon, A_dim), 0.75 * sigma_boost, device=self.device, dtype=torch.float32)
                best_seq = mean.clone()
                best_cost = float("inf")
                for it in range(self.cem_iters):
                    eps = torch.from_numpy(
                        rng.normal(0.0, 1.0, size=(self.cem_samples, self.horizon, A_dim)).astype(np.float32)
                    ).to(self.device)
                    cands = mean.unsqueeze(0) + std.unsqueeze(0) * eps
                    cands[0] = mean
                    if it == 0 and self.prev_plan_norm is not None:
                        shifted = np.concatenate([self.prev_plan_norm[1:], self.prev_plan_norm[-1:]], axis=0)
                        cands[1] = torch.from_numpy(shifted).to(self.device)
                    cands = torch.clamp(cands, -2.5, 2.5)
                    z_final, z_prev = self._rollout_batch(z_hist, act_t, cands)
                    d_term = self._terminal_cost(z_final, z_goal.unsqueeze(0))
                    act_smooth = ((cands[:, 1:, :] - cands[:, :-1, :]) ** 2).mean(dim=(1, 2))
                    costs = d_term + 0.08 * act_smooth
                    elite_idx = torch.topk(costs, k=self.cem_elites, largest=False).indices
                    elites = cands[elite_idx]
                    top_cost = float(costs[elite_idx[0]].item())
                    if top_cost < best_cost:
                        best_cost = top_cost
                        best_seq = elites[0].clone()
                    mean = elites.mean(dim=0)
                    std = elites.std(dim=0).clamp(min=0.15, max=1.5)
                plan_np = best_seq.detach().cpu().numpy()
                self.prev_plan_norm = plan_np
                best_norm = plan_np[0]

        synchronize_device(self.device)
        solve_ms = (time.perf_counter() - t0) * 1000.0
        return self.stats.denormalize(best_norm), solve_ms, cur_d, coast_d, False

    def smooth_raw_action(self, raw_4d: np.ndarray, bounds: ArenaBounds) -> np.ndarray:
        a = clip_raw_action(raw_4d, bounds).copy()
        a[2] = float(self.yaw_ema * a[2] + (1.0 - self.yaw_ema) * self.prev_dyaw)
        self.prev_dyaw = a[2]
        return clip_raw_action(a, bounds)


async def visual_search_360(
    client,
    model: torch.nn.Module,
    geodesic_head: GeodesicDistanceHead,
    z_goal: torch.Tensor,
    arena: ArenaBounds,
    device: str,
    video_frames: Optional[List[np.ndarray]] = None,
    goal_rgb: Optional[np.ndarray] = None,
    d_trace: Optional[List[float]] = None,
    title: str = "VISUAL SEARCH (D_theta)",
    step_counter: Optional[List[int]] = None,
) -> Any:
    """Pure-visual 360-degree scan scoring 8 discrete headings via `D_theta` (zero GPS)."""
    cur = await client.capture()
    best_off, best_score = 0.0, float("inf")
    for k in range(8):
        if k > 0:
            for _ in range(4):
                cur = await client.step([0.0, 0.0, 11.25, 0.0], arena)
                if step_counter is not None:
                    step_counter[0] += 1
                if video_frames is not None and goal_rgb is not None:
                    video_frames.append(
                        render_hud_frame(
                            cur.frame_rgb,
                            title=title,
                            step_idx=step_counter[0] if step_counter else 0,
                            action_raw=np.array([0.0, 0.0, 11.25, 0.0]),
                            surprise_history=d_trace or [15.0],
                            goal_rgb=goal_rgb,
                            latent_dist=(d_trace[-1] if d_trace else 15.0),
                            event_banner="VISUAL SEARCH",
                        )
                    )
        with torch.inference_mode():
            z = model.encode(
                {"pixels": torch.from_numpy(preprocess_pixels_uint8(cur.frame_rgb)).unsqueeze(0).unsqueeze(0).to(device)}
            )["emb"][0, 0]
            dk = float(geodesic_head(z.unsqueeze(0), z_goal.unsqueeze(0)).item())
            score = dk
        if d_trace is not None:
            d_trace.append(dk)
        if score < best_score:
            best_score = score
            best_off = k * 45.0
    # Complete full 360 back to 0 deg, then rotate smoothly to best_off
    for _ in range(4):
        cur = await client.step([0.0, 0.0, 11.25, 0.0], arena)
        if step_counter is not None:
            step_counter[0] += 1
    turn = wrap_angle_deg(best_off)
    n_t = max(1, int(round(abs(turn) / 10.0)))
    for _ in range(n_t):
        cur = await client.step([0.0, 0.0, turn / n_t, 0.0], arena)
        if step_counter is not None:
            step_counter[0] += 1
        if video_frames is not None and goal_rgb is not None:
            video_frames.append(
                render_hud_frame(
                    cur.frame_rgb,
                    title=title,
                    step_idx=step_counter[0] if step_counter else 0,
                    action_raw=np.array([0.0, 0.0, turn / n_t, 0.0]),
                    surprise_history=d_trace or [15.0],
                    goal_rgb=goal_rgb,
                    latent_dist=(d_trace[-1] if d_trace else 15.0),
                    event_banner="LOCKING HEADING",
                )
            )
    return cur


async def run_v2_navigation_trial(
    client,
    model: torch.nn.Module,
    stats: ActionStats,
    geodesic_head: Optional[GeodesicDistanceHead],
    brake_cfg: Dict[str, float],
    device: str,
    layout: DynamicLayout,
    spawn_pose: Tuple[float, float, float, float, float],
    mode: str = "policy_brake",
    policy_head: Optional[LatentPolicyHead] = None,
    policy_metrics: Optional[Dict[str, Any]] = None,
    max_macro_steps: int = 85,
    seed: int = 3072,
    use_mock: bool = False,
    record_mp4: Optional[Path] = None,
    title_prefix: str = "SADL v2",
    enable_visual_search: bool = True,
) -> Dict[str, Any]:
    """Execute one zero-GPS navigation trial on a held-out dynamic obstacle + moving-tower layout."""
    arena = ArenaBounds(x_min=-10.8, x_max=10.8, z_min=-10.8, z_max=10.8, y_ground=-60.0)
    rng = np.random.default_rng(seed)
    frameskip = int(stats.frameskip)
    history_size = 3

    if use_mock:
        client.landmarks = [
            (layout.tower_center[0], layout.tower_center[1], 1.6, (240, 200, 35)),
            *[(px + 1.0, pz + 1.0, 1.5, (45, 25, 60)) for px, pz in layout.pillars],
        ]
    else:
        for cmd in build_layout_commands(layout):
            await client.command(cmd)
            await asyncio.sleep(0.035)
        await asyncio.sleep(0.12)

    gx, gy, gz, gyaw, gpitch = layout.canonical_goal_pose
    await client.teleport(gx, gy, gz, gyaw, gpitch)
    if not use_mock:
        await asyncio.sleep(0.10)
    goal_rgb = (await client.capture()).frame_rgb.copy()
    goal_tensor = torch.from_numpy(preprocess_pixels_uint8(goal_rgb)).unsqueeze(0).unsqueeze(0).to(device)
    with torch.inference_mode():
        g_enc = model.encode({"pixels": goal_tensor})
        z_goal = g_enc["emb"][0, 0]
        h_goal = g_enc["h_cls"][0, 0]

    sx, sy, sz, syaw, spitch = spawn_pose
    await client.teleport(sx, sy, sz, syaw, spitch)
    if not use_mock:
        await asyncio.sleep(0.10)
    cur = await client.capture()
    for _ in range(2):
        cur = await client.step([0.0, 0.0, 0.0, 0.0], arena)

    planner = V2LatentPlanner(
        model, stats, geodesic_head, brake_cfg, device=device,
        mode=mode, policy_head=policy_head, policy_metrics=policy_metrics,
    )
    zero_norm = stats.normalized_zero_pad()
    frame_hist: Deque[np.ndarray] = deque([cur.frame_rgb] * history_size, maxlen=history_size)
    act_hist: Deque[np.ndarray] = deque([zero_norm.copy()] * history_size, maxlen=history_size)

    tcx, tcz = layout.tower_center
    astar = AStarArenaPlanner(layout, inflation=1)
    init_dist = math.hypot(cur.state[0] - gx, cur.state[2] - gz)
    init_geodesic = astar.geodesic_distance((float(cur.state[0]), float(cur.state[2])), (gx, gz))

    search_triggered = False
    video_frames: List[np.ndarray] = []
    d_trace: List[float] = []
    step_counter = [0]

    if enable_visual_search and geodesic_head is not None and mode in ("policy_brake", "policy_no_brake"):
        with torch.inference_mode():
            z0 = model.encode(
                {"pixels": torch.from_numpy(preprocess_pixels_uint8(cur.frame_rgb)).unsqueeze(0).unsqueeze(0).to(device)}
            )["emb"][0, 0]
            d0 = float(geodesic_head(z0.unsqueeze(0), z_goal.unsqueeze(0)).item())
        if d0 > 22.0:
            search_triggered = True
            cur = await visual_search_360(
                client, model, geodesic_head, z_goal, arena, device,
                video_frames=video_frames if record_mp4 is not None else None,
                goal_rgb=goal_rgb, d_trace=d_trace,
                title=f"{title_prefix} | VISUAL SEARCH", step_counter=step_counter,
            )
            for _ in range(history_size):
                frame_hist.append(cur.frame_rgb)
                act_hist.append(zero_norm.copy())

    min_dist = init_dist
    min_tower_dist = math.hypot(cur.state[0] - tcx, cur.state[2] - tcz)
    brake_streak = 0
    unstuck_triggers = 0
    recent_d: Deque[float] = deque(maxlen=15)
    solve_times: List[float] = []
    stopped_early = False

    for mstep in range(max_macro_steps):
        px_seq = np.stack(list(frame_hist), axis=0)
        px_t = torch.from_numpy(preprocess_pixels_uint8(px_seq)).unsqueeze(0).to(device)
        act_t = torch.from_numpy(np.stack(list(act_hist), axis=0)).unsqueeze(0).to(device)

        raw_grouped, solve_ms, cur_d, aux_score, braked = planner.plan_next_macro_action(
            px_t, act_t, goal_tensor, z_goal, rng=rng, h_goal=h_goal, mstep=mstep,
        )
        solve_times.append(solve_ms)
        recent_d.append(cur_d)
        d_trace.append(cur_d)

        # If stalled far from tower in policy mode, run pure-visual D_theta re-orientation search (max 2x)
        if (
            enable_visual_search
            and geodesic_head is not None
            and mode in ("policy_brake", "policy_no_brake")
            and not braked
            and len(recent_d) == 15
            and (recent_d[0] - recent_d[-1]) < 0.8
            and cur_d > 8.0
            and unstuck_triggers < 2
        ):
            unstuck_triggers += 1
            cur = await visual_search_360(
                client, model, geodesic_head, z_goal, arena, device,
                video_frames=video_frames if record_mp4 is not None else None,
                goal_rgb=goal_rgb, d_trace=d_trace,
                title=f"{title_prefix} | RE-ORIENT SEARCH", step_counter=step_counter,
            )
            for _ in range(history_size):
                frame_hist.append(cur.frame_rgb)
                act_hist.append(zero_norm.copy())
            recent_d.clear()
            continue

        brake_streak = (brake_streak + 1) if braked else 0

        raw_2x4 = raw_grouped.reshape(frameskip, ACTION_DIM_RAW)
        exec_raw = []
        for sub in range(frameskip):
            a_cmd = np.zeros(4, dtype=np.float32) if braked else planner.smooth_raw_action(raw_2x4[sub], arena)
            cur = await client.step(a_cmd, arena)
            exec_raw.append(cur.action_applied)
            step_counter[0] += 1
            if record_mp4 is not None:
                banner = "LATENT BRAKE" if braked else None
                video_frames.append(
                    render_hud_frame(
                        cur.frame_rgb,
                        title=f"{title_prefix} | {mode} ({solve_ms:.0f}ms)",
                        step_idx=step_counter[0],
                        action_raw=a_cmd,
                        surprise_history=d_trace,
                        goal_rgb=goal_rgb,
                        latent_dist=cur_d,
                        event_banner=banner,
                    )
                )

        frame_hist.append(cur.frame_rgb)
        act_hist.append(stats.normalize(np.concatenate(exec_raw, axis=0)).astype(np.float32))

        d_goal = math.hypot(cur.state[0] - gx, cur.state[2] - gz)
        d_tower = math.hypot(cur.state[0] - tcx, cur.state[2] - tcz)
        min_dist = min(min_dist, d_goal)
        min_tower_dist = min(min_tower_dist, d_tower)

        if brake_streak >= 2 and mode not in ("policy_no_brake", "intact_cem_no_brake"):
            stopped_early = True
            for _ in range(10):
                cur = await client.step([0.0, 0.0, 0.0, 0.0], arena)
                step_counter[0] += 1
                if record_mp4 is not None:
                    video_frames.append(
                        render_hud_frame(
                            cur.frame_rgb,
                            title=f"{title_prefix} | ARRIVED (ZERO GPS)",
                            step_idx=step_counter[0],
                            action_raw=np.zeros(4),
                            surprise_history=d_trace,
                            goal_rgb=goal_rgb,
                            latent_dist=cur_d,
                            event_banner="ARRIVED",
                        )
                    )
            break

    final_dist = math.hypot(cur.state[0] - gx, cur.state[2] - gz)
    final_tower_dist = math.hypot(cur.state[0] - tcx, cur.state[2] - tcz)
    des_yaw = minecraft_yaw_toward(float(cur.state[0]), float(cur.state[2]), tcx, tcz)
    final_yaw_err = abs(wrap_angle_deg(des_yaw - float(cur.state[3])))

    reached_success = bool(min_tower_dist <= 4.5)
    final_success = bool(final_tower_dist <= 4.5)
    overshot = bool(reached_success and (final_tower_dist - min_tower_dist) > 1.2)

    if record_mp4 is not None and video_frames:
        record_mp4.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(record_mp4, video_frames, fps=20, macro_block_size=1)

    return {
        "layout_id": layout.layout_id,
        "mode": mode,
        "num_pillars": len(layout.pillars),
        "lighting_tick": layout.lighting_tick,
        "pillar_between_start_and_goal": bool(astar.line_hits_pillar((sx, sz), (tcx, tcz))),
        "initial_dist_blocks": round(init_dist, 3),
        "initial_geodesic_blocks": round(init_geodesic, 3),
        "min_dist_blocks": round(min_dist, 3),
        "final_dist_blocks": round(final_dist, 3),
        "min_tower_dist_blocks": round(min_tower_dist, 3),
        "final_tower_dist_blocks": round(final_tower_dist, 3),
        "final_yaw_err_deg": round(final_yaw_err, 2),
        "reached_within_4_5_tower": reached_success,
        "final_within_4_5_tower": final_success,
        "overshot": overshot,
        "stopped_early_by_brake": stopped_early,
        "search_triggered": search_triggered,
        "unstuck_triggers": unstuck_triggers,
        "steps_executed": step_counter[0],
        "median_solve_ms": round(float(np.median(solve_times)), 2) if solve_times else 0.0,
    }
