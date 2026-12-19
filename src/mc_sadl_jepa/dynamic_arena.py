"""Dynamic 3D Minecraft v2 Arena: randomized obsidian obstacle pillars, moving Gold Tower,
discrete lighting levels, and privileged A* grid planner (used ONLY for dataset collection
and offline geodesic ground-truth evaluation — NEVER exposed to the world model at inference).
"""

from __future__ import annotations

import heapq
import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .protocol import ArenaBounds, clip_raw_action

LIGHTING_LEVELS: Tuple[int, ...] = (1000, 6000, 12000)  # morning, noon, sunset
ARENA_MIN: int = -12
ARENA_MAX: int = 12
Y_GROUND: int = -60


@dataclass
class DynamicLayout:
    """Single clean episode layout inside the 30x30 dynamic Minecraft arena."""

    layout_id: int
    tower_xz: Tuple[int, int]          # south-west corner (tx, tz) of 2x2 Gold Tower
    pillars: List[Tuple[int, int]]     # list of 1..3 south-west corners (px, pz) of 2x2 obsidian pillars
    lighting_tick: int                 # 1000 | 6000 | 12000
    canonical_goal_pose: Tuple[float, float, float, float, float]  # (x, y, z, yaw, pitch) facing tower

    @property
    def tower_center(self) -> Tuple[float, float]:
        return (float(self.tower_xz[0]) + 1.0, float(self.tower_xz[1]) + 1.0)

    def to_dict(self) -> Dict[str, object]:
        d = asdict(self)
        d["tower_center"] = list(self.tower_center)
        return d


def minecraft_yaw_toward(src_x: float, src_z: float, dst_x: float, dst_z: float) -> float:
    """Exact Minecraft Java yaw (degrees, 0=+Z, -90=+X, 180=-Z, +90=-X) from src to dst."""
    dx = dst_x - src_x
    dz = dst_z - src_z
    # In Minecraft: forward unit vector is (-sin(yaw), +cos(yaw))
    return float(math.degrees(math.atan2(-dx, dz)))


def wrap_angle_deg(angle: float) -> float:
    return float((angle + 180.0) % 360.0 - 180.0)


def _blocks_footprint_2x2(corner: Tuple[int, int]) -> List[Tuple[int, int]]:
    cx, cz = corner
    return [(cx, cz), (cx + 1, cz), (cx, cz + 1), (cx + 1, cz + 1)]


def _center_dist(a: Tuple[int, int], b: Tuple[int, int]) -> float:
    return math.hypot((a[0] + 1.0) - (b[0] + 1.0), (a[1] + 1.0) - (b[1] + 1.0))


class AStarArenaPlanner:
    """1-block grid A* shortest-path planner over the dynamic arena.

    Used strictly for:
      1. Privileged noisy obstacle-avoidance demonstrations during dataset capture.
      2. Ground-truth geodesic path lengths when evaluating `D_theta(z_a, z_b)` Spearman rho.
    NEVER used by the JEPA controller at inference.
    """

    def __init__(self, layout: DynamicLayout, inflation: int = 1) -> None:
        self.layout = layout
        self.lo = ARENA_MIN + 1  # -11
        self.hi = ARENA_MAX - 1  # +11
        self.blocked: set[Tuple[int, int]] = set()
        for pillar in layout.pillars:
            for bx, bz in _blocks_footprint_2x2(pillar):
                for dx in range(-inflation, inflation + 1):
                    for dz in range(-inflation, inflation + 1):
                        self.blocked.add((bx + dx, bz + dz))
        # Also mark the solid 2x2 Gold Tower footprint itself (no inflation so we can approach close)
        for bx, bz in _blocks_footprint_2x2(layout.tower_xz):
            self.blocked.add((bx, bz))

    def is_free(self, gx: int, gz: int) -> bool:
        return (self.lo <= gx <= self.hi) and (self.lo <= gz <= self.hi) and ((gx, gz) not in self.blocked)

    def nearest_free(self, x: float, z: float) -> Tuple[int, int]:
        gx = int(np.clip(round(x), self.lo, self.hi))
        gz = int(np.clip(round(z), self.lo, self.hi))
        if self.is_free(gx, gz):
            return (gx, gz)
        best = None
        best_d = 1e9
        for r in range(1, 6):
            for dx in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    cand = (gx + dx, gz + dz)
                    if self.is_free(*cand):
                        d = math.hypot(cand[0] - x, cand[1] - z)
                        if d < best_d:
                            best_d = d
                            best = cand
            if best is not None:
                return best
        return (0, 0)

    def plan_path(self, start_xz: Tuple[float, float], goal_xz: Tuple[float, float]) -> List[Tuple[int, int]]:
        """8-connected A* shortest path in integer grid cells."""
        start = self.nearest_free(start_xz[0], start_xz[1])
        goal = self.nearest_free(goal_xz[0], goal_xz[1])
        if start == goal:
            return [start]

        neighbors = [
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
        ]
        open_heap: List[Tuple[float, float, Tuple[int, int]]] = [(0.0, 0.0, start)]
        g_score: Dict[Tuple[int, int], float] = {start: 0.0}
        came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}
        closed: set[Tuple[int, int]] = set()

        while open_heap:
            _, cur_g, cur = heapq.heappop(open_heap)
            if cur in closed:
                continue
            if cur == goal:
                path = [cur]
                while cur in came_from:
                    cur = came_from[cur]
                    path.append(cur)
                path.reverse()
                return path
            closed.add(cur)
            cx, cz = cur
            for dx, dz, step_cost in neighbors:
                nx, nz = cx + dx, cz + dz
                if not self.is_free(nx, nz):
                    continue
                # Prevent diagonal corner-cutting through a blocked cell
                if dx != 0 and dz != 0 and (not self.is_free(cx + dx, cz) or not self.is_free(cx, cz + dz)):
                    continue
                ng = cur_g + step_cost
                nxt = (nx, nz)
                if ng < g_score.get(nxt, 1e9):
                    g_score[nxt] = ng
                    came_from[nxt] = cur
                    h = math.hypot(goal[0] - nx, goal[1] - nz)
                    heapq.heappush(open_heap, (ng + h, ng, nxt))
        return []

    def geodesic_distance(self, start_xz: Tuple[float, float], goal_xz: Tuple[float, float]) -> float:
        """Exact A* path length in blocks (inf if unreachable)."""
        path = self.plan_path(start_xz, goal_xz)
        if not path:
            return float("inf")
        if len(path) == 1:
            return 0.0
        total = 0.0
        for (x0, z0), (x1, z1) in zip(path[:-1], path[1:]):
            total += math.hypot(x1 - x0, z1 - z0)
        return float(total)

    def line_hits_pillar(self, start_xz: Tuple[float, float], goal_xz: Tuple[float, float], samples: int = 32) -> bool:
        """True if the straight Euclidean segment intersects any obsidian pillar."""
        sx, sz = start_xz
        gx, gz = goal_xz
        for i in range(1, samples):
            t = i / float(samples)
            x = sx + t * (gx - sx)
            z = sz + t * (gz - sz)
            for px, pz in self.layout.pillars:
                if (px - 0.35) <= x <= (px + 2.35) and (pz - 0.35) <= z <= (pz + 2.35):
                    return True
        return False

    def next_noisy_action(
        self,
        state: np.ndarray,
        goal_xz: Tuple[float, float],
        rng: np.random.Generator,
        bounds: ArenaBounds,
        yaw_noise_std: float = 1.6,
        fwd_noise_std: float = 0.12,
        stop_dist: float = 1.0,
    ) -> np.ndarray:
        """Compute smooth continuous 4D action tracking the A* path with exploration noise."""
        x, _, z, yaw, pitch = [float(v) for v in state]
        dist_goal = math.hypot(goal_xz[0] - x, goal_xz[1] - z)
        tcx, tcz = self.layout.tower_center

        if dist_goal <= stop_dist:
            # Gently face the Gold Tower and brake smoothly
            des_yaw = minecraft_yaw_toward(x, z, tcx, tcz)
            dyaw = float(np.clip(wrap_angle_deg(des_yaw - yaw) * 0.45 + rng.normal(0.0, 0.5), -10.0, 10.0))
            dpitch = float(np.clip(-pitch * 0.3, -2.0, 2.0))
            return clip_raw_action([0.0, 0.0, dyaw, dpitch], bounds)

        path = self.plan_path((x, z), goal_xz)
        if len(path) >= 3:
            wp_x, wp_z = float(path[2][0]), float(path[2][1])
        elif len(path) >= 2:
            wp_x, wp_z = float(path[1][0]), float(path[1][1])
        else:
            wp_x, wp_z = goal_xz

        des_yaw = minecraft_yaw_toward(x, z, wp_x, wp_z)
        yaw_err = wrap_angle_deg(des_yaw - yaw)
        dyaw = float(np.clip(yaw_err * 0.38 + rng.normal(0.0, yaw_noise_std), -bounds.max_dyaw_deg, bounds.max_dyaw_deg))

        # Slow down on sharp turns or when approaching the terminal standoff pose
        turn_scale = max(0.15, math.cos(math.radians(min(abs(yaw_err), 85.0))))
        prox_scale = min(1.0, max(0.35, dist_goal / 3.0))
        fwd = float(np.clip(0.92 * turn_scale * prox_scale + rng.normal(0.0, fwd_noise_std), 0.0, 1.0))
        strafe = float(np.clip(rng.normal(0.0, 0.08), -0.35, 0.35))
        dpitch = float(np.clip(-pitch * 0.25 + rng.normal(0.0, 0.2), -2.0, 2.0))
        return clip_raw_action([fwd, strafe, dyaw, dpitch], bounds)


def compute_canonical_goal_pose(
    tower_xz: Tuple[int, int],
    pillars: Sequence[Tuple[int, int]],
    standoff: float = 3.4,
) -> Optional[Tuple[float, float, float, float, float]]:
    """Find a clear canonical standoff pose `standoff` blocks facing the Gold Tower center."""
    tcx, tcz = float(tower_xz[0]) + 1.0, float(tower_xz[1]) + 1.0
    # Prefer facing inward from toward arena center so the camera looks cleanly at the tower
    inward_angle = math.atan2(-tcz, -tcx) if (abs(tcx) + abs(tcz) > 0.5) else 0.0
    candidate_angles = [inward_angle + math.radians(deg) for deg in (0, 45, -45, 90, -90, 135, -135, 180)]
    for ang in candidate_angles:
        gx = tcx + standoff * math.cos(ang)
        gz = tcz + standoff * math.sin(ang)
        if not (-10.2 <= gx <= 10.2 and -10.2 <= gz <= 10.2):
            continue
        clear = True
        for px, pz in pillars:
            if math.hypot(gx - (px + 1.0), gz - (pz + 1.0)) < 2.6:
                clear = False
                break
        if clear:
            yaw = minecraft_yaw_toward(gx, gz, tcx, tcz)
            return (round(gx, 2), float(Y_GROUND), round(gz, 2), round(yaw, 2), 0.0)
    return None


def sample_dynamic_layout(
    layout_id: int,
    rng: np.random.Generator,
    num_pillars: Optional[int] = None,
    lighting_tick: Optional[int] = None,
    forbidden_towers: Optional[Sequence[Tuple[int, int]]] = None,
    min_forbidden_dist: float = 0.0,
) -> DynamicLayout:
    """Sample a valid dynamic layout (1..3 obsidian pillars + stratified Gold Tower + lighting)."""
    n_pil = int(num_pillars) if num_pillars is not None else int(rng.integers(1, 4))
    light = int(lighting_tick) if lighting_tick is not None else int(LIGHTING_LEVELS[int(rng.integers(0, len(LIGHTING_LEVELS)))])

    for _attempt in range(500):
        # Stratified tower placement covering edges, corners, and interior
        tx = int(rng.integers(-9, 8))  # 2x2 spans [tx, tx+1] inside [-9, 8]
        tz = int(rng.integers(-9, 8))
        tower = (tx, tz)
        if forbidden_towers and min_forbidden_dist > 0.0:
            if any(_center_dist(tower, ft) < min_forbidden_dist for ft in forbidden_towers):
                continue

        pillars: List[Tuple[int, int]] = []
        ok_pillars = True
        for _ in range(n_pil):
            placed = False
            for _p_try in range(80):
                px = int(rng.integers(-7, 6))
                pz = int(rng.integers(-7, 6))
                cand = (px, pz)
                if _center_dist(cand, tower) < 4.5:
                    continue
                if any(_center_dist(cand, other) < 4.5 for other in pillars):
                    continue
                pillars.append(cand)
                placed = True
                break
            if not placed:
                ok_pillars = False
                break
        if not ok_pillars:
            continue

        goal_pose = compute_canonical_goal_pose(tower, pillars, standoff=3.4)
        if goal_pose is None:
            continue

        return DynamicLayout(
            layout_id=layout_id,
            tower_xz=tower,
            pillars=pillars,
            lighting_tick=light,
            canonical_goal_pose=goal_pose,
        )

    raise RuntimeError(f"Failed to sample valid DynamicLayout after 500 attempts (layout_id={layout_id})")


def sample_valid_spawn(
    layout: DynamicLayout,
    rng: np.random.Generator,
    min_goal_dist: float = 7.0,
    prefer_pillar_between: bool = False,
    in_fov_prob: float = 0.75,
) -> Tuple[float, float, float, float, float]:
    """Sample a collision-free spawn pose with guaranteed A* path to `canonical_goal_pose`."""
    planner = AStarArenaPlanner(layout, inflation=1)
    gx, _, gz, _, _ = layout.canonical_goal_pose
    tcx, tcz = layout.tower_center

    best_fallback = None
    for _ in range(250):
        sx = float(rng.uniform(-9.5, 9.5))
        sz = float(rng.uniform(-9.5, 9.5))
        if not planner.is_free(int(round(sx)), int(round(sz))):
            continue
        if math.hypot(sx - tcx, sz - tcz) < min_goal_dist:
            continue
        if any(math.hypot(sx - (px + 1.0), sz - (pz + 1.0)) < 2.6 for px, pz in layout.pillars):
            continue
        gdist = planner.geodesic_distance((sx, sz), (gx, gz))
        if not math.isfinite(gdist):
            continue

        toward_yaw = minecraft_yaw_toward(sx, sz, tcx, tcz)
        if rng.random() < in_fov_prob:
            yaw = wrap_angle_deg(toward_yaw + float(rng.uniform(-45.0, 45.0)))
        else:
            yaw = float(rng.uniform(-180.0, 180.0))
        pose = (round(sx, 2), float(Y_GROUND), round(sz, 2), round(yaw, 2), 0.0)
        if best_fallback is None:
            best_fallback = pose
        if (not prefer_pillar_between) or planner.line_hits_pillar((sx, sz), (tcx, tcz)):
            return pose

    if best_fallback is not None:
        return best_fallback
    return (0.0, float(Y_GROUND), 0.0, 0.0, 0.0)


def build_shell_commands() -> List[str]:
    """One-time outer shell setup for the 30x30 dynamic arena (distinct directional walls)."""
    return [
        "gamerule doDaylightCycle false",
        "gamerule doWeatherCycle false",
        "gamerule doMobSpawning false",
        "weather clear",
        "fill -14 -61 -14 14 -61 14 smooth_stone",
        "fill -13 -60 -13 13 -45 13 air",
        # North (-Z): red nether bricks; South (+Z): blue concrete; East (+X): sandstone; West (-X): dark oak
        "fill -13 -60 -13 13 -54 -13 red_nether_bricks",
        "fill -13 -60 13 13 -54 13 blue_concrete",
        "fill 13 -60 -13 13 -54 13 smooth_sandstone",
        "fill -13 -60 -13 -13 -54 13 dark_oak_planks",
    ]


def build_layout_commands(layout: DynamicLayout) -> List[str]:
    """Fast Minecraft `/fill` commands to rebuild pillars, Gold Tower, and lighting (<0.25s)."""
    cmds: List[str] = [
        "fill -12 -60 -12 12 -53 12 air",
        f"time set {layout.lighting_tick}",
    ]
    for px, pz in layout.pillars:
        cmds.append(f"fill {px} -60 {pz} {px + 1} -55 {pz + 1} obsidian")
    tx, tz = layout.tower_xz
    cmds.append(f"fill {tx} -60 {tz} {tx + 1} -58 {tz + 1} gold_block")
    cmds.append(f"fill {tx} -57 {tz} {tx + 1} -57 {tz + 1} glowstone")
    return cmds
