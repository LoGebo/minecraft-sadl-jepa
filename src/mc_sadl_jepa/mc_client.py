"""Async WebSocket client for real Minecraft Java (`mc-jepa-bridge`) + 3D raycasted Mock Arena."""

from __future__ import annotations

import base64
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .protocol import ACTION_DIM_RAW, ArenaBounds, clip_raw_action


@dataclass
class StepResult:
    """Single tick-aligned observation + pose returned by Minecraft or Mock Arena."""

    frame_rgb: np.ndarray  # (H, W, 3) uint8
    state: np.ndarray  # (5,) float32 [x, y, z, yaw, pitch]
    action_applied: np.ndarray  # (4,) float32 [forward, strafe, dyaw, dpitch]
    tick_id: int


class MinecraftBridgeClient:
    """Async WebSocket client connecting to the `mc-jepa-bridge` Fabric Mod (`ws://127.0.0.1:8765`)."""

    def __init__(self, uri: str = "ws://127.0.0.1:8765", img_size: int = 224, timeout: float = 5.0) -> None:
        self.uri = uri
        self.img_size = int(img_size)
        self.timeout = float(timeout)
        self._ws = None

    async def connect(self) -> Dict:
        import websockets

        self._ws = await websockets.connect(self.uri, max_size=16 * 1024 * 1024)
        return await self._rpc({"cmd": "ping"})

    async def close(self) -> None:
        if self._ws is not None:
            try:
                await self._rpc({"cmd": "stop_control"})
            except Exception:
                pass
            await self._ws.close()
            self._ws = None

    async def _rpc(self, payload: Dict) -> Dict:
        import asyncio

        if self._ws is None:
            raise RuntimeError("MinecraftBridgeClient is not connected")
        await self._ws.send(json.dumps(payload))
        raw = await asyncio.wait_for(self._ws.recv(), timeout=self.timeout)
        resp = json.loads(raw)
        if not resp.get("ok", False):
            raise RuntimeError(f"Minecraft mod error: {resp.get('error', resp)}")
        return resp

    def _decode_step(self, resp: Dict) -> StepResult:
        size = int(resp["size"])
        raw_bytes = base64.b64decode(resp["frame_rgb_b64"])
        frame = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(size, size, 3).copy()
        state = np.asarray(resp["state"], dtype=np.float32)
        act = np.asarray(resp["action_applied"], dtype=np.float32)
        return StepResult(
            frame_rgb=frame,
            state=state,
            action_applied=act,
            tick_id=int(resp["tick_id"]),
        )

    async def capture(self) -> StepResult:
        resp = await self._rpc({"cmd": "capture", "size": self.img_size})
        return self._decode_step(resp)

    async def step(self, action: Sequence[float], bounds: Optional[ArenaBounds] = None) -> StepResult:
        a = clip_raw_action(action, bounds)
        resp = await self._rpc(
            {"cmd": "step", "action": [float(x) for x in a], "size": self.img_size}
        )
        return self._decode_step(resp)

    async def command(self, raw_cmd: str) -> Dict:
        return await self._rpc({"cmd": "chat_command", "command": raw_cmd})

    async def teleport(self, x: float, y: float, z: float, yaw: float, pitch: float = 0.0) -> None:
        await self.command(f"tp @p {x:.2f} {y:.2f} {z:.2f} {yaw:.2f} {pitch:.2f}")


class MockMinecraftArenaClient:
    """Fast local 3D-raycasted mock Minecraft Arena with the EXACT same async interface.

    Lets you verify data collection, HDF5 schema, surprise calibration, and live
    control loop end-to-end on macOS before launching Minecraft Java!
    """

    def __init__(self, img_size: int = 224, bounds: Optional[ArenaBounds] = None) -> None:
        self.img_size = int(img_size)
        self.bounds = bounds or ArenaBounds()
        self.x = 0.0
        self.y = self.bounds.y_ground
        self.z = 0.0
        self.yaw = 0.0
        self.pitch = 0.0
        self.tick_id = 0
        # Distinct colored 3D landmarks (x, z, radius, RGB) matching the Minecraft arena
        self.landmarks: List[Tuple[float, float, float, Tuple[int, int, int]]] = [
            (0.0, 10.0, 2.0, (148, 45, 226)),   # Nether portal (purple)
            (9.0, 0.0, 1.8, (235, 195, 35)),    # Gold tower (gold)
            (-9.0, 0.0, 1.8, (40, 165, 65)),    # Giant oak tree (green)
            (0.0, -9.0, 1.8, (185, 105, 45)),   # Wooden house / chest (brown)
            (7.0, 7.0, 1.4, (45, 195, 220)),    # Diamond pillar (cyan)
            (-7.0, -7.0, 1.4, (215, 55, 55)),   # Redstone beacon (red)
        ]

    async def connect(self) -> Dict:
        return {"ok": True, "mod": "mock-minecraft-arena", "tick_id": self.tick_id}

    async def close(self) -> None:
        return None

    async def teleport(self, x: float, y: float, z: float, yaw: float, pitch: float = 0.0) -> None:
        self.x = float(np.clip(x, self.bounds.x_min, self.bounds.x_max))
        self.y = float(y)
        self.z = float(np.clip(z, self.bounds.z_min, self.bounds.z_max))
        self.yaw = float(yaw % 360.0)
        self.pitch = float(np.clip(pitch, -60.0, 60.0))

    async def command(self, raw_cmd: str) -> Dict:
        parts = raw_cmd.lstrip("/").split()
        if len(parts) >= 7 and parts[0] == "tp":
            await self.teleport(float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5]), float(parts[6]))
        return {"ok": True, "command": raw_cmd}

    def _render_frame(self) -> np.ndarray:
        """Render a clean 1st-person 3D perspective column-raycast view of the landmarks."""
        h = w = self.img_size
        img = np.empty((h, w, 3), dtype=np.uint8)
        horizon = int(np.clip(h * 0.5 + (self.pitch / 90.0) * h * 0.6, 8, h - 8))
        # Sky & grass floor
        img[:horizon, :, :] = (118, 178, 245)
        img[horizon:, :, :] = (76, 138, 62)

        # Arena boundary walls + colored landmark pillars via vectorized column rays
        fov_rad = math.radians(70.0)
        yaw_rad = math.radians(self.yaw)
        cols = np.arange(w, dtype=np.float32)
        ray_offsets = ((cols / max(1, w - 1)) - 0.5) * fov_rad
        angles = yaw_rad + ray_offsets
        dx = -np.sin(angles)
        dz = np.cos(angles)

        # Distance to outer arena walls
        z_wall_dist = np.full(w, 1e6, dtype=np.float32)
        for wall_x in (self.bounds.x_min - 2.0, self.bounds.x_max + 2.0):
            valid = np.abs(dx) > 1e-4
            t = np.where(valid, (wall_x - self.x) / np.where(valid, dx, 1.0), 1e6)
            t = np.where(t > 0.2, t, 1e6)
            z_wall_dist = np.minimum(z_wall_dist, t)
        for wall_z in (self.bounds.z_min - 2.0, self.bounds.z_max + 2.0):
            valid = np.abs(dz) > 1e-4
            t = np.where(valid, (wall_z - self.z) / np.where(valid, dz, 1.0), 1e6)
            t = np.where(t > 0.2, t, 1e6)
            z_wall_dist = np.minimum(z_wall_dist, t)

        depth_buf = z_wall_dist.copy()
        # Draw subtle stone arena boundary wall
        wall_h = np.clip((h * 1.1) / np.maximum(z_wall_dist, 0.5), 2, h).astype(np.int32)
        for c in range(w):
            wh = int(wall_h[c])
            y0 = max(0, horizon - wh // 2)
            y1 = min(h, horizon + wh // 2)
            shade = int(np.clip(155 - z_wall_dist[c] * 2.5, 70, 155))
            img[y0:y1, c, :] = (shade, shade, shade + 6)

        # Draw each 3D landmark pillar with depth occlusion
        for lx, lz, rad, col in self.landmarks:
            rel_x = lx - self.x
            rel_z = lz - self.z
            proj = rel_x * dx + rel_z * dz
            perp2 = (rel_x * rel_x + rel_z * rel_z) - proj * proj
            hit = (proj > 0.35) & (perp2 < rad * rad)
            if not hit.any():
                continue
            hit_dist = np.where(hit, proj - np.sqrt(np.maximum(0.0, rad * rad - perp2)), 1e6)
            vis = hit & (hit_dist < depth_buf)
            if not vis.any():
                continue
            depth_buf = np.where(vis, hit_dist, depth_buf)
            col_idxs = np.nonzero(vis)[0]
            for c in col_idxs:
                d = float(hit_dist[c])
                ph = int(np.clip((h * 2.4) / max(d, 0.5), 4, h))
                y0 = max(0, horizon - int(ph * 0.65))
                y1 = min(h, horizon + int(ph * 0.35))
                att = max(0.35, min(1.0, 1.0 - d / 32.0))
                img[y0:y1, c, 0] = int(col[0] * att)
                img[y0:y1, c, 1] = int(col[1] * att)
                img[y0:y1, c, 2] = int(col[2] * att)

        return img

    async def capture(self) -> StepResult:
        return StepResult(
            frame_rgb=self._render_frame(),
            state=np.array([self.x, self.y, self.z, self.yaw, self.pitch], dtype=np.float32),
            action_applied=np.zeros((ACTION_DIM_RAW,), dtype=np.float32),
            tick_id=self.tick_id,
        )

    async def step(self, action: Sequence[float], bounds: Optional[ArenaBounds] = None) -> StepResult:
        a = clip_raw_action(action, bounds or self.bounds)
        self.tick_id += 1
        self.yaw = (self.yaw + float(a[2])) % 360.0
        self.pitch = float(np.clip(self.pitch + float(a[3]), -45.0, 45.0))

        yaw_rad = math.radians(self.yaw)
        speed = 0.22  # ~4.4 blocks/sec at 20 TPS (exact Minecraft walking speed!)
        fwd_x, fwd_z = -math.sin(yaw_rad), math.cos(yaw_rad)
        left_x, left_z = math.cos(yaw_rad), math.sin(yaw_rad)

        nx = self.x + speed * (float(a[0]) * fwd_x + float(a[1]) * left_x)
        nz = self.z + speed * (float(a[0]) * fwd_z + float(a[1]) * left_z)
        self.x = float(np.clip(nx, self.bounds.x_min, self.bounds.x_max))
        self.z = float(np.clip(nz, self.bounds.z_min, self.bounds.z_max))

        return StepResult(
            frame_rgb=self._render_frame(),
            state=np.array([self.x, self.y, self.z, self.yaw, self.pitch], dtype=np.float32),
            action_applied=a,
            tick_id=self.tick_id,
        )
