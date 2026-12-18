"""Exact data & normalization contract aligned with `zju3dv/SADL` (`boundary_aware_raw_zero_left_pad_v1`)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np

ACTION_DIM_RAW: int = 4
ACTION_NAMES: Tuple[str, ...] = ("forward", "strafe", "dyaw", "dpitch")
STATE_NAMES: Tuple[str, ...] = ("x", "y", "z", "yaw", "pitch")

# Standard ImageNet normalization matching `stable_worldmodel` ViT preprocessing
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


@dataclass
class ArenaBounds:
    """Safe spatial bounds inside the curated 3D Minecraft Arena."""

    x_min: float = -8.5
    x_max: float = 8.5
    z_min: float = -6.5
    z_max: float = 8.5
    y_ground: float = -60.0
    max_dyaw_deg: float = 12.0
    max_dpitch_deg: float = 4.0

    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ActionStats:
    """Exact z-score statistics matching `zju3dv/SADL` `action_stats.json`.

    When `frameskip > 1`, `SADL` concatenates `frameskip` consecutive raw 4D
    actions into a single `(frameskip * 4,)` action vector. Both `mean` and
    `std` here are stored in that exact concatenated space (length `action_dim`).
    """

    mean: np.ndarray  # (action_dim,) float32
    std: np.ndarray  # (action_dim,) float32
    frameskip: int = 2
    raw_action_dim: int = ACTION_DIM_RAW
    contract: str = "boundary_aware_raw_zero_left_pad_v1"

    @property
    def action_dim(self) -> int:
        return int(self.frameskip * self.raw_action_dim)

    def normalize(self, raw_action: np.ndarray) -> np.ndarray:
        """Z-score normalize raw action(s) with safe std clamp."""
        arr = np.asarray(raw_action, dtype=np.float32)
        safe_std = np.where(self.std < 1e-6, 1.0, self.std)
        return (arr - self.mean) / safe_std

    def denormalize(self, norm_action: np.ndarray) -> np.ndarray:
        """Inverse z-score from model output space back to raw continuous Minecraft actions."""
        arr = np.asarray(norm_action, dtype=np.float32)
        safe_std = np.where(self.std < 1e-6, 1.0, self.std)
        return arr * safe_std + self.mean

    def normalized_zero_pad(self) -> np.ndarray:
        """Exact `boundary_aware_raw_zero_left_pad_v1`: raw zeros then z-score!"""
        return self.normalize(np.zeros((self.action_dim,), dtype=np.float32))

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mean": [float(x) for x in self.mean.tolist()],
            "std": [float(x) for x in self.std.tolist()],
            "frameskip": int(self.frameskip),
            "raw_action_dim": int(self.raw_action_dim),
            "action_dim": int(self.action_dim),
            "contract": self.contract,
        }
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "ActionStats":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            mean=np.asarray(payload["mean"], dtype=np.float32),
            std=np.asarray(payload["std"], dtype=np.float32),
            frameskip=int(payload["frameskip"]),
            raw_action_dim=int(payload.get("raw_action_dim", ACTION_DIM_RAW)),
            contract=str(payload.get("contract", "boundary_aware_raw_zero_left_pad_v1")),
        )


def compute_action_stats_from_raw(raw_actions: np.ndarray, frameskip: int = 2) -> ActionStats:
    """Compute concatenated action mean/std matching `zju3dv/SADL`'s `get_column_stats`."""
    arr = np.asarray(raw_actions, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != ACTION_DIM_RAW:
        raise ValueError(f"Expected raw_actions shape (N, {ACTION_DIM_RAW}), got {arr.shape}")
    raw_mean = arr.mean(axis=0)
    raw_std = arr.std(axis=0, ddof=1 if arr.shape[0] > 1 else 0)
    raw_std = np.where(raw_std < 1e-6, 1.0, raw_std)
    mean = np.tile(raw_mean, frameskip).astype(np.float32)
    std = np.tile(raw_std, frameskip).astype(np.float32)
    return ActionStats(mean=mean, std=std, frameskip=frameskip, raw_action_dim=ACTION_DIM_RAW)


def preprocess_pixels_uint8(frames_hwc: np.ndarray) -> np.ndarray:
    """Convert uint8 (..., H, W, 3) RGB frames to ImageNet-normalized float32 (..., 3, H, W)."""
    arr = np.asarray(frames_hwc, dtype=np.float32) / 255.0
    if arr.ndim == 3:
        chw = np.transpose(arr, (2, 0, 1))
        return (chw - IMAGENET_MEAN) / IMAGENET_STD
    if arr.ndim == 4:
        nchw = np.transpose(arr, (0, 3, 1, 2))
        return (nchw - IMAGENET_MEAN[None, ...]) / IMAGENET_STD[None, ...]
    raise ValueError(f"Expected 3D or 4D HWC array, got shape {arr.shape}")


def clip_raw_action(action: Sequence[float], bounds: ArenaBounds | None = None) -> np.ndarray:
    """Clamp continuous 4D action to safe Minecraft ranges."""
    b = bounds or ArenaBounds()
    a = np.asarray(action, dtype=np.float32).reshape(ACTION_DIM_RAW)
    return np.array(
        [
            float(np.clip(a[0], -1.0, 1.0)),
            float(np.clip(a[1], -1.0, 1.0)),
            float(np.clip(a[2], -b.max_dyaw_deg, b.max_dyaw_deg)),
            float(np.clip(a[3], -b.max_dpitch_deg, b.max_dpitch_deg)),
        ],
        dtype=np.float32,
    )
