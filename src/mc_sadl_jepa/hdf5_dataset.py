"""Exact `stable_worldmodel` & `zju3dv/SADL` HDF5 writer, validator, and windowed dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np

from .protocol import (
    ACTION_DIM_RAW,
    ActionStats,
    compute_action_stats_from_raw,
    preprocess_pixels_uint8,
)


class MinecraftHDF5Writer:
    """Append-friendly HDF5 writer matching `stable_worldmodel.data.formats.hdf5.HDF5Dataset`.

    Exact top-level datasets written:
      - `ep_len`:    (E,) int64
      - `ep_offset`: (E,) int64
      - `pixels`:    (N, img_size, img_size, 3) uint8  [chunked 100 frames for StridedPixelHDF5Dataset]
      - `action`:    (N, 4) float32  [raw per-tick continuous [forward, strafe, dyaw, dpitch]]
      - `state`:     (N, 5) float32  [ground-truth [x, y, z, yaw, pitch] for probing/eval only]
      - `tick_id`:   (N,) int64      [exact client tick alignment audit]
    """

    def __init__(
        self,
        path: str | Path,
        img_size: int = 224,
        compression: str = "lzf",
        resume: bool = False,
        flush_per_episode: bool = True,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.img_size = int(img_size)
        self.compression = compression
        self.flush_per_episode = bool(flush_per_episode)
        self._ep_lengths: List[int] = []
        self._total_frames: int = 0
        self._f: Optional[h5py.File] = None

        if resume and self.path.exists():
            with h5py.File(self.path, "r") as f:
                if "ep_len" not in f or "pixels" not in f:
                    raise ValueError(
                        f"Cannot resume invalid HDF5 missing required keys ('ep_len', 'pixels'): {self.path}"
                    )
                self._ep_lengths = [int(x) for x in f["ep_len"][:].tolist()]
                self._total_frames = int(f["pixels"].shape[0])
                if sum(self._ep_lengths) != self._total_frames:
                    raise ValueError(
                        f"Cannot resume inconsistent HDF5: sum(ep_len)={sum(self._ep_lengths)} vs pixels={self._total_frames}"
                    )
            if not self.flush_per_episode:
                self._open_append()
            return

        with h5py.File(self.path, "w") as f:
            f.create_dataset(
                "pixels",
                shape=(0, self.img_size, self.img_size, 3),
                maxshape=(None, self.img_size, self.img_size, 3),
                dtype=np.uint8,
                chunks=(100, self.img_size, self.img_size, 3),
                compression=self.compression,
            )
            f.create_dataset(
                "action",
                shape=(0, ACTION_DIM_RAW),
                maxshape=(None, ACTION_DIM_RAW),
                dtype=np.float32,
                chunks=(1000, ACTION_DIM_RAW),
            )
            f.create_dataset(
                "state",
                shape=(0, 5),
                maxshape=(None, 5),
                dtype=np.float32,
                chunks=(1000, 5),
            )
            f.create_dataset(
                "tick_id",
                shape=(0,),
                maxshape=(None,),
                dtype=np.int64,
                chunks=(1000,),
            )
            f.create_dataset("ep_len", shape=(0,), maxshape=(None,), dtype=np.int64)
            f.create_dataset("ep_offset", shape=(0,), maxshape=(None,), dtype=np.int64)
            f.attrs["img_size"] = self.img_size
            f.attrs["action_contract"] = "raw_continuous_4d_forward_strafe_dyaw_dpitch"

        if not self.flush_per_episode:
            self._open_append()

    @property
    def num_episodes(self) -> int:
        return len(self._ep_lengths)

    @property
    def total_frames(self) -> int:
        return self._total_frames

    def _open_append(self) -> h5py.File:
        if self._f is None or not self._f.id.valid:
            self._f = h5py.File(self.path, "a")
        return self._f

    def _write_episode_to_file(
        self,
        f: h5py.File,
        pixels: np.ndarray,
        actions: np.ndarray,
        states: np.ndarray,
        tick_ids: np.ndarray,
    ) -> None:
        n = int(pixels.shape[0])
        start = self._total_frames
        end = start + n
        f["pixels"].resize(end, axis=0)
        f["action"].resize(end, axis=0)
        f["state"].resize(end, axis=0)
        f["tick_id"].resize(end, axis=0)

        f["pixels"][start:end] = pixels
        f["action"][start:end] = actions.astype(np.float32)
        f["state"][start:end] = states.astype(np.float32)
        f["tick_id"][start:end] = tick_ids.astype(np.int64)

        self._ep_lengths.append(n)
        self._total_frames = end

        ep_len = np.asarray(self._ep_lengths, dtype=np.int64)
        ep_offset = np.zeros_like(ep_len)
        if len(ep_len) > 1:
            ep_offset[1:] = np.cumsum(ep_len[:-1])

        f["ep_len"].resize(len(ep_len), axis=0)
        f["ep_offset"].resize(len(ep_offset), axis=0)
        f["ep_len"][:] = ep_len
        f["ep_offset"][:] = ep_offset
        f.flush()

    def add_episode(
        self,
        pixels: np.ndarray,
        actions: np.ndarray,
        states: np.ndarray,
        tick_ids: np.ndarray,
    ) -> None:
        """Append one complete episode (all arrays must have identical length L >= 2).

        When `flush_per_episode=True` (default), opens and cleanly closes the HDF5 file
        per episode so a sudden SIGKILL leaves every previously completed episode 100% intact.
        """
        n = int(pixels.shape[0])
        if n < 2:
            raise ValueError(f"Episode too short: {n} frames")
        if pixels.shape != (n, self.img_size, self.img_size, 3) or pixels.dtype != np.uint8:
            raise ValueError(
                f"Expected pixels ({n}, {self.img_size}, {self.img_size}, 3) uint8, got {pixels.shape} {pixels.dtype}"
            )
        if actions.shape != (n, ACTION_DIM_RAW):
            raise ValueError(f"Expected actions ({n}, {ACTION_DIM_RAW}), got {actions.shape}")
        if states.shape != (n, 5):
            raise ValueError(f"Expected states ({n}, 5), got {states.shape}")
        if tick_ids.shape != (n,):
            raise ValueError(f"Expected tick_ids ({n},), got {tick_ids.shape}")

        if self.flush_per_episode:
            with h5py.File(self.path, "a") as f:
                self._write_episode_to_file(f, pixels, actions, states, tick_ids)
        else:
            f = self._open_append()
            self._write_episode_to_file(f, pixels, actions, states, tick_ids)

    def close(self) -> Dict[str, int]:
        if self._f is not None and self._f.id.valid:
            self._f.flush()
            self._f.close()
            self._f = None
        return {"num_episodes": int(len(self._ep_lengths)), "total_frames": int(self._total_frames)}

    def __enter__(self) -> "MinecraftHDF5Writer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def validate_sadl_hdf5(path: str | Path, expected_img_size: int = 224) -> Dict[str, object]:
    """Audit an HDF5 file against the exact `stable_worldmodel` + `zju3dv/SADL` contract."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"HDF5 dataset not found: {p}")

    with h5py.File(p, "r") as f:
        required = {"ep_len", "ep_offset", "pixels", "action", "state", "tick_id"}
        missing = required - set(f.keys())
        if missing:
            raise ValueError(f"Missing required HDF5 datasets: {sorted(missing)}")

        ep_len = f["ep_len"][:]
        ep_offset = f["ep_offset"][:]
        total_frames = int(ep_len.sum())

        if len(ep_len) == 0:
            raise ValueError("Dataset contains zero episodes")
        if ep_offset[0] != 0 or not np.array_equal(ep_offset[1:], np.cumsum(ep_len[:-1])):
            raise ValueError("ep_offset is not consistent with cumsum(ep_len)")

        px_shape = f["pixels"].shape
        act_shape = f["action"].shape
        st_shape = f["state"].shape
        if px_shape != (total_frames, expected_img_size, expected_img_size, 3):
            raise ValueError(f"Unexpected pixels shape {px_shape} (expected total={total_frames})")
        if f["pixels"].dtype != np.uint8:
            raise ValueError(f"pixels must be uint8, got {f['pixels'].dtype}")
        if act_shape != (total_frames, ACTION_DIM_RAW):
            raise ValueError(f"Unexpected action shape {act_shape}")
        if st_shape != (total_frames, 5):
            raise ValueError(f"Unexpected state shape {st_shape}")

        actions = f["action"][:]
        states = f["state"][:]
        tick_ids = f["tick_id"][:]
        if not np.isfinite(actions).all():
            raise ValueError("Non-finite values detected in action column")
        if not np.isfinite(states).all():
            raise ValueError("Non-finite values detected in state column")
        if tick_ids.shape != (total_frames,):
            raise ValueError(f"Unexpected tick_id shape {tick_ids.shape}")

        # Audit per-episode monotonic tick progression
        non_monotonic_eps = 0
        dropped_tick_gaps = 0
        for off, ln in zip(ep_offset, ep_len):
            ep_ticks = tick_ids[int(off) : int(off + ln)]
            diffs = np.diff(ep_ticks)
            if (diffs <= 0).any():
                non_monotonic_eps += 1
            dropped_tick_gaps += int((diffs > 1).sum())

        return {
            "path": str(p),
            "num_episodes": int(len(ep_len)),
            "total_frames": total_frames,
            "min_ep_len": int(ep_len.min()),
            "max_ep_len": int(ep_len.max()),
            "img_size": expected_img_size,
            "action_mean": [round(float(x), 4) for x in actions.mean(axis=0).tolist()],
            "action_std": [round(float(x), 4) for x in actions.std(axis=0).tolist()],
            "non_monotonic_episodes": non_monotonic_eps,
            "dropped_tick_gaps": dropped_tick_gaps,
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
        }


class PreviousActionWindowDataset:
    """PyTorch-compatible windowed dataset implementing `zju3dv/SADL`'s exact windowing &
    `boundary_aware_raw_zero_left_pad_v1` previous_action contract.

    Each item returns:
      - `pixels`:          float32 (num_frames, 3, H, W) ImageNet-normalized
      - `action`:          float32 (num_frames, frameskip * 4) z-scored
      - `previous_action`: float32 (num_frames, frameskip * 4) left-shifted with exact
                           raw-zero-then-zscore padding at episode boundary `start == 0`!
      - `state`:           float32 (num_frames, 5) ground-truth Minecraft pose (eval/probes only)
    """

    def __init__(
        self,
        h5_path: str | Path,
        num_frames: int = 8,
        frameskip: int = 2,
        action_stats: Optional[ActionStats] = None,
    ) -> None:
        self.h5_path = Path(h5_path)
        self.num_frames = int(num_frames)
        self.frameskip = int(frameskip)
        self.span = self.num_frames * self.frameskip

        with h5py.File(self.h5_path, "r") as f:
            self.ep_len = f["ep_len"][:].astype(np.int64)
            self.ep_offset = f["ep_offset"][:].astype(np.int64)
            all_actions = f["action"][:].astype(np.float32)

        self.action_stats = (
            action_stats
            if action_stats is not None
            else compute_action_stats_from_raw(all_actions, frameskip=self.frameskip)
        )
        self._zero_prev_norm = self.action_stats.normalized_zero_pad()

        # Enumerate all valid (ep_idx, local_start) windows that never cross episode boundaries
        self.index: List[Tuple[int, int]] = []
        for ep_idx, length in enumerate(self.ep_len):
            max_start = int(length) - self.span
            for start in range(0, max_start + 1):
                self.index.append((ep_idx, start))

        self._h5: Optional[h5py.File] = None

    def _ensure_open(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        f = self._ensure_open()
        ep_idx, local_start = self.index[idx]
        g_start = int(self.ep_offset[ep_idx] + local_start)
        g_end = g_start + self.span

        # Contiguous read then stride (exact StridedPixelHDF5Dataset optimization)
        raw_pixels = f["pixels"][g_start:g_end][:: self.frameskip]  # (num_frames, H, W, 3)
        raw_states = f["state"][g_start:g_end][:: self.frameskip].astype(np.float32)
        raw_actions = f["action"][g_start:g_end].astype(np.float32)  # (num_frames * frameskip, 4)

        # Reshape actions into (num_frames, frameskip * 4)
        act_grouped = raw_actions.reshape(self.num_frames, self.frameskip * ACTION_DIM_RAW)
        act_norm = self.action_stats.normalize(act_grouped)

        # Exact `zju3dv/SADL` `boundary_aware_raw_zero_left_pad_v1` (`utils.py:128-161`):
        # Right-align the `avail = min(local_start, frameskip)` preceding ticks inside the
        # SAME episode into a raw-zero buffer, then z-score normalize (NEVER bleed previous episode!).
        prev_norm = np.empty_like(act_norm)
        avail = min(int(local_start), self.frameskip)
        if avail > 0:
            prev_raw_buf = np.zeros((self.frameskip, ACTION_DIM_RAW), dtype=np.float32)
            prev_raw_buf[-avail:] = f["action"][g_start - avail : g_start].astype(np.float32)
            prev_norm[0] = self.action_stats.normalize(prev_raw_buf.reshape(-1))
        else:
            prev_norm[0] = self._zero_prev_norm
        prev_norm[1:] = act_norm[:-1]

        return {
            "pixels": preprocess_pixels_uint8(raw_pixels).astype(np.float32),
            "action": act_norm.astype(np.float32),
            "previous_action": prev_norm.astype(np.float32),
            "state": raw_states,
        }

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None
