"""Geodesic Latent Distance Head `D_theta(z_a, z_b)`, scale-invariant correlation effective rank,
zero-GPS training-split brake calibration, and held-out A* Spearman correlation evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GeodesicDistanceHead(nn.Module):
    """Lightweight MLP estimating temporal geodesic distance (macro-steps) between frozen latents.

    Trained strictly on within-episode pairs `(z_a, z_b)` -> `dt = (t_b - t_a) / frameskip`
    so the terminal cost respects obsidian walls and obstacle detours, solving INTACT's
    short 5-macro-step horizon without using any GPS coordinates at inference.
    """

    def __init__(self, latent_dim: int = 192, hidden_dim: int = 512) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Softplus(),
        )

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        """Predict non-negative geodesic distance (macro-steps) for pairs `(z_a, z_b)`."""
        za = z_a.float()
        zb = z_b.float()
        feat = torch.cat([za, zb, torch.abs(za - zb), za * zb], dim=-1)
        return self.net(feat).squeeze(-1)


def compute_correlation_effective_rank(features: np.ndarray, eps: float = 1e-12) -> float:
    """Scale-invariant Roy & Vetterli effective rank on the CORRELATION matrix.

    Standardizes every dimension to unit variance before eigendecomposition so pure
    per-dimension rescaling (e.g., BatchNorm affine gamma) CANNOT mechanically inflate rank.
    """
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D array (N, D) with N >= 2, got {x.shape}")
    xc = x - x.mean(axis=0, keepdims=True)
    std = xc.std(axis=0, ddof=1, keepdims=True)
    active = std.squeeze(0) > 1e-8
    if int(active.sum()) < 2:
        return 1.0
    xs = xc[:, active] / std[:, active]
    corr = (xs.T @ xs) / float(xs.shape[0] - 1)
    eigvals = np.maximum(np.linalg.eigvalsh(corr), 0.0)
    total = float(eigvals.sum())
    if total <= eps:
        return 1.0
    p = eigvals / total
    p = p[p > eps]
    return float(np.exp(-float(np.sum(p * np.log(p)))))


def spearman_rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pure-NumPy tie-averaged Spearman rank correlation (no scipy dependency)."""
    x = np.asarray(a, dtype=np.float64).reshape(-1)
    y = np.asarray(b, dtype=np.float64).reshape(-1)
    if len(x) < 3:
        return 0.0

    def _rankdata(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        ranks = np.empty(len(v), dtype=np.float64)
        sv = v[order]
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and sv[j + 1] == sv[i]:
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            ranks[order[i : j + 1]] = avg_r
            i = j + 1
        return ranks

    rx = _rankdata(x)
    ry = _rankdata(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx ** 2) * np.sum(ry ** 2)))
    if denom < 1e-12:
        return 0.0
    return round(float(np.sum(rx * ry) / denom), 4)


def train_geodesic_head(
    ep_latents_train: List[np.ndarray],
    ep_goal_latents_train: List[np.ndarray],
    ep_states_train: List[np.ndarray],
    ep_policy_types_train: List[int],
    ep_tower_centers_train: List[Tuple[float, float]],
    frameskip: int = 2,
    steps: int = 2500,
    batch_size: int = 512,
    lr: float = 1e-3,
    seed: int = 3072,
    device: str = "cpu",
) -> Tuple[GeodesicDistanceHead, Dict[str, float]]:
    """Train `GeodesicDistanceHead` strictly on frozen TRAINING episode embeddings.

    Samples two complementary pair types:
      1. Temporal within-episode pairs `(z_t1, z_t2) -> (t2 - t1) / frameskip` (heavily favoring
         obstacle-routing A*/approach trajectories so paths curve around obsidian pillars).
      2. Goal-anchored pairs `(z_t, z_canonical_goal) -> (t_arrive - t) / frameskip` for episodes
         that actually reach within <= 4.4 blocks of the Gold Tower!
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    latent_dim = int(ep_latents_train[0].shape[-1])
    head = GeodesicDistanceHead(latent_dim=latent_dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)

    # Pre-index arrival ticks per training episode for goal-anchored geodesic supervision
    goal_pairs_za, goal_pairs_zb, goal_pairs_dt = [], [], []
    ep_weights = []
    for z_ep, z_g, st_ep, ptype, (tcx, tcz) in zip(
        ep_latents_train, ep_goal_latents_train, ep_states_train, ep_policy_types_train, ep_tower_centers_train
    ):
        ep_weights.append(2.5 if ptype in (1, 2) else 0.8)
        dists = np.hypot(st_ep[:, 0] - tcx, st_ep[:, 2] - tcz)
        arrived = np.where(dists <= 4.4)[0]
        if len(arrived) > 0:
            t_arr = int(arrived[0])
            for t in range(0, t_arr + 1, 2):
                dt = float(t_arr - t) / float(frameskip)
                goal_pairs_za.append(z_ep[t])
                goal_pairs_zb.append(z_g)
                goal_pairs_dt.append(min(dt, 75.0))
            # Zero-distance positive anchor at canonical arrival frames
            for t_close in arrived[::4][:6]:
                goal_pairs_za.append(z_ep[int(t_close)])
                goal_pairs_zb.append(z_g)
                goal_pairs_dt.append(0.0)

    ep_probs = np.asarray(ep_weights, dtype=np.float64)
    ep_probs /= ep_probs.sum()
    n_eps = len(ep_latents_train)

    has_goal_pairs = len(goal_pairs_za) >= 32
    if has_goal_pairs:
        G_za = np.stack(goal_pairs_za, axis=0).astype(np.float32)
        G_zb = np.stack(goal_pairs_zb, axis=0).astype(np.float32)
        G_dt = np.asarray(goal_pairs_dt, dtype=np.float32)

    losses: List[float] = []
    head.train()
    for _step in range(steps):
        n_goal = batch_size // 3 if has_goal_pairs else 0
        n_temp = batch_size - n_goal

        za_list, zb_list, dt_list = [], [], []
        chosen_eps = rng.choice(n_eps, size=n_temp, p=ep_probs)
        for ei in chosen_eps:
            z_ep = ep_latents_train[int(ei)]
            L = len(z_ep)
            t1 = int(rng.integers(0, L - 1))
            max_t2 = min(L, t1 + 140)
            t2 = int(rng.integers(t1, max_t2))
            za_list.append(z_ep[t1])
            zb_list.append(z_ep[t2])
            dt_list.append(float(t2 - t1) / float(frameskip))

        za_np = np.stack(za_list, axis=0).astype(np.float32)
        zb_np = np.stack(zb_list, axis=0).astype(np.float32)
        dt_np = np.asarray(dt_list, dtype=np.float32)

        if n_goal > 0:
            g_idx = rng.integers(0, len(G_dt), size=n_goal)
            za_np = np.concatenate([za_np, G_za[g_idx]], axis=0)
            zb_np = np.concatenate([zb_np, G_zb[g_idx]], axis=0)
            dt_np = np.concatenate([dt_np, G_dt[g_idx]], axis=0)

        za_t = torch.from_numpy(za_np).to(device)
        zb_t = torch.from_numpy(zb_np).to(device)
        dt_t = torch.from_numpy(dt_np).to(device)

        pred = head(za_t, zb_t)
        loss = F.smooth_l1_loss(pred, dt_t, beta=2.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    head.eval()
    return head, {
        "train_steps": steps,
        "final_loss": round(float(np.mean(losses[-100:])), 4),
        "goal_supervision_pairs": int(len(goal_pairs_dt)),
    }


def calibrate_latent_brake_from_train(
    head: GeodesicDistanceHead,
    ep_latents_train: List[np.ndarray],
    ep_goal_latents_train: List[np.ndarray],
    ep_states_train: List[np.ndarray],
    ep_tower_centers_train: List[Tuple[float, float]],
    device: str = "cpu",
) -> Dict[str, float]:
    """Calibrate zero-GPS latent stopping thresholds STRICTLY on training episodes."""
    near_d: List[float] = []
    near_vel: List[float] = []
    head.eval()
    with torch.inference_mode():
        for z_ep, z_g, st_ep, (tcx, tcz) in zip(
            ep_latents_train, ep_goal_latents_train, ep_states_train, ep_tower_centers_train
        ):
            dists = np.hypot(st_ep[:, 0] - tcx, st_ep[:, 2] - tcz)
            close_idx = np.where(dists <= 4.4)[0]
            if len(close_idx) == 0:
                continue
            za = torch.from_numpy(z_ep[close_idx].astype(np.float32)).to(device)
            zb = torch.from_numpy(np.broadcast_to(z_g[None, :], za.shape).copy().astype(np.float32)).to(device)
            d_pred = head(za, zb).cpu().numpy()
            near_d.extend(d_pred.tolist())
            for ci in close_idx:
                if ci + 2 < len(z_ep):
                    near_vel.append(float(np.linalg.norm(z_ep[ci + 2] - z_ep[ci])))

    d_stop = float(np.quantile(near_d, 0.75)) if len(near_d) >= 10 else 3.5
    v_eps = float(np.quantile(near_vel, 0.50)) if len(near_vel) >= 10 else 2.5
    return {
        "d_stop": round(max(1.5, min(d_stop, 8.0)), 3),
        "v_eps": round(max(0.5, v_eps), 3),
        "calibration_samples": int(len(near_d)),
    }


def save_geodesic_checkpoint(
    path: str | Path,
    head: GeodesicDistanceHead,
    brake_cfg: Dict[str, float],
    train_info: Dict[str, float],
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latent_dim": head.latent_dim,
            "state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
            "brake_cfg": brake_cfg,
            "train_info": train_info,
        },
        p,
    )
    return p


def load_geodesic_checkpoint(path: str | Path, device: str = "cpu") -> Tuple[GeodesicDistanceHead, Dict[str, float]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    head = GeodesicDistanceHead(latent_dim=int(ckpt["latent_dim"])).to(device)
    head.load_state_dict(ckpt["state_dict"])
    head.eval()
    return head, dict(ckpt["brake_cfg"])
