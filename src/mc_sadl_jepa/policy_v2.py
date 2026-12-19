"""Frozen-Representation Goal-Conditioned Latent Policy & Arrival Brake Head (`pi_psi`).

Trained strictly on top of FROZEN JEPA encoder embeddings (`h_cls`, zero backbone weight updates)
using ONLY the 270 training episodes (`seed=3072` episode-disjoint split):
  - Action head `(fwd, strafe, dyaw)`: Smooth-L1 imitation of training `A*` / `Approach` navigation
    frames up to arrival (`dist_tower <= 4.0`).
  - Arrival brake logit `p_arrived`: Binary cross-entropy across ALL 270 training episodes (including
    OU random walks & wall views) with `y = 1` iff `dist_tower <= 4.0` and facing tower (`|yaw_err| <= 65°`),
    eliminating false-positive far-away stops without ever reading GPS coordinates at inference.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .dynamic_arena import minecraft_yaw_toward, wrap_angle_deg
from .protocol import preprocess_pixels_uint8


class LatentPolicyHead(nn.Module):
    """Lightweight 2-hidden-layer (3-linear-layer) MLP readout from frozen 3-frame latent history + canonical goal."""

    def __init__(self, latent_dim: int = 192, hidden_dim: int = 256, dropout: float = 0.25) -> None:
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(latent_dim * 6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim // 2, 4),  # [fwd, strafe, dyaw/10, arrive_logit]
        )

    def forward(
        self,
        h0: torch.Tensor,
        h1: torch.Tensor,
        h2: torch.Tensor,
        hg: torch.Tensor,
    ) -> torch.Tensor:
        feat = torch.cat([h0, h1, h2, hg, torch.abs(h2 - hg), h2 * hg], dim=-1)
        return self.net(feat)

    def predict_action_and_brake(
        self,
        h0: torch.Tensor,
        h1: torch.Tensor,
        h2: torch.Tensor,
        hg: torch.Tensor,
    ) -> Tuple[np.ndarray, float]:
        """Single-step inference returning `(raw_4d_action, p_arrived)` with zero GPS."""
        with torch.inference_mode():
            out = self.forward(h0, h1, h2, hg)[0]
            fwd = float(torch.clamp(out[0], 0.0, 1.0).item())
            strafe = float(torch.clamp(out[1], -1.0, 1.0).item())
            dyaw = float(torch.clamp(out[2] * 10.0, -10.0, 10.0).item())
            p_arr = float(torch.sigmoid(out[3]).item())
        return np.array([fwd, strafe, dyaw, 0.0], dtype=np.float32), p_arr


def _compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels > 0.5]
    neg = scores[labels <= 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Exact rank-based Mann-Whitney U AUROC (no sklearn/scipy needed)
    all_s = np.concatenate([pos, neg], axis=0)
    order = np.argsort(all_s, kind="mergesort")
    ranks = np.empty(len(all_s), dtype=np.float64)
    ranks[order] = np.arange(1, len(all_s) + 1, dtype=np.float64)
    r_pos = ranks[: len(pos)].sum()
    u = r_pos - len(pos) * (len(pos) + 1) / 2.0
    return round(float(u / (len(pos) * len(neg))), 4)


def train_latent_policy_from_h5(
    model: torch.nn.Module,
    h5_path: str | Path,
    device: str = "cpu",
    seed: int = 3072,
    steps: int = 2000,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 2e-2,
    rep_key: str = "h_cls",
) -> Tuple[LatentPolicyHead, Dict[str, Any]]:
    """Train `LatentPolicyHead` strictly on frozen backbone embeddings from `h5_path`."""
    model.eval()
    with h5py.File(h5_path, "r") as f:
        ep_len = f["ep_len"][:].astype(np.int64)
        ep_off = f["ep_offset"][:].astype(np.int64)
        tower_pos = f["tower_pos"][:].astype(np.float32)
        ptype = f["policy_type"][:].astype(np.int64)
        g_px_all = f["canonical_goal_pixels"][:]

        rng_sp = np.random.default_rng(seed)
        ep_perm = rng_sp.permutation(len(ep_len))
        n_val = max(1, int(round(len(ep_len) * 0.1)))
        val_eps = sorted(ep_perm[:n_val].tolist())
        train_eps = sorted(ep_perm[n_val:].tolist())

        # Encode all canonical goal images once
        hg_all = []
        with torch.inference_mode():
            for i in range(0, len(g_px_all), 32):
                gt = torch.from_numpy(preprocess_pixels_uint8(g_px_all[i : i + 32])).to(device).unsqueeze(1)
                hg_all.append(model.encode({"pixels": gt})[rep_key][:, 0].float().cpu().numpy())
        HG_all = np.concatenate(hg_all, axis=0)  # (N_eps, D)

        def _extract_split(eps: List[int]) -> Dict[str, np.ndarray]:
            nav_h0, nav_h1, nav_h2, nav_hg, nav_y = [], [], [], [], []
            brk_h0, brk_h1, brk_h2, brk_hg, brk_y = [], [], [], [], []
            with torch.inference_mode():
                for e in eps:
                    off, L = int(ep_off[e]), int(ep_len[e])
                    st = f["state"][off : off + L]
                    ac = f["action"][off : off + L]
                    tcx, tcz = float(tower_pos[e, 0]), float(tower_pos[e, 1])
                    dists = np.hypot(st[:, 0] - tcx, st[:, 2] - tcz)
                    pt_i = int(ptype[e])

                    # For A*/Approach episodes encode every tick up to arrival+10 (and stride=3 after);
                    # for OU episodes encode stride=3 for negative arrival brake coverage!
                    if pt_i in (1, 2):
                        arr = np.where(dists <= 4.0)[0]
                        t_nav_end = min(int(arr[0]) + 4, L - 1) if len(arr) > 0 else L - 1
                        px_ep = f["pixels"][off : off + L]
                        hs = []
                        for i in range(0, L, 64):
                            pt = torch.from_numpy(preprocess_pixels_uint8(px_ep[i : i + 64])).to(device).unsqueeze(1)
                            hs.append(model.encode({"pixels": pt})[rep_key][:, 0].float().cpu().numpy())
                        h_ep = np.concatenate(hs, axis=0)
                        hg = HG_all[e]

                        for t in range(0, max(0, t_nav_end - 1)):
                            t0i, t1i = max(0, t - 4), max(0, t - 2)
                            a_next = ac[t : min(t + 2, L)].mean(axis=0)
                            nav_h0.append(h_ep[t0i])
                            nav_h1.append(h_ep[t1i])
                            nav_h2.append(h_ep[t])
                            nav_hg.append(hg)
                            nav_y.append([a_next[0], a_next[1], a_next[2] / 10.0])

                        for t in range(0, L, 2):
                            t0i, t1i = max(0, t - 4), max(0, t - 2)
                            des_y = minecraft_yaw_toward(float(st[t, 0]), float(st[t, 2]), tcx, tcz)
                            y_err = abs(wrap_angle_deg(des_y - float(st[t, 3])))
                            is_arr = 1.0 if (dists[t] <= 4.0 and y_err <= 65.0) else 0.0
                            brk_h0.append(h_ep[t0i])
                            brk_h1.append(h_ep[t1i])
                            brk_h2.append(h_ep[t])
                            brk_hg.append(hg)
                            brk_y.append(is_arr)
                    else:
                        # OU random walk episode: stride=4 for rich negative arrival brake examples
                        idxs = np.arange(0, L, 4)
                        px_sub = f["pixels"][off : off + L : 4]
                        pt = torch.from_numpy(preprocess_pixels_uint8(px_sub)).to(device).unsqueeze(1)
                        h_sub = model.encode({"pixels": pt})[rep_key][:, 0].float().cpu().numpy()
                        hg = HG_all[e]
                        for k, t in enumerate(idxs):
                            k0, k1 = max(0, k - 2), max(0, k - 1)
                            des_y = minecraft_yaw_toward(float(st[t, 0]), float(st[t, 2]), tcx, tcz)
                            y_err = abs(wrap_angle_deg(des_y - float(st[t, 3])))
                            is_arr = 1.0 if (dists[t] <= 4.0 and y_err <= 65.0) else 0.0
                            brk_h0.append(h_sub[k0])
                            brk_h1.append(h_sub[k1])
                            brk_h2.append(h_sub[k])
                            brk_hg.append(hg)
                            brk_y.append(is_arr)

            return {
                "nav_h0": np.stack(nav_h0).astype(np.float32),
                "nav_h1": np.stack(nav_h1).astype(np.float32),
                "nav_h2": np.stack(nav_h2).astype(np.float32),
                "nav_hg": np.stack(nav_hg).astype(np.float32),
                "nav_y": np.stack(nav_y).astype(np.float32),
                "brk_h0": np.stack(brk_h0).astype(np.float32),
                "brk_h1": np.stack(brk_h1).astype(np.float32),
                "brk_h2": np.stack(brk_h2).astype(np.float32),
                "brk_hg": np.stack(brk_hg).astype(np.float32),
                "brk_y": np.asarray(brk_y, dtype=np.float32),
            }

        tr = _extract_split(train_eps)
        va = _extract_split(val_eps)

    latent_dim = int(tr["nav_h2"].shape[-1])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = LatentPolicyHead(latent_dim=latent_dim, hidden_dim=256, dropout=0.25).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)

    tr_n = [torch.from_numpy(tr[k]).to(device) for k in ("nav_h0", "nav_h1", "nav_h2", "nav_hg", "nav_y")]
    va_n = [torch.from_numpy(va[k]).to(device) for k in ("nav_h0", "nav_h1", "nav_h2", "nav_hg", "nav_y")]
    tr_b = [torch.from_numpy(tr[k]).to(device) for k in ("brk_h0", "brk_h1", "brk_h2", "brk_hg", "brk_y")]
    va_b = [torch.from_numpy(va[k]).to(device) for k in ("brk_h0", "brk_h1", "brk_h2", "brk_hg", "brk_y")]

    pos_idx = np.where(tr["brk_y"] > 0.5)[0]
    neg_idx = np.where(tr["brk_y"] <= 0.5)[0]
    N_nav = len(tr["nav_y"])

    best_score = float("inf")
    best_sd: Dict[str, torch.Tensor] | None = None
    for step in range(1, steps + 1):
        head.train()
        ni = rng.integers(0, N_nav, size=batch_size)
        out_nav = head(tr_n[0][ni], tr_n[1][ni], tr_n[2][ni], tr_n[3][ni])
        loss_act = F.smooth_l1_loss(out_nav[:, :3], tr_n[4][ni], beta=0.1)

        # Balanced positive/negative brake batch (1:2 ratio so precision stays high!)
        bp = rng.choice(pos_idx, size=batch_size // 3, replace=True)
        bn = rng.choice(neg_idx, size=batch_size - batch_size // 3, replace=True)
        bi = np.concatenate([bp, bn], axis=0)
        out_brk = head(tr_b[0][bi], tr_b[1][bi], tr_b[2][bi], tr_b[3][bi])
        loss_brk = F.binary_cross_entropy_with_logits(out_brk[:, 3], tr_b[4][bi])

        loss = loss_act + 0.35 * loss_brk
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        if step % 100 == 0:
            head.eval()
            with torch.inference_mode():
                vn = head(va_n[0], va_n[1], va_n[2], va_n[3])
                vb = head(va_b[0], va_b[1], va_b[2], va_b[3])
                v_act = float(F.smooth_l1_loss(vn[:, :3], va_n[4], beta=0.1).item())
                v_brk = float(F.binary_cross_entropy_with_logits(vb[:, 3], va_b[4]).item())
                score = v_act + 0.15 * v_brk
                if score < best_score:
                    best_score = score
                    best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    if best_sd is not None:
        head.load_state_dict(best_sd)
    head.eval()

    with torch.inference_mode():
        vn = head(va_n[0], va_n[1], va_n[2], va_n[3])[:, :3].cpu().numpy()
        vb_p = torch.sigmoid(head(va_b[0], va_b[1], va_b[2], va_b[3])[:, 3]).cpu().numpy()
        tb_p = torch.sigmoid(head(tr_b[0], tr_b[1], tr_b[2], tr_b[3])[:, 3]).cpu().numpy()

    # Calibrate p_stop strictly on TRAINING split for high precision (>= 0.88)
    p_stop = 0.72
    best_f1 = -1.0
    for thr in np.linspace(0.55, 0.90, 15):
        pred_pos = tb_p >= thr
        tp = float(np.sum(pred_pos & (tr["brk_y"] > 0.5)))
        fp = float(np.sum(pred_pos & (tr["brk_y"] <= 0.5)))
        fn = float(np.sum((~pred_pos) & (tr["brk_y"] > 0.5)))
        prec = tp / max(tp + fp, 1.0)
        rec = tp / max(tp + fn, 1.0)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)
        if prec >= 0.88 and f1 > best_f1:
            best_f1 = f1
            p_stop = float(thr)

    va_y = va["nav_y"]
    metrics = {
        "rep_key": rep_key,
        "train_nav_samples": int(len(tr["nav_y"])),
        "val_nav_samples": int(len(va["nav_y"])),
        "train_brake_pos": int(len(pos_idx)),
        "train_brake_neg": int(len(neg_idx)),
        "val_fwd_mae": round(float(np.mean(np.abs(vn[:, 0] - va_y[:, 0]))), 4),
        "val_dyaw_mae_deg": round(float(np.mean(np.abs(vn[:, 2] - va_y[:, 2]) * 10.0)), 3),
        "val_brake_auroc": _compute_auroc(vb_p, va["brk_y"]),
        "calibrated_p_stop": round(p_stop, 3),
    }
    return head, metrics


def save_policy_checkpoint(path: str | Path, head: LatentPolicyHead, metrics: Dict[str, Any]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "latent_dim": head.latent_dim,
            "hidden_dim": head.hidden_dim,
            "state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
            "metrics": metrics,
        },
        p,
    )
    return p


def load_policy_checkpoint(path: str | Path, device: str = "cpu") -> Tuple[LatentPolicyHead, Dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    head = LatentPolicyHead(latent_dim=int(ckpt["latent_dim"]), hidden_dim=int(ckpt["hidden_dim"])).to(device)
    head.load_state_dict(ckpt["state_dict"])
    head.eval()
    return head, dict(ckpt["metrics"])
