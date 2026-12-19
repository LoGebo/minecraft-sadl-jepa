"""Publication-grade diagnostics & dark-mode / Manim-ready plots for Minecraft 3D × SADL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

BG_COLOR = "#0F1115"
PANEL_COLOR = "#161A22"
TEXT_COLOR = "#F3F4F6"
GRID_COLOR = "#2A3140"


def _apply_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_COLOR,
            "axes.facecolor": PANEL_COLOR,
            "axes.edgecolor": GRID_COLOR,
            "axes.labelcolor": TEXT_COLOR,
            "xtick.color": TEXT_COLOR,
            "ytick.color": TEXT_COLOR,
            "text.color": TEXT_COLOR,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.alpha": 0.55,
            "font.size": 11,
        }
    )


def compute_effective_rank(features: np.ndarray, eps: float = 1e-12) -> float:
    """Roy & Vetterli (2007) effective rank: exp(entropy of normalized covariance eigenvalues).

    This is the exact metric that exposes "La Mentira de BatchNorm" when computed
    separately on pre-projector `h` (CLS) vs post-projector `z` (emb).
    """
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError(f"Expected 2D array (N, D) with N >= 2, got {x.shape}")
    xc = x - x.mean(axis=0, keepdims=True)
    cov = (xc.T @ xc) / float(x.shape[0] - 1)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.maximum(eigvals, 0.0)
    total = eigvals.sum()
    if total <= eps:
        return 1.0
    p = eigvals / total
    p = p[p > eps]
    entropy = -float(np.sum(p * np.log(p)))
    return float(np.exp(entropy))


def fit_episode_disjoint_ridge_probe(
    train_features: np.ndarray,
    train_states: np.ndarray,
    val_features: np.ndarray,
    val_states: np.ndarray,
    ridge: float = 1e-2,
) -> Dict[str, float]:
    """Closed-form Ridge linear probe fitted strictly on train episodes and evaluated on val episodes."""
    x_tr = np.asarray(train_features, dtype=np.float64)
    x_va = np.asarray(val_features, dtype=np.float64)
    x_tr_b = np.concatenate([x_tr, np.ones((x_tr.shape[0], 1))], axis=1)
    x_va_b = np.concatenate([x_va, np.ones((x_va.shape[0], 1))], axis=1)
    reg = np.eye(x_tr_b.shape[1]) * ridge
    reg[-1, -1] = 0.0
    gram_inv = np.linalg.inv(x_tr_b.T @ x_tr_b + reg) @ x_tr_b.T

    yaw_tr = np.deg2rad(train_states[:, 3].astype(np.float64))
    yaw_va = np.deg2rad(val_states[:, 3].astype(np.float64))
    pairs = [
        ("x", train_states[:, 0].astype(np.float64), val_states[:, 0].astype(np.float64)),
        ("z", train_states[:, 2].astype(np.float64), val_states[:, 2].astype(np.float64)),
        ("sin_yaw", np.sin(yaw_tr), np.sin(yaw_va)),
        ("cos_yaw", np.cos(yaw_tr), np.cos(yaw_va)),
    ]
    out: Dict[str, float] = {}
    for name, y_tr, y_va in pairs:
        pred = x_va_b @ (gram_inv @ y_tr)
        ss_res = float(np.sum((y_va - pred) ** 2))
        ss_tot = float(np.sum((y_va - y_va.mean()) ** 2)) + 1e-12
        out[name] = round(1.0 - ss_res / ss_tot, 4)
    out["yaw_mean"] = round(0.5 * (out["sin_yaw"] + out["cos_yaw"]), 4)
    return out


def compute_linear_probe_r2(
    latents: np.ndarray,
    states: np.ndarray,
    train_frac: float = 0.8,
    ridge: float = 1e-2,
    episode_ids: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Closed-form Ridge linear probe testing whether pixels-only latents encode real
    Minecraft 3D pose `(x, z, sin(yaw), cos(yaw))` without ever seeing coordinates.

    Pass `episode_ids` to enforce strict episode-disjoint train/val splitting (zero leakage).
    """
    if episode_ids is not None:
        ep = np.asarray(episode_ids)
        uniq = np.unique(ep)
        split_ep = max(1, int(len(uniq) * train_frac))
        tr_mask = np.isin(ep, uniq[:split_ep])
        va_mask = ~tr_mask
        res = fit_episode_disjoint_ridge_probe(
            latents[tr_mask], states[tr_mask], latents[va_mask], states[va_mask], ridge=ridge
        )
    else:
        n = latents.shape[0]
        split = max(2, int(n * train_frac))
        res = fit_episode_disjoint_ridge_probe(
            latents[:split], states[:split], latents[split:], states[split:], ridge=ridge
        )
    scores = {
        "pos_x": res["x"],
        "pos_z": res["z"],
        "sin_yaw": res["sin_yaw"],
        "cos_yaw": res["cos_yaw"],
    }
    scores["mean_r2"] = round(float(np.mean(list(scores.values()))), 4)
    return scores


def auroc_mann_whitney(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact tie-corrected Mann-Whitney U AUROC (no sklearn required)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    diff = pos[:, None] - neg[None, :]
    return round(float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / max(1, diff.size)), 4)


def compute_surprise_auroc_and_fpr(
    normal_scores: np.ndarray,
    glitch_scores: np.ndarray,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Compute exact Mann-Whitney AUROC + empirical FPR@alpha (no sklearn required)."""
    norm = np.asarray(normal_scores, dtype=np.float64)
    gl = np.asarray(glitch_scores, dtype=np.float64)
    auroc = auroc_mann_whitney(gl, norm)

    half = max(1, len(norm) // 2)
    cal, test_norm = norm[:half], norm[half:]
    thresh = float(np.quantile(cal, 1.0 - alpha))
    fpr_at_alpha = float(np.mean(test_norm >= thresh)) if len(test_norm) > 0 else 0.0
    tpr_at_alpha = float(np.mean(gl >= thresh)) if len(gl) > 0 else 0.0
    return {
        "auroc": auroc,
        "threshold": round(thresh, 6),
        "fpr_at_5pct": round(fpr_at_alpha, 4),
        "tpr_at_5pct": round(tpr_at_alpha, 4),
    }


def episode_cluster_bootstrap_ci(
    episode_values: List[float],
    n_boot: int = 2000,
    seed: int = 3072,
    alpha: float = 0.05,
) -> Tuple[float, float]:
    """Nonparametric cluster bootstrap 95% CI resampling held-out episodes with replacement."""
    vals = np.asarray(episode_values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    means = vals[idx].mean(axis=1)
    lo, hi = np.quantile(means, [alpha / 2.0, 1.0 - alpha / 2.0])
    return round(float(lo), 4), round(float(hi), 4)


def export_pca_3d_for_manim(
    latents: np.ndarray,
    states: np.ndarray,
    output_json: str | Path,
    max_points: int = 3000,
) -> Path:
    """Export 3D PCA manifold colored by Minecraft `(x, z, yaw)` for Manim 3Blue1Brown orbit."""
    n = latents.shape[0]
    step = max(1, n // max_points)
    x = latents[::step].astype(np.float64)
    s = states[::step].astype(np.float64)
    xc = x - x.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    coords_3d = (xc @ vt[:3].T).astype(np.float32)

    out = Path(output_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "num_points": int(coords_3d.shape[0]),
        "pca_xyz": np.round(coords_3d, 4).tolist(),
        "mc_x": np.round(s[:, 0], 3).tolist(),
        "mc_z": np.round(s[:, 2], 3).tolist(),
        "mc_yaw": np.round(s[:, 3], 2).tolist(),
    }
    out.write_text(json.dumps(payload), encoding="utf-8")
    return out


def plot_batchnorm_lie_and_ablation(
    history_sadl_on: List[Dict[str, Any]],
    history_sadl_off: List[Dict[str, Any]],
    save_path: str | Path,
    history_naive: Optional[List[Dict[str, Any]]] = None,
) -> Path:
    """Plot 'La Mentira de BatchNorm': pre-BN encoder effective rank `h` vs post-BN `z` across up to 3 arms."""
    _apply_dark_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)

    series = [
        (history_sadl_off, "SADL OFF (SIGReg only)", "#EF4444", "#FCA5A5"),
        (history_sadl_on, "SADL ON (Official zju3dv)", "#22C55E", "#86EFAC"),
    ]
    if history_naive:
        series.append((history_naive, "Naive No-Reg (Collapsed)", "#A855F7", "#D8B4FE"))

    for hist, label_prefix, col_h, col_z in series:
        if not hist:
            continue
        steps = [r["step"] for r in hist]
        rh = [r["eff_rank_h"] for r in hist]
        rz = [r["eff_rank_z"] for r in hist]
        ax1.plot(steps, rh, label=f"{label_prefix} — Encoder h (pre-BN)", color=col_h, linewidth=2.6)
        ax1.plot(steps, rz, label=f"{label_prefix} — Latent z (post-BN)", color=col_z, linestyle="--", linewidth=1.8)

        pred_mse = [r["forward_mse"] for r in hist]
        ax2.plot(steps, pred_mse, label=label_prefix, color=col_h, linewidth=2.4)

    ax1.set_xlabel("Optimizer Step")
    ax1.set_ylabel("Effective Rank (exp-entropy)")
    ax1.set_title("La Mentira de BatchNorm: Rango de h (pre-BN) vs. z (post-BN)", fontweight="bold")
    ax1.grid(True)
    ax1.legend(frameon=False, fontsize=8.5)

    ax2.set_xlabel("Optimizer Step")
    ax2.set_ylabel("Forward Prediction MSE")
    ax2.set_title("Dinámica Latente en Minecraft 3D (SADL ON vs. OFF)", fontweight="bold")
    ax2.grid(True)
    ax2.legend(frameon=False, fontsize=9)

    fig.tight_layout()
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=BG_COLOR)
    plt.close(fig)
    return out
