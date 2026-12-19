#!/usr/bin/env python3
"""Render publication-grade v2 dark-mode hero figures from Colab exports & live benchmarks:
  1. `data/fig_v2_geodesic_heatmap.png` — True A* Geodesic vs Learned SADL D_theta vs LeWM D_theta
     curving around an obsidian pillar on a held-out validation layout (plus dense live grid scan if present).
  2. `data/fig_v2_rank_and_high_dof.png` — Covariance + Scale-Invariant Correlation Effective Rank
     and High-DOF Probes (Steve pose, Moved Gold Tower, Pillar Count, Lighting).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

BG = "#0F1115"
PANEL = "#161A22"
GRID = "#262D3D"
TEXT = "#F3F4F6"
MUTED = "#94A3B8"
GREEN = "#22C55E"
RED = "#EF4444"
CYAN = "#38BDF8"
GOLD = "#FACC15"
SLATE = "#64748B"


def render_rank_and_high_dof_figure(v2_summary: Dict[str, Any], save_path: Path) -> None:
    rv = v2_summary["untrained_random_vit_probes"]
    on = v2_summary["arms"]["sadl_on_v2"]
    off = v2_summary["arms"]["sadl_off_v2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.6), dpi=180, facecolor=BG)
    for ax in (ax1, ax2):
        ax.set_facecolor(PANEL)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.tick_params(colors=TEXT, labelsize=10)
        ax.grid(True, axis="y", color=GRID, linestyle="--", alpha=0.55)

    # Panel 1: Covariance vs Scale-Invariant Correlation Effective Rank (h pre-BN vs z post-BN)
    cats = ["Cov Rank h\n(pre-BN)", "Corr Rank h\n(scale-invar)", "Cov Rank z\n(post-BN)", "Corr Rank z\n(scale-invar)"]
    x = np.arange(len(cats))
    w = 0.34
    vals_off = [off["cov_eff_rank_h"], off["corr_eff_rank_h"], off["cov_eff_rank_z"], off["corr_eff_rank_z"]]
    vals_on = [on["cov_eff_rank_h"], on["corr_eff_rank_h"], on["cov_eff_rank_z"], on["corr_eff_rank_z"]]
    b1 = ax1.bar(x - w / 2, vals_off, w, label="LeWM (SADL OFF)", color=RED, alpha=0.88)
    b2 = ax1.bar(x + w / 2, vals_on, w, label="SADL ON (Official)", color=GREEN, alpha=0.92)
    # Add unbiased leave-one-episode-out jackknife 95% CI error bars on pre-BN h ranks
    err_off = [
        (off["cov_eff_rank_h_ci95"][1] - off["cov_eff_rank_h_ci95"][0]) / 2.0,
        (off["corr_eff_rank_h_ci95"][1] - off["corr_eff_rank_h_ci95"][0]) / 2.0,
    ]
    err_on = [
        (on["cov_eff_rank_h_ci95"][1] - on["cov_eff_rank_h_ci95"][0]) / 2.0,
        (on["corr_eff_rank_h_ci95"][1] - on["corr_eff_rank_h_ci95"][0]) / 2.0,
    ]
    ax1.errorbar(x[:2] - w / 2, vals_off[:2], yerr=err_off, fmt="none", ecolor=TEXT, elinewidth=1.4, capsize=4)
    ax1.errorbar(x[:2] + w / 2, vals_on[:2], yerr=err_on, fmt="none", ecolor=TEXT, elinewidth=1.4, capsize=4)
    for bars in (b1, b2):
        for idx_b, bar in enumerate(bars):
            h = bar.get_height()
            pad = 2.2 if (idx_b < 2 and bars is b2) else (1.0 if idx_b < 2 else 0.5)
            ax1.text(bar.get_x() + bar.get_width() / 2, h + pad, f"{h:.1f}", ha="center", va="bottom", color=TEXT, fontsize=9, fontweight="bold")
    ax1.set_ylim(0, max(vals_on) + 5.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, color=TEXT, fontsize=9.5)
    ax1.set_ylabel("Effective Rank (exp-entropy)", color=TEXT)
    ax1.set_title("Dynamic v2: Covariance vs Scale-Invariant Correlation Rank", color=TEXT, fontweight="bold", pad=10)
    ax1.legend(frameon=False, labelcolor=TEXT)

    # Panel 2: High-DOF Episode-Disjoint Probes (h pre-BN)
    p_keys = ["steve_yaw", "steve_x", "steve_z", "tower_x", "tower_z", "lighting_acc"]
    p_labels = ["Steve\nyaw", "Steve\nx", "Steve\nz", "Moved\nTower x", "Moved\nTower z", "Lighting\n3-cls Acc"]
    xp = np.arange(len(p_keys))
    wp = 0.26
    v_rv = [rv[k] for k in p_keys]
    v_off = [off["high_dof_probes_h"][k] for k in p_keys]
    v_on = [on["high_dof_probes_h"][k] for k in p_keys]
    ax2.bar(xp - wp, v_rv, wp, label="Untrained ViT", color=SLATE, alpha=0.85)
    ax2.bar(xp, v_off, wp, label="LeWM (h pre-BN)", color=RED, alpha=0.88)
    ax2.bar(xp + wp, v_on, wp, label="SADL ON (h pre-BN)", color=GREEN, alpha=0.92)
    ax2.set_xticks(xp)
    ax2.set_xticklabels(p_labels, color=TEXT, fontsize=9)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_ylabel("Held-Out R² / 3-Class Acc", color=TEXT)
    ax2.set_title("High-DOF Probes (Zero-GPS Pose, Moved Tower & Lighting)", color=TEXT, fontweight="bold", pad=10)
    ax2.legend(frameon=False, labelcolor=TEXT)

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, facecolor=BG)
    plt.close(fig)
    print(f"[OK] Saved {save_path}")


def render_geodesic_heatmap_figure(
    samples_on: Dict[str, Any],
    samples_off: Dict[str, Any],
    v2_summary: Dict[str, Any],
    save_path: Path,
) -> None:
    # Pick held-out episode with most occluded detour points for sharpest visualization
    best_ep = max(
        samples_on.keys(),
        key=lambda k: sum(1 for pt in samples_on[k]["points"] if pt[5] == 1),
    )
    ep_on = samples_on[best_ep]
    ep_off = samples_off[best_ep]
    pts_on = np.asarray(ep_on["points"], dtype=np.float32)  # [x, z, astar, euclid, d_pred, hit]
    pts_off = np.asarray(ep_off["points"], dtype=np.float32)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=180, facecolor=BG)
    panels = [
        ("True A* Geodesic Path\n(Around Obsidian Pillars)", pts_on[:, 2], "Ground Truth (blocks)"),
        (
            f"SADL ON Learned D_θ(z_x, z_goal)\n(Spearman ρ={v2_summary['arms']['sadl_on_v2']['geodesic_spearman_overall']:.3f}, occ={v2_summary['arms']['sadl_on_v2']['geodesic_spearman_occluded_detour']:.3f})",
            pts_on[:, 4],
            "Predicted macro-steps",
        ),
        (
            f"LeWM (SADL OFF) Learned D_θ\n(Spearman ρ={v2_summary['arms']['sadl_off_v2']['geodesic_spearman_overall']:.3f}, occ={v2_summary['arms']['sadl_off_v2']['geodesic_spearman_occluded_detour']:.3f})",
            pts_off[:, 4],
            "Predicted macro-steps",
        ),
    ]

    tcx, tcz = ep_on["tower_center"]
    for ax, (title, vals, cbar_lbl) in zip(axes, panels):
        ax.set_facecolor(PANEL)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        sc = ax.scatter(pts_on[:, 0], pts_on[:, 1], c=vals, cmap="magma_r", s=52, edgecolors="none", alpha=0.92)
        for px, pz in ep_on["pillars"]:
            rect = patches.Rectangle((px - 1.0, pz - 1.0), 2.0, 2.0, facecolor="#1E1B4B", edgecolor="#A855F7", linewidth=2.0, zorder=5)
            ax.add_patch(rect)
        ax.scatter([tcx], [tcz], marker="*", s=340, color=GOLD, edgecolors="#000000", linewidths=1.2, zorder=6, label="Moved Gold Tower")
        ax.set_xlim(-12, 12)
        ax.set_ylim(-12, 12)
        ax.set_aspect("equal")
        ax.set_title(title, color=TEXT, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Minecraft X", color=MUTED)
        ax.set_ylabel("Minecraft Z", color=MUTED)
        ax.tick_params(colors=MUTED)
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(cbar_lbl, color=MUTED, fontsize=8.5)
        cb.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED)

    fig.suptitle(f"Held-Out Episode #{best_ep}: Latent Geodesic Distance D_θ Curving Around Obsidian Obstacles (Zero GPS)", color=TEXT, fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, facecolor=BG)
    plt.close(fig)
    print(f"[OK] Saved {save_path}")


def render_live_benchmark_figure(live_bench: Dict[str, Any], save_path: Path) -> None:
    p = live_bench["paired_sadl_vs_lewm"]
    t_on = np.array([t["final_tower_dist_blocks"] for t in p["arms"]["sadl_on_v2"]["trials"]], dtype=np.float64)
    t_off = np.array([t["final_tower_dist_blocks"] for t in p["arms"]["sadl_off_v2"]["trials"]], dtype=np.float64)
    perm_p = float(p["paired_final_dist_permutation_p"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), dpi=180, facecolor=BG)
    for ax in (ax1, ax2):
        ax.set_facecolor(PANEL)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.tick_params(colors=TEXT, labelsize=10)
        ax.grid(True, axis="y", color=GRID, linestyle="--", alpha=0.55)

    bp = ax1.boxplot(
        [t_on, t_off],
        positions=[0, 1],
        widths=0.42,
        patch_artist=True,
        medianprops=dict(color=GOLD, linewidth=2.4),
        whiskerprops=dict(color=MUTED),
        capprops=dict(color=MUTED),
        flierprops=dict(marker="o", markerfacecolor=MUTED, markersize=4),
    )
    bp["boxes"][0].set_facecolor(GREEN)
    bp["boxes"][0].set_alpha(0.45)
    bp["boxes"][1].set_facecolor(RED)
    bp["boxes"][1].set_alpha(0.45)
    rng_j = np.random.default_rng(7)
    ax1.scatter(0 + rng_j.uniform(-0.1, 0.1, len(t_on)), t_on, color=GREEN, s=36, alpha=0.9, zorder=5, edgecolors=BG, linewidths=0.5)
    ax1.scatter(1 + rng_j.uniform(-0.1, 0.1, len(t_off)), t_off, color=RED, s=36, alpha=0.9, zorder=5, edgecolors=BG, linewidths=0.5)
    ax1.axhline(4.5, color=GOLD, linestyle="--", linewidth=1.5, label="Success zone (≤ 4.5 blk)")
    ax1.set_ylim(0, 29.0)
    ax1.set_xticks([0, 1])
    ax1.set_xticklabels(
        [
            f"SADL ON v2\n({p['arms']['sadl_on_v2']['final_success_count']}/24 parked, med {np.median(t_on):.2f} blk)",
            f"LeWM v2 (SADL OFF)\n({p['arms']['sadl_off_v2']['final_success_count']}/24 parked, med {np.median(t_off):.2f} blk)",
        ],
        color=TEXT,
        fontsize=9.5,
    )
    ax1.set_ylabel("Final Distance to Gold Tower (blocks)", color=TEXT)
    ax1.set_title(
        f"Paired n=24 Unseen Dynamic Layouts (Zero GPS)\nMcNemar p={p['mcnemar_exact_p']:.2f} | SADL closer {int((t_on < t_off).sum())}/24 (exact perm p={perm_p:.4f})",
        color=TEXT,
        fontweight="bold",
        pad=10,
    )
    ax1.legend(frameon=False, labelcolor=TEXT, loc="upper left")

    ab = live_bench["controller_ablations"]
    modes = ["intact_direct", "cem_cold", "policy_no_brake", "policy_brake"]
    mlbls = ["INTACT Direct\n(Short-Horizon)", "ARPredictor\n+ D_θ CEM", "Frozen-JEPA\nBC (No Brake)", "Frozen-JEPA\nBC + Brake"]
    rates = [ab[m]["final_success_rate"] * 100.0 for m in modes]
    meds = [ab[m]["median_final_tower_dist_blocks"] for m in modes]
    cols = [SLATE, "#A855F7", CYAN, GREEN]
    xb = np.arange(len(modes))
    bars = ax2.bar(xb, rates, width=0.52, color=cols, alpha=0.9)
    for bar, r_val, med_v, m in zip(bars, rates, meds, modes):
        cnt = ab[m]["final_success_count"]
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            r_val + 2.0,
            f"{cnt}/12 ({r_val:.1f}%)\nmed {med_v:.1f} blk",
            ha="center",
            va="bottom",
            color=TEXT,
            fontsize=8.8,
            fontweight="bold",
        )
    ax2.set_xticks(xb)
    ax2.set_xticklabels(mlbls, color=TEXT, fontsize=9)
    ax2.set_ylim(0, 62)
    ax2.set_ylabel("Final Parked Success Rate (%)", color=TEXT)
    ax2.set_title(
        "Controller Ablation on n=12 Paired Unseen Layouts\n(1–3 Obsidian Pillars + Randomized Gold Towers)",
        color=TEXT,
        fontweight="bold",
        pad=10,
    )

    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, facecolor=BG)
    plt.close(fig)
    print(f"[OK] Saved {save_path}")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    exp_v2 = root / "exports_v2"
    sum_path = exp_v2 / "v2_all_arms_summary.json"
    if not sum_path.exists():
        sum_path = root / "data" / "logs" / "v2_all_arms_summary.json"
    v2_summary = json.loads(sum_path.read_text(encoding="utf-8"))
    render_rank_and_high_dof_figure(v2_summary, root / "data" / "fig_v2_rank_and_high_dof.png")

    s_on = exp_v2 / "sadl_on_v2" / "geodesic_val_samples.json"
    s_off = exp_v2 / "sadl_off_v2" / "geodesic_val_samples.json"
    dense_grid_json = root / "data" / "logs" / "v2_geodesic_grid_scan.json"
    if s_on.exists() and s_off.exists() and not dense_grid_json.exists():
        render_geodesic_heatmap_figure(
            json.loads(s_on.read_text(encoding="utf-8")),
            json.loads(s_off.read_text(encoding="utf-8")),
            v2_summary,
            root / "data" / "fig_v2_geodesic_heatmap.png",
        )

    live_path = root / "data" / "logs" / "v2_live_benchmark.json"
    if live_path.exists():
        render_live_benchmark_figure(
            json.loads(live_path.read_text(encoding="utf-8")),
            root / "data" / "fig_v2_live_benchmark.png",
        )


if __name__ == "__main__":
    main()
