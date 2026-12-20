#!/usr/bin/env python3
"""Live dense 11x11 grid scan inside Minecraft 3D around a central obsidian pillar to render
a publication-grade full-arena Geodesic Heatmap: True A* vs SADL D_theta vs LeWM D_theta vs L2.
"""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

from mc_sadl_jepa.dynamic_arena import (
    AStarArenaPlanner,
    DynamicLayout,
    build_layout_commands,
    build_shell_commands,
    compute_canonical_goal_pose,
    minecraft_yaw_toward,
)
from mc_sadl_jepa.geodesic import load_geodesic_checkpoint, spearman_rank_corr
from mc_sadl_jepa.live_demo import load_sadl_export_model
from mc_sadl_jepa.mc_client import MinecraftBridgeClient
from mc_sadl_jepa.protocol import preprocess_pixels_uint8

BG = "#0F1115"
PANEL = "#161A22"
GRID = "#262D3D"
TEXT = "#F3F4F6"
MUTED = "#94A3B8"
GOLD = "#FACC15"


async def main() -> None:
    root = Path(__file__).resolve().parent.parent
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    pillar = (0, 0)  # central 2x2 obsidian pillar at [0..2, 0..2]
    tower = (6, 6)   # Gold Tower at [6..8, 6..8], center (7, 7)
    layout = DynamicLayout(
        layout_id=9999,
        tower_xz=tower,
        pillars=[pillar],
        lighting_tick=6000,
        canonical_goal_pose=compute_canonical_goal_pose(tower, [pillar], standoff=3.4) or (4.6, -60.0, 4.6, -45.0, 0.0),
    )
    astar = AStarArenaPlanner(layout, inflation=1)
    tcx, tcz = layout.tower_center

    c = MinecraftBridgeClient(timeout=12.0)
    await c.connect()
    try:
        for cmd in build_shell_commands():
            await c.command(cmd)
            await asyncio.sleep(0.03)
        for cmd in build_layout_commands(layout):
            await c.command(cmd)
            await asyncio.sleep(0.035)
        await asyncio.sleep(0.2)

        gx, gy, gz, gyaw, gp = layout.canonical_goal_pose
        await c.teleport(gx, gy, gz, gyaw, gp)
        await asyncio.sleep(0.15)
        goal_rgb = (await c.capture()).frame_rgb.copy()

        coords = np.linspace(-9.5, 9.5, 11)
        pts_xy, frames, true_geo, is_occ = [], [], [], []
        for x in coords:
            for z in coords:
                # Skip solid pillar and tower interiors
                if (-0.4 <= x <= 2.4 and -0.4 <= z <= 2.4) or (5.6 <= x <= 8.4 and 5.6 <= z <= 8.4):
                    continue
                gd = astar.geodesic_distance((float(x), float(z)), (gx, gz))
                if not math.isfinite(gd):
                    continue
                yaw = minecraft_yaw_toward(float(x), float(z), tcx, tcz)
                await c.teleport(float(x), -60.0, float(z), yaw, 0.0)
                await asyncio.sleep(0.06)
                cap = await c.capture()
                pts_xy.append((float(x), float(z)))
                frames.append(cap.frame_rgb)
                true_geo.append(gd)
                is_occ.append(astar.line_hits_pillar((float(x), float(z)), (tcx, tcz)))
    finally:
        await c.close()

    frames_np = np.stack(frames, axis=0)
    pts_np = np.asarray(pts_xy, dtype=np.float32)
    true_np = np.asarray(true_geo, dtype=np.float32)
    occ_mask = np.asarray(is_occ, dtype=bool)
    print(f"[grid_scan] Captured {len(frames_np)} grid cells ({int(occ_mask.sum())} occluded by central obsidian pillar)")

    results = {}
    for arm in ("sadl_on_v2", "sadl_off_v2"):
        model, _, _, dev = load_sadl_export_model(root / "exports_v2" / arm, root / "external" / "SADL", device=device)
        head, _ = load_geodesic_checkpoint(root / "exports_v2" / arm / "geodesic_head.pt", device=dev)
        with torch.inference_mode():
            gt = torch.from_numpy(preprocess_pixels_uint8(goal_rgb)).unsqueeze(0).unsqueeze(0).to(dev)
            zg = model.encode({"pixels": gt})["emb"][0, 0]
            zs = []
            for i in range(0, len(frames_np), 32):
                px = torch.from_numpy(preprocess_pixels_uint8(frames_np[i : i + 32])).to(dev).unsqueeze(1)
                zs.append(model.encode({"pixels": px})["emb"][:, 0])
            Z = torch.cat(zs, dim=0)
            zg_b = zg.unsqueeze(0).expand_as(Z)
            d_geo = head(Z, zg_b).cpu().numpy()
            d_l2 = torch.norm(Z - zg_b, dim=-1).cpu().numpy()
        results[arm] = {
            "d_geo": d_geo,
            "d_l2": d_l2,
            "rho_geo_all": spearman_rank_corr(d_geo, true_np),
            "rho_geo_occ": spearman_rank_corr(d_geo[occ_mask], true_np[occ_mask]),
            "rho_l2_all": spearman_rank_corr(d_l2, true_np),
            "rho_l2_occ": spearman_rank_corr(d_l2[occ_mask], true_np[occ_mask]),
        }
        print(f"[grid_scan] {arm}: D_theta rho={results[arm]['rho_geo_all']} (occ={results[arm]['rho_geo_occ']}) | L2 rho={results[arm]['rho_l2_all']} (occ={results[arm]['rho_l2_occ']})")

    # Render gorgeous 3-panel dense arena heatmap
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.4), dpi=180, facecolor=BG)
    panels = [
        ("True A* Geodesic Distance\n(Detours Around Obsidian Pillar)", true_np, "Ground Truth (blocks)"),
        (
            f"SADL ON v2 Learned D_θ(z_x, z_goal)\n(Grid ρ={results['sadl_on_v2']['rho_geo_all']:.3f} vs L2 {results['sadl_on_v2']['rho_l2_all']:.3f})",
            results["sadl_on_v2"]["d_geo"],
            "Predicted macro-steps",
        ),
        (
            f"LeWM (SADL OFF v2) Learned D_θ\n(Grid ρ={results['sadl_off_v2']['rho_geo_all']:.3f} vs L2 {results['sadl_off_v2']['rho_l2_all']:.3f})",
            results["sadl_off_v2"]["d_geo"],
            "Predicted macro-steps",
        ),
    ]
    for ax, (title, vals, cbar_lbl) in zip(axes, panels):
        ax.set_facecolor(PANEL)
        for sp in ax.spines.values():
            sp.set_color(GRID)
        tri = ax.tricontourf(pts_np[:, 0], pts_np[:, 1], vals, levels=16, cmap="magma_r", alpha=0.92)
        ax.scatter(pts_np[:, 0], pts_np[:, 1], c=vals, cmap="magma_r", s=26, edgecolors="#0F1115", linewidths=0.4)
        rect = patches.Rectangle((0.0, 0.0), 2.0, 2.0, facecolor="#1E1B4B", edgecolor="#A855F7", linewidth=2.4, zorder=6)
        ax.add_patch(rect)
        ax.text(1.0, 1.0, "PILLAR", color="#E9D5FF", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=7)
        ax.scatter([tcx], [tcz], marker="*", s=380, color=GOLD, edgecolors="#000000", linewidths=1.3, zorder=8)
        ax.set_xlim(-11, 11)
        ax.set_ylim(-11, 11)
        ax.set_aspect("equal")
        ax.set_title(title, color=TEXT, fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel("Minecraft X", color=MUTED)
        ax.set_ylabel("Minecraft Z", color=MUTED)
        ax.tick_params(colors=MUTED)
        cb = fig.colorbar(tri, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label(cbar_lbl, color=MUTED, fontsize=8.5)
        cb.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED)

    fig.suptitle("Dense 11×11 Live Minecraft Arena Scan: Latent Geodesic Distance D_θ Around Obsidian Pillar (Zero GPS)", color=TEXT, fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout()
    out_png = root / "data" / "fig_v2_geodesic_heatmap.png"
    fig.savefig(out_png, facecolor=BG)
    plt.close(fig)

    euclid_np = np.hypot(pts_np[:, 0] - gx, pts_np[:, 1] - gz)
    euclid_baseline = {
        "rho_all": spearman_rank_corr(euclid_np, true_np),
        "rho_occ": spearman_rank_corr(euclid_np[occ_mask], true_np[occ_mask]),
    }

    out_json = root / "data" / "logs" / "v2_geodesic_grid_scan.json"
    out_json.write_text(
        json.dumps(
            {
                "grid_cells": int(len(frames_np)),
                "occluded_cells": int(occ_mask.sum()),
                "euclidean_gps_baseline": euclid_baseline,
                "sadl_on_v2": {k: v for k, v in results["sadl_on_v2"].items() if not isinstance(v, np.ndarray)},
                "sadl_off_v2": {k: v for k, v in results["sadl_off_v2"].items() if not isinstance(v, np.ndarray)},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Saved dense heatmap {out_png} and {out_json}")


if __name__ == "__main__":
    asyncio.run(main())
