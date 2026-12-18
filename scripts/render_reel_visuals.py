#!/usr/bin/env python3
"""Render 3Blue1Brown-inspired 1080x1920 dark-mode reel visuals strictly from verified logs.

Inputs (downloaded from Colab Google Drive `exports/`):
  - `exports/sadl_on/history.json`, `exports/sadl_off/history.json`, `exports/naive_no_reg/history.json`
  - `exports/sadl_on/manim_pca_3d.json`, `exports/sadl_off/manim_pca_3d.json`
  - `exports/all_arms_summary.json`

Outputs (1080x1920, 30fps, H.264 CRF 12, respecting IG/TikTok safe zones y=230..1440, x=60..850):
  - `outputs/anim_batchnorm_lie.mp4`  — Animated curve reveal of h (pre-BN) vs z (post-BN) effective rank
  - `outputs/anim_latent_map_3d.mp4`  — Rotating 3D latent arena manifold colored by ground-truth Minecraft (x, z)
  - `outputs/scoreboard_verified.png` — Clean dark-mode summary card of verified numbers only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BG = "#0F1115"
PANEL = "#161A22"
GRID = "#262D3D"
TEXT = "#F3F4F6"
MUTED = "#94A3B8"
GREEN = "#22C55E"
GREEN_LIGHT = "#86EFAC"
RED = "#EF4444"
RED_LIGHT = "#FCA5A5"
CYAN = "#38BDF8"
SLATE = "#64748B"


def _encode_frames_to_mp4(frame_dir: Path, output_mp4: Path, fps: int = 30) -> None:
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frame_dir / "frame_%04d.png"),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "12",
        "-preset",
        "slow",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def render_batchnorm_lie_animation(export_root: Path, output_mp4: Path, fps: int = 30, seconds: float = 7.0) -> None:
    h_on = json.loads((export_root / "sadl_on" / "history.json").read_text(encoding="utf-8"))
    h_off = json.loads((export_root / "sadl_off" / "history.json").read_text(encoding="utf-8"))
    h_naive_p = export_root / "naive_no_reg" / "history.json"
    h_naive = json.loads(h_naive_p.read_text(encoding="utf-8")) if h_naive_p.exists() else []

    max_step = max([r["step"] for r in h_on] + [r["step"] for r in h_off])
    max_rank = max(
        [r["eff_rank_h"] for r in h_on + h_off]
        + [r["eff_rank_z"] for r in h_on + h_off]
        + [20.0]
    )

    n_frames = int(fps * seconds)
    reveal_frames = int(n_frames * 0.72)

    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for fi in range(n_frames):
            prog = min(1.0, fi / max(1, reveal_frames - 1))
            # Smooth ease-out cubic
            eased = 1.0 - (1.0 - prog) ** 3
            cur_step = max(1, int(round(eased * max_step)))

            fig = plt.figure(figsize=(10.8, 19.2), dpi=100, facecolor=BG)
            # Respect IG safe zone: top y=230px (0.12), bottom y=1440px (0.25 from bottom), right margin 230px
            ax = fig.add_axes([0.09, 0.30, 0.73, 0.44], facecolor=PANEL)
            for spine in ax.spines.values():
                spine.set_color(GRID)
                spine.set_linewidth(1.5)

            def _plot_series(hist: List[Dict[str, Any]], key: str, color: str, label: str, ls: str = "-", lw: float = 3.2):
                pts = [r for r in hist if r["step"] <= cur_step]
                if not pts:
                    return
                xs = [r["step"] for r in pts]
                ys = [r[key] for r in pts]
                ax.plot(xs, ys, color=color, linestyle=ls, linewidth=lw, label=label)
                ax.scatter([xs[-1]], [ys[-1]], color=color, s=64, zorder=5)

            if h_naive:
                _plot_series(h_naive, "eff_rank_h", SLATE, "Naive JEPA (sin reg) — h", lw=2.4)
            _plot_series(h_off, "eff_rank_z", RED_LIGHT, "SADL OFF — z (post-BN)", ls="--", lw=2.2)
            _plot_series(h_off, "eff_rank_h", RED, "SADL OFF — h (pre-BN)", lw=3.6)
            _plot_series(h_on, "eff_rank_z", GREEN_LIGHT, "SADL ON — z (post-BN)", ls="--", lw=2.2)
            _plot_series(h_on, "eff_rank_h", GREEN, "SADL ON — h (pre-BN)", lw=3.8)

            ax.set_xlim(0, max_step * 1.03)
            ax.set_ylim(0, max_rank * 1.12)
            ax.grid(True, color=GRID, linestyle="--", alpha=0.6)
            ax.tick_params(colors=MUTED, labelsize=14)
            ax.set_xlabel("Training step (A100, Minecraft 3D)", color=TEXT, fontsize=16, labelpad=10)
            ax.set_ylabel("Effective Rank (capacidad real)", color=TEXT, fontsize=16, labelpad=10)
            ax.legend(loc="lower right", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=12.5, labelcolor=TEXT)

            fig.text(0.09, 0.815, "LA MENTIRA DEL BATCHNORM", color=TEXT, fontsize=30, fontweight="bold")
            fig.text(
                0.09,
                0.785,
                "Rango efectivo real del encoder (h) vs. proyector (z) en Minecraft 3D",
                color=MUTED,
                fontsize=16,
            )
            fig.text(
                0.09,
                0.755,
                f"Paso {cur_step:,} / {max_step:,}  |  Datos verificados de zju3dv/SADL",
                color=CYAN,
                fontsize=15,
                fontweight="bold",
            )

            fig.savefig(tdir / f"frame_{fi:04d}.png", facecolor=BG)
            plt.close(fig)

        _encode_frames_to_mp4(tdir, output_mp4, fps=fps)
    print(f"[OK] Rendered {output_mp4}")


def render_latent_map_3d_animation(export_root: Path, output_mp4: Path, fps: int = 30, seconds: float = 8.0) -> None:
    pca_on = json.loads((export_root / "sadl_on" / "manim_pca_3d.json").read_text(encoding="utf-8"))
    summary_p = export_root / "sadl_on" / "eval_summary.json"
    summary = json.loads(summary_p.read_text(encoding="utf-8")) if summary_p.exists() else {}

    pts = np.asarray(pca_on["pca_xyz"], dtype=np.float32)
    mc_x = np.asarray(pca_on["mc_x"], dtype=np.float32)
    mc_z = np.asarray(pca_on["mc_z"], dtype=np.float32)
    # Color continuously by angular bearing inside the Minecraft arena (no GPS was seen in training!)
    angle_hue = np.arctan2(mc_z, mc_x)

    r2 = summary.get("linear_probe_r2", {})
    r2_x = r2.get("x")
    r2_z = r2.get("z")
    r2_yaw = 0.5 * (r2["sin_yaw"] + r2["cos_yaw"]) if ("sin_yaw" in r2 and "cos_yaw" in r2) else None
    subtitle = (
        f"Probe z sin GPS: R²(yaw)={r2_yaw:.2f} | R²(x)={r2_x:.2f} | R²(z)={r2_z:.2f}"
        if (r2_yaw is not None and r2_x is not None and r2_z is not None)
        else "Espacio latente 3D (PCA) coloreado por posición real en Minecraft"
    )

    n_frames = int(fps * seconds)
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        for fi in range(n_frames):
            azim = -60.0 + 360.0 * (fi / n_frames)
            elev = 22.0 + 8.0 * np.sin(2.0 * np.pi * fi / n_frames)

            fig = plt.figure(figsize=(10.8, 19.2), dpi=100, facecolor=BG)
            ax = fig.add_axes([0.04, 0.28, 0.78, 0.48], projection="3d", facecolor=BG)
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                pts[:, 2],
                c=angle_hue,
                cmap="turbo",
                s=18,
                alpha=0.88,
                edgecolors="none",
            )
            ax.view_init(elev=elev, azim=azim)
            ax.set_facecolor(BG)
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.pane.fill = False
                axis.pane.set_edgecolor(GRID)
                axis._axinfo["grid"]["color"] = GRID
            ax.tick_params(colors=MUTED, labelsize=10)
            ax.set_xlabel("PC 1", color=MUTED, fontsize=12)
            ax.set_ylabel("PC 2", color=MUTED, fontsize=12)
            ax.set_zlabel("PC 3", color=MUTED, fontsize=12)

            fig.text(0.08, 0.815, "MAPA MENTAL 3D SIN GPS", color=TEXT, fontsize=30, fontweight="bold")
            fig.text(
                0.08,
                0.785,
                "Nube de latentes JEPA (SADL ON) — color = posición real en la arena",
                color=MUTED,
                fontsize=15.5,
            )
            fig.text(0.08, 0.755, subtitle, color=GREEN, fontsize=16, fontweight="bold")

            fig.savefig(tdir / f"frame_{fi:04d}.png", facecolor=BG)
            plt.close(fig)

        _encode_frames_to_mp4(tdir, output_mp4, fps=fps)
    print(f"[OK] Rendered {output_mp4}")


def render_verified_scoreboard(export_root: Path, output_png: Path) -> None:
    summary = json.loads((export_root / "all_arms_summary.json").read_text(encoding="utf-8"))
    arms = ["sadl_on", "sadl_off", "naive_no_reg"]
    labels = {"sadl_on": "SADL ON (Oficial)", "sadl_off": "SADL OFF (LeWM)", "naive_no_reg": "Naive (Sin Reg)"}

    fig = plt.figure(figsize=(10.8, 19.2), dpi=100, facecolor=BG)
    fig.text(0.08, 0.82, "RESULTADOS VERIFICADOS", color=TEXT, fontsize=31, fontweight="bold")
    fig.text(0.08, 0.79, "Minecraft Java 3D · 36,150 frames · Split estricto por episodio", color=MUTED, fontsize=15)

    y = 0.71
    for arm in arms:
        if arm not in summary:
            continue
        s = summary[arm]
        col = GREEN if arm == "sadl_on" else (RED if arm == "sadl_off" else SLATE)
        p = s["linear_probe_r2"]
        ph = s.get("linear_probe_r2_h_pre_bn", {})
        fig.text(0.08, y, labels[arm], color=col, fontsize=22, fontweight="bold")
        fig.text(
            0.08,
            y - 0.032,
            f"Eff. Rank h={s['val_eff_rank_h']}  |  z={s['val_eff_rank_z']}  |  Rollout MSE={s['rollout_mse_k1']} (copy={s['copy_last_baseline_mse']})",
            color=TEXT,
            fontsize=14,
        )
        fig.text(
            0.08,
            y - 0.060,
            f"Probe z: R²(x)={p['x']}  R²(z)={p['z']}  |  /tp AUROC={s['tp_glitch_auroc']}  TPR@5%={s['tp_glitch_tpr_at_5pct']}",
            color=MUTED,
            fontsize=13.5,
        )
        if ph:
            fig.text(
                0.08,
                y - 0.084,
                f"Probe h (pre-BN): R²(x)={ph['x']}  R²(z)={ph['z']}",
                color=CYAN,
                fontsize=13,
            )
        y -= 0.145

    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, facecolor=BG)
    plt.close(fig)
    print(f"[OK] Saved {output_png}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 1080x1920 reel animations from Colab exports")
    parser.add_argument("--exports", default="exports")
    parser.add_argument("--out", default="outputs")
    args = parser.parse_args()

    exp = Path(args.exports)
    out = Path(args.out)
    render_batchnorm_lie_animation(exp, out / "anim_batchnorm_lie.mp4")
    render_latent_map_3d_animation(exp, out / "anim_latent_map_3d.mp4")
    if (exp / "all_arms_summary.json").exists():
        render_verified_scoreboard(exp, out / "scoreboard_verified.png")


if __name__ == "__main__":
    main()
