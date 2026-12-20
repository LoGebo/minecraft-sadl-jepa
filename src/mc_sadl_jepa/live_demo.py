"""Local macOS MPS/CPU inference engine & HUD MP4 recorder for official `zju3dv/SADL` checkpoints.

Supports:
  1. `goal` mode: Zero-search INTACT Direct visual goal-reaching live inside real 3D Minecraft
     (plus matched random-action baseline trials for honest comparison).
  2. `surprise` mode: Empirical p-value calibrated live physics surprise meter
     (`||predict(z_hist, a_hist) - z_{t+1}||^2 / d`), calibrated over normal walking before
     injecting `/tp`, `/summon tnt`, or sudden block spawns.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .collect import SmoothExplorationPolicy
from .mc_client import MinecraftBridgeClient, MockMinecraftArenaClient, StepResult
from .protocol import (
    ACTION_DIM_RAW,
    ActionStats,
    ArenaBounds,
    clip_raw_action,
    preprocess_pixels_uint8,
)


def synchronize_device(device: str) -> None:
    """Block until queued GPU kernels complete so wall-clock timings are exact."""
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device == "mps" and hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.synchronize()


@dataclass
class SurpriseCalibrator:
    """Empirical null distribution calibrator turning raw latent MSE into z-scores & p-values."""

    null_residuals: np.ndarray  # sorted 1D float32 array of normal-walking latent residuals

    @property
    def mean(self) -> float:
        return float(np.mean(self.null_residuals))

    @property
    def std(self) -> float:
        return float(max(np.std(self.null_residuals), 1e-6))

    def score(self, residual: float) -> Tuple[float, float]:
        """Return (z_score, empirical_p_value) with Laplace (+1) smoothing so p never hits 0."""
        z = (float(residual) - self.mean) / self.std
        n = len(self.null_residuals)
        # Count null samples >= observed residual (right-tail test)
        idx = int(np.searchsorted(self.null_residuals, float(residual), side="left"))
        exceed = n - idx
        p_val = float((exceed + 1) / (n + 1))
        return z, p_val

    def threshold_at_alpha(self, alpha: float = 0.05) -> float:
        return float(np.quantile(self.null_residuals, 1.0 - alpha))

    @classmethod
    def fit(cls, residuals: List[float]) -> "SurpriseCalibrator":
        arr = np.sort(np.asarray(residuals, dtype=np.float32))
        if len(arr) < 10:
            raise ValueError(f"Need at least 10 calibration residuals, got {len(arr)}")
        return cls(null_residuals=arr)


def load_sadl_export_model(
    export_dir: str | Path,
    sadl_repo_dir: str | Path,
    device: Optional[str] = None,
) -> Tuple[Any, Dict[str, Any], ActionStats, str]:
    """Load an exported `zju3dv/SADL` model (`weights.pt`, `config.json`, `action_stats.json`)
    using the EXACT unmodified classes from `zju3dv/SADL/src/model`.
    """
    import torch
    from transformers import ViTConfig, ViTModel

    exp = Path(export_dir)
    repo_model_dir = Path(sadl_repo_dir) / "src" / "model"
    if not repo_model_dir.exists():
        raise FileNotFoundError(
            f"Official zju3dv/SADL repo not found at {repo_model_dir}. "
            f"Run: git clone https://github.com/zju3dv/SADL.git {sadl_repo_dir}"
        )
    if str(repo_model_dir) not in sys.path:
        sys.path.insert(0, str(repo_model_dir))

    from jepa import JEPA
    from module import ARPredictor, Embedder, IntentActionActor, MLP

    cfg = json.loads((exp / "config.json").read_text(encoding="utf-8"))
    expected_sha = cfg.get("sadl_commit_sha")
    if expected_sha:
        try:
            local_sha = (
                subprocess.check_output(["git", "-C", str(sadl_repo_dir), "rev-parse", "HEAD"], stderr=subprocess.DEVNULL)
                .decode()
                .strip()
            )
            if local_sha != expected_sha:
                raise RuntimeError(
                    f"zju3dv/SADL commit mismatch: checkpoint trained on {expected_sha}, "
                    f"but local {sadl_repo_dir} is at {local_sha}."
                )
        except (subprocess.CalledProcessError, FileNotFoundError) as exc:
            import warnings

            warnings.warn(
                f"Could not verify zju3dv/SADL commit SHA at {sadl_repo_dir} (expected {expected_sha}): {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
    stats = ActionStats.load(exp / "action_stats.json")

    if device is None:
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"

    embed_dim = int(cfg["embed_dim"])
    img_size = int(cfg["img_size"])
    history_size = int(cfg["history_size"])
    action_dim = stats.action_dim

    vit_cfg = ViTConfig(
        image_size=img_size,
        patch_size=int(cfg.get("patch_size", 14)),
        num_channels=3,
        hidden_size=embed_dim,
        num_hidden_layers=int(cfg.get("encoder_layers", 12)),
        num_attention_heads=int(cfg.get("encoder_heads", 3)),
        intermediate_size=embed_dim * 4,
    )
    encoder = ViTModel(vit_cfg, add_pooling_layer=False)

    predictor = ARPredictor(
        num_frames=history_size,
        input_dim=embed_dim,
        hidden_dim=embed_dim,
        output_dim=embed_dim,
        depth=int(cfg.get("predictor_depth", 6)),
        heads=int(cfg.get("predictor_heads", 16)),
        mlp_dim=int(cfg.get("predictor_mlp_dim", 2048)),
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
    )
    action_encoder = Embedder(input_dim=action_dim, emb_dim=embed_dim)
    projector = MLP(
        input_dim=embed_dim,
        output_dim=embed_dim,
        hidden_dim=int(cfg.get("projector_hidden_dim", 2048)),
        norm_fn=torch.nn.BatchNorm1d,
    )
    pred_proj = MLP(
        input_dim=embed_dim,
        output_dim=embed_dim,
        hidden_dim=int(cfg.get("projector_hidden_dim", 2048)),
        norm_fn=None,
    )
    intent_actor = IntentActionActor(
        embed_dim=embed_dim,
        action_emb_dim=embed_dim,
        action_dim=action_dim,
        hidden_dim=int(cfg.get("actor_hidden_dim", 1024)),
        depth=int(cfg.get("actor_depth", 3)),
        dropout=0.0,
        feature_layout="four_slot",
    )

    model = JEPA(
        encoder=encoder,
        predictor=predictor,
        action_encoder=action_encoder,
        projector=projector,
        pred_proj=pred_proj,
        intent_actor=intent_actor,
        intent_mode="goal_displacement",
        predict_residual=False,
        actor_warmstart=True,
        encoder_sdpa_layers="all_math",
        predictor_sdpa_backend="math",
    )
    state_dict = torch.load(exp / "weights.pt", map_location="cpu")
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model, cfg, stats, device


def _load_font(size: int) -> ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def render_hud_frame(
    cur_rgb: np.ndarray,
    title: str,
    step_idx: int,
    action_raw: np.ndarray,
    surprise_history: List[float],
    p_value: Optional[float] = None,
    p_alert_threshold: float = 0.01,
    goal_rgb: Optional[np.ndarray] = None,
    latent_dist: Optional[float] = None,
    event_banner: str = "",
) -> np.ndarray:
    """Render a clean 720x960 dark-mode frame with telemetry HUD."""
    w = 720
    top_h = 88
    main_h = 540
    bot_h = 250
    canvas = Image.new("RGB", (w, top_h + main_h + bot_h), (15, 17, 21))

    main_img = Image.fromarray(cur_rgb).resize((w, main_h), resample=Image.Resampling.BILINEAR)
    canvas.paste(main_img, (0, top_h))

    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(22)
    f_med = _load_font(18)
    f_sm = _load_font(15)

    draw.text((18, 14), title, fill=(243, 244, 246), font=f_title)
    draw.text(
        (18, 48),
        f"Step {step_idx:04d}  |  fwd={action_raw[0]:+.2f}  str={action_raw[1]:+.2f}  dyaw={action_raw[2]:+.1f}°",
        fill=(148, 163, 184),
        font=f_sm,
    )

    if goal_rgb is not None:
        g_size = 152
        g_img = Image.fromarray(goal_rgb).resize((g_size, g_size), resample=Image.Resampling.BILINEAR)
        gx, gy = w - g_size - 16, top_h + 16
        draw.rectangle([gx - 3, gy - 3, gx + g_size + 3, gy + g_size + 3], fill=(56, 189, 248))
        canvas.paste(g_img, (gx, gy))
        draw.rectangle([gx, gy + g_size - 24, gx + g_size, gy + g_size], fill=(15, 17, 21))
        draw.text((gx + 8, gy + g_size - 21), "META (OBJETIVO)", fill=(56, 189, 248), font=f_sm)

    if event_banner:
        draw.rounded_rectangle([18, top_h + 16, 360, top_h + 56], radius=8, fill=(239, 68, 68))
        draw.text((30, top_h + 26), event_banner, fill=(255, 255, 255), font=f_med)

    # Bottom panel: live surprise or latent-distance trace
    y0 = top_h + main_h + 14
    if p_value is not None:
        alert = p_value <= p_alert_threshold
        col = (239, 68, 68) if alert else (34, 197, 94)
        status = "ANOMALÍA DETECTADA" if alert else "FÍSICA NORMAL"
        draw.text((18, y0), f"SORPRESA LATENTE (p = {p_value:.4f}) — {status}", fill=col, font=f_med)
    elif latent_dist is not None:
        draw.text((18, y0), f"DISTANCIA LATENTE A META: {latent_dist:.3f}", fill=(56, 189, 248), font=f_med)

    # Sparkline box
    bx0, by0, bx1, by1 = 18, y0 + 34, w - 18, top_h + main_h + bot_h - 18
    draw.rounded_rectangle([bx0, by0, bx1, by1], radius=8, fill=(22, 26, 34), outline=(42, 49, 64))
    if len(surprise_history) >= 2:
        vals = surprise_history[-120:]
        vmin = min(vals)
        vmax = max(max(vals), vmin + 1e-4)
        pts = []
        for i, v in enumerate(vals):
            px = bx0 + 10 + int((bx1 - bx0 - 20) * i / max(1, len(vals) - 1))
            py = by1 - 12 - int((by1 - by0 - 24) * (v - vmin) / (vmax - vmin))
            pts.append((px, py))
        line_col = (239, 68, 68) if (p_value is not None and p_value <= p_alert_threshold) else (56, 189, 248)
        draw.line(pts, fill=line_col, width=3)

    return np.asarray(canvas)


async def run_live_goal_demo(
    export_dir: str | Path,
    sadl_repo_dir: str | Path,
    goal_image_path: str | Path,
    output_mp4: str | Path = "outputs/live_goal_demo.mp4",
    uri: str = "ws://127.0.0.1:8765",
    max_chunks: int = 40,
    horizon: int = 5,
    execute_steps_per_replan: int = 3,
    use_mock: bool = False,
    bounds: Optional[ArenaBounds] = None,
    start_pose: Optional[Tuple[float, float, float, float, float]] = None,
    target_xz: Optional[Tuple[float, float]] = None,
    random_baseline: bool = False,
    seed: int = 7,
) -> Dict[str, Any]:
    """Run INTACT Direct zero-search visual goal-reaching LIVE inside real 3D Minecraft.

    Set `random_baseline=True` to run a matched smooth-random exploration baseline from the
    exact same `start_pose` for honest scientific comparison.
    """
    import torch

    model, cfg, stats, device = load_sadl_export_model(export_dir, sadl_repo_dir)
    img_size = int(cfg["img_size"])
    history_size = int(cfg["history_size"])
    frameskip = stats.frameskip
    arena = bounds or ArenaBounds()
    rng = np.random.default_rng(seed)

    goal_rgb = np.asarray(Image.open(goal_image_path).convert("RGB").resize((img_size, img_size)), dtype=np.uint8)
    goal_tensor = (
        torch.from_numpy(preprocess_pixels_uint8(goal_rgb))
        .unsqueeze(0)
        .unsqueeze(0)
        .to(device)
    )  # (1, 1, 3, H, W) matching `zju3dv/SADL` `get_action` -> `_encode_goal`

    client = MockMinecraftArenaClient(img_size=img_size, bounds=arena) if use_mock else MinecraftBridgeClient(uri=uri, img_size=img_size)
    await client.connect()

    if start_pose is not None:
        await client.teleport(*start_pose)
        for _ in range(3):
            await client.step([0.0, 0.0, 0.0, 0.0], arena)

    frame_hist: Deque[np.ndarray] = deque(maxlen=history_size)
    act_hist: Deque[np.ndarray] = deque(maxlen=history_size)
    zero_act_norm = stats.normalized_zero_pad()

    def _encode_single(rgb: np.ndarray):
        px = torch.from_numpy(preprocess_pixels_uint8(rgb)).unsqueeze(0).unsqueeze(0).to(device)
        with torch.inference_mode():
            return model.encode({"pixels": px})["emb"][0, 0]  # (D,)

    with torch.inference_mode():
        goal_emb = model.encode({"pixels": goal_tensor})["emb"][0, 0]  # (D,)

    cur = await client.capture()
    start_xyz = cur.state[:3].copy()
    for _ in range(history_size):
        frame_hist.append(cur.frame_rgb)
        act_hist.append(zero_act_norm.copy())

    cur_lat_dist = float(torch.norm(_encode_single(cur.frame_rgb) - goal_emb).item())
    video_frames: List[np.ndarray] = []
    dist_trace: List[float] = [cur_lat_dist]
    logs: List[Dict[str, Any]] = []
    step_count = 0
    rand_policy = SmoothExplorationPolicy(arena, rng)
    rand_policy.reset_episode()

    try:
        for _chunk in range(max_chunks):
            solve_ms = 0.0
            plan_np: Optional[np.ndarray] = None
            if not random_baseline:
                px_seq = np.stack(list(frame_hist), axis=0)  # (H, img, img, 3)
                px_t = torch.from_numpy(preprocess_pixels_uint8(px_seq)).unsqueeze(0).to(device)  # (1, H, 3, img, img)
                act_seq = np.stack(list(act_hist), axis=0)  # (H, action_dim)
                act_t = torch.from_numpy(act_seq).unsqueeze(0).to(device)  # (1, H, action_dim)

                info = {"pixels": px_t, "action": act_t, "goal": goal_tensor}
                synchronize_device(device)
                t_solve = time.perf_counter()
                with torch.inference_mode():
                    plan_norm = model.get_action(info, horizon=horizon)  # (1, horizon, action_dim)
                plan_np = plan_norm[0].detach().cpu().numpy()  # (horizon, frameskip * 4)
                synchronize_device(device)
                solve_ms = (time.perf_counter() - t_solve) * 1000.0

            for h_idx in range(min(execute_steps_per_replan, horizon)):
                raw_grouped = (
                    stats.denormalize(plan_np[h_idx]).reshape(frameskip, ACTION_DIM_RAW)
                    if plan_np is not None
                    else None
                )
                executed_raw = []
                for sub in range(frameskip):
                    a_raw = (
                        rand_policy.act(cur.state)
                        if random_baseline
                        else clip_raw_action(raw_grouped[sub], arena)
                    )
                    cur = await client.step(a_raw, arena)
                    executed_raw.append(cur.action_applied)
                    step_count += 1
                    title_str = (
                        "BASELINE ALEATORIO (Sin JEPA)"
                        if random_baseline
                        else f"INTACT + SADL Direct Live ({device.upper()} | {solve_ms:.1f}ms)"
                    )
                    video_frames.append(
                        render_hud_frame(
                            cur.frame_rgb,
                            title=title_str,
                            step_idx=step_count,
                            action_raw=a_raw,
                            surprise_history=dist_trace,
                            goal_rgb=goal_rgb,
                            latent_dist=cur_lat_dist,
                        )
                    )
                frame_hist.append(cur.frame_rgb)
                # Append normalized vector of the ACTUAL clipped actions applied (zero drift!)
                exec_grouped = np.concatenate(executed_raw, axis=0)
                act_hist.append(stats.normalize(exec_grouped).astype(np.float32))
                # Measure TRUE current latent L2 distance on the actual executed frame!
                cur_lat_dist = float(torch.norm(_encode_single(cur.frame_rgb) - goal_emb).item())
                dist_trace.append(cur_lat_dist)
                entry: Dict[str, Any] = {
                    "step": step_count,
                    "state": [round(float(v), 3) for v in cur.state.tolist()],
                    "current_latent_l2": round(cur_lat_dist, 4),
                    "solve_ms": round(solve_ms, 2),
                }
                if target_xz is not None:
                    entry["dist_to_target_blocks"] = round(
                        float(np.hypot(cur.state[0] - target_xz[0], cur.state[2] - target_xz[1])), 3
                    )
                logs.append(entry)
    finally:
        await client.close()

    out_mp4 = Path(output_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if video_frames:
        imageio.mimsave(str(out_mp4), video_frames, fps=12, macro_block_size=1)

    summary: Dict[str, Any] = {
        "mode": "random_baseline" if random_baseline else "goal",
        "device": device,
        "steps_executed": step_count,
        "start_xyz": [round(float(v), 3) for v in start_xyz.tolist()],
        "final_xyz": [round(float(v), 3) for v in cur.state[:3].tolist()],
        "initial_latent_error": dist_trace[0] if dist_trace else None,
        "final_latent_error": dist_trace[-1] if dist_trace else None,
        "video_path": str(out_mp4),
        "logs": logs,
    }
    if target_xz is not None:
        summary["initial_dist_blocks"] = round(
            float(np.hypot(start_xyz[0] - target_xz[0], start_xyz[2] - target_xz[1])), 3
        )
        summary["final_dist_blocks"] = round(
            float(np.hypot(cur.state[0] - target_xz[0], cur.state[2] - target_xz[1])), 3
        )
        summary["min_dist_blocks"] = min(e["dist_to_target_blocks"] for e in logs) if logs else None
    out_mp4.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


async def run_live_surprise_demo(
    export_dir: str | Path,
    sadl_repo_dir: str | Path,
    output_mp4: str | Path = "outputs/live_surprise_demo.mp4",
    uri: str = "ws://127.0.0.1:8765",
    calibration_steps: int = 199,
    demo_steps: int = 80,
    glitch_at_step: int = 40,
    glitch_command: Optional[str] = None,
    use_mock: bool = False,
    bounds: Optional[ArenaBounds] = None,
    seed: int = 123,
) -> Dict[str, Any]:
    """Calibrate normal-walking residual distribution, then stream live surprise p-values
    while injecting a real Minecraft glitch (`/tp`, `/summon tnt`, etc.).
    """
    import torch

    model, cfg, stats, device = load_sadl_export_model(export_dir, sadl_repo_dir)
    img_size = int(cfg["img_size"])
    history_size = int(cfg["history_size"])
    frameskip = stats.frameskip
    arena = bounds or ArenaBounds()
    if glitch_command is None:
        glitch_command = f"tp @p 7.5 {arena.y_ground:.1f} 7.5 180 0"

    rng = np.random.default_rng(seed)
    walker = SmoothExplorationPolicy(arena, rng)
    walker.reset_episode()

    client = MockMinecraftArenaClient(img_size=img_size, bounds=arena) if use_mock else MinecraftBridgeClient(uri=uri, img_size=img_size)
    await client.connect()

    emb_hist: Deque[Any] = deque(maxlen=history_size)
    act_hist: Deque[np.ndarray] = deque(maxlen=history_size)
    zero_act_norm = stats.normalized_zero_pad()

    def encode_frame(rgb: np.ndarray):
        px = torch.from_numpy(preprocess_pixels_uint8(rgb)).unsqueeze(0).unsqueeze(0).to(device)
        with torch.inference_mode():
            return model.encode({"pixels": px})["emb"]  # (1, 1, D)

    cur: Optional[StepResult] = None
    cur_emb: Any = None

    async def _one_macro_step(raw_action: np.ndarray) -> Tuple[StepResult, float]:
        nonlocal cur, cur_emb
        executed_raw = []
        for _sub in range(frameskip):
            cur = await client.step(raw_action, arena)
            executed_raw.append(cur.action_applied)
        act_norm = stats.normalize(np.concatenate(executed_raw, axis=0))
        act_hist.append(act_norm)

        emb_seq = torch.cat(list(emb_hist), dim=1)  # (1, H, D)
        act_seq = torch.from_numpy(np.stack(list(act_hist), axis=0)).unsqueeze(0).to(device)
        with torch.inference_mode():
            act_emb = model.action_encoder(act_seq)
            pred_next = model.predict(emb_seq, act_emb)[:, -1:, :]
        actual_next = encode_frame(cur.frame_rgb)
        residual = float(torch.mean((pred_next - actual_next) ** 2).item())

        cur_emb = actual_next
        emb_hist.append(cur_emb)
        return cur, residual

    async def _reset_random_episode() -> None:
        nonlocal cur, cur_emb
        sx = float(rng.uniform(arena.x_min + 2.0, arena.x_max - 2.0))
        sz = float(rng.uniform(arena.z_min + 2.0, arena.z_max - 2.0))
        syaw = float(rng.uniform(-180.0, 180.0))
        await client.teleport(sx, arena.y_ground, sz, syaw, 0.0)
        for _ in range(3):
            await client.step([0.0, 0.0, 0.0, 0.0], arena)
        cur = await client.capture()
        cur_emb = encode_frame(cur.frame_rgb)
        emb_hist.clear()
        act_hist.clear()
        for _ in range(history_size):
            emb_hist.append(cur_emb)
            act_hist.append(zero_act_norm.copy())
        walker.reset_episode()

    # Phase 1: Exchangeable multi-episode null calibration drawn from the SAME randomized
    # reset + walker distribution as Phase 2 (every 40 steps starts a fresh randomized episode)
    null_res: List[float] = []
    ep_len_cal = 40
    for i in range(calibration_steps):
        if i % ep_len_cal == 0:
            await _reset_random_episode()
        a = walker.act(cur.state)
        _, r = await _one_macro_step(a)
        null_res.append(r)
    calibrator = SurpriseCalibrator.fit(null_res)
    fwer_alpha = 0.05
    sidak_step_alpha = 1.0 - (1.0 - fwer_alpha) ** (1.0 / max(1, demo_steps))
    min_attainable_p = 1.0 / float(len(calibrator.null_residuals) + 1)
    p_alert_thr = max(sidak_step_alpha, 1.5 * min_attainable_p)

    # Phase 2: Fresh episode drawn from the exact same randomized spawn + walker distribution
    await _reset_random_episode()

    # Phase 2: Live demo with scheduled glitch injection
    video_frames: List[np.ndarray] = []
    residuals: List[float] = []
    step_logs: List[Dict[str, Any]] = []

    try:
        for step_idx in range(1, demo_steps + 1):
            banner = ""
            if step_idx == glitch_at_step:
                prev_xyz = cur.state[:3].copy()
                await client.command(glitch_command)
                # Wait up to 5 ticks for server-side /tp to apply before scoring residual!
                if glitch_command.lstrip("/").startswith("tp "):
                    for _ in range(5):
                        probe = await client.capture()
                        if float(np.linalg.norm(probe.state[:3] - prev_xyz)) > 1.5:
                            break
                        await asyncio.sleep(0.05)
                banner = f"GLITCH INYECTADO: /{glitch_command.lstrip('/')}"
            a = walker.act(cur.state)
            st, r = await _one_macro_step(a)
            z_sc, p_val = calibrator.score(r)
            residuals.append(r)
            step_logs.append(
                {
                    "step": step_idx,
                    "residual": round(r, 6),
                    "z_score": round(z_sc, 3),
                    "p_value": round(p_val, 5),
                    "is_glitch_step": step_idx == glitch_at_step,
                }
            )
            video_frames.append(
                render_hud_frame(
                    st.frame_rgb,
                    title=f"JEPA + SADL Surprise Meter ({device.upper()})",
                    step_idx=step_idx,
                    action_raw=a,
                    surprise_history=residuals,
                    p_value=p_val,
                    p_alert_threshold=p_alert_thr,
                    event_banner=banner,
                )
            )
    finally:
        await client.close()

    out_mp4 = Path(output_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    if video_frames:
        imageio.mimsave(str(out_mp4), video_frames, fps=10, macro_block_size=1)

    summary = {
        "mode": "surprise",
        "device": device,
        "calibration_n": int(len(calibrator.null_residuals)),
        "fwer_alpha": fwer_alpha,
        "sidak_step_alpha": round(sidak_step_alpha, 6),
        "p_alert_threshold": round(p_alert_thr, 6),
        "null_mean": round(calibrator.mean, 6),
        "null_std": round(calibrator.std, 6),
        "glitch_at_step": glitch_at_step,
        "glitch_command": glitch_command,
        "video_path": str(out_mp4),
        "steps": step_logs,
    }
    out_mp4.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
