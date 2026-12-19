"""Automated verification suite for Minecraft 3D × zju3dv/SADL pipeline."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from mc_sadl_jepa.collect import collect_dataset
from mc_sadl_jepa.diagnostics import (
    auroc_mann_whitney,
    compute_effective_rank,
    compute_linear_probe_r2,
    compute_surprise_auroc_and_fpr,
    episode_cluster_bootstrap_ci,
    export_pca_3d_for_manim,
    fit_episode_disjoint_ridge_probe,
    plot_batchnorm_lie_and_ablation,
)
from mc_sadl_jepa.hdf5_dataset import MinecraftHDF5Writer, PreviousActionWindowDataset, validate_sadl_hdf5
from mc_sadl_jepa.live_demo import SurpriseCalibrator, render_hud_frame, synchronize_device
from mc_sadl_jepa.protocol import ActionStats, compute_action_stats_from_raw


def test_action_stats_roundtrip_and_zero_pad(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    raw = rng.normal(loc=[0.5, -0.1, 2.0, 0.2], scale=[0.3, 0.2, 4.0, 1.0], size=(500, 4)).astype(np.float32)
    stats = compute_action_stats_from_raw(raw, frameskip=2)
    assert stats.action_dim == 8

    saved = stats.save(tmp_path / "action_stats.json")
    loaded = ActionStats.load(saved)
    assert np.allclose(loaded.mean, stats.mean)
    assert np.allclose(loaded.std, stats.std)

    sample = np.concatenate([raw[0], raw[1]])
    norm = loaded.normalize(sample)
    recovered = loaded.denormalize(norm)
    assert np.allclose(recovered, sample, atol=1e-5)

    # Verify exact boundary_aware_raw_zero_left_pad_v1: raw 0 -> z-score -> denorm == 0
    zpad = loaded.normalized_zero_pad()
    assert np.allclose(loaded.denormalize(zpad), np.zeros(8, dtype=np.float32), atol=1e-5)


def test_mock_collect_hdf5_and_boundary_aware_previous_action(tmp_path: Path) -> None:
    h5_path = tmp_path / "mc_smoke.h5"
    report = asyncio.run(
        collect_dataset(
            output_h5=h5_path,
            num_episodes=3,
            steps_per_episode=24,
            img_size=64,
            use_mock=True,
            seed=7,
            settle_ticks=1,
        )
    )
    assert report["num_episodes"] == 3
    assert report["total_frames"] == 3 * 25
    validated = validate_sadl_hdf5(h5_path, expected_img_size=64)
    assert validated["total_frames"] == 75

    ds = PreviousActionWindowDataset(h5_path, num_frames=8, frameskip=2)
    assert len(ds) > 0

    # Check episode-0 start window: previous_action[0] MUST be exact raw-zero-then-zscore pad
    item0 = ds[0]
    assert item0["pixels"].shape == (8, 3, 64, 64)
    assert item0["action"].shape == (8, 8)
    assert item0["previous_action"].shape == (8, 8)
    assert np.allclose(item0["previous_action"][0], ds.action_stats.normalized_zero_pad(), atol=1e-5)
    assert np.allclose(item0["previous_action"][1:], item0["action"][:-1], atol=1e-5)

    # Check start of episode 1 NEVER bleeds action from end of episode 0!
    ep1_first_idx = next(i for i, (ep, st) in enumerate(ds.index) if ep == 1 and st == 0)
    item_ep1 = ds[ep1_first_idx]
    assert np.allclose(item_ep1["previous_action"][0], ds.action_stats.normalized_zero_pad(), atol=1e-5)

    # Check interior boundary `local_start=1, frameskip=2` right-aligns tick-0 action into zero buffer
    ep0_start1_idx = next(i for i, (ep, st) in enumerate(ds.index) if ep == 0 and st == 1)
    item_s1 = ds[ep0_start1_idx]
    denorm_prev0 = ds.action_stats.denormalize(item_s1["previous_action"][0])
    denorm_tick0 = ds.action_stats.denormalize(item0["action"][0])[:4]
    assert np.allclose(denorm_prev0[:4], np.zeros(4, dtype=np.float32), atol=1e-5)
    assert np.allclose(denorm_prev0[4:], denorm_tick0, atol=1e-5)
    ds.close()


def test_effective_rank_detects_collapse() -> None:
    rng = np.random.default_rng(1)
    # Healthy isotropic 32-D latent
    healthy = rng.normal(size=(512, 32))
    r_healthy = compute_effective_rank(healthy)
    assert r_healthy > 24.0

    # Rank-1 collapsed representation
    v = rng.normal(size=(512, 1))
    direction = rng.normal(size=(1, 32))
    collapsed = v @ direction + 1e-6 * rng.normal(size=(512, 32))
    r_collapsed = compute_effective_rank(collapsed)
    assert r_collapsed < 1.2


def test_linear_probe_surprise_calibration_and_hud(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    n = 300
    states = np.zeros((n, 5), dtype=np.float32)
    states[:, 0] = rng.uniform(-10, 10, n)
    states[:, 2] = rng.uniform(-10, 10, n)
    states[:, 3] = rng.uniform(-180, 180, n)

    # Construct linear encoding of pose + noise
    yaw_rad = np.deg2rad(states[:, 3])
    basis = np.stack([states[:, 0], states[:, 2], np.sin(yaw_rad), np.cos(yaw_rad)], axis=1)
    proj = rng.normal(size=(4, 32)).astype(np.float32)
    latents = basis @ proj + 0.05 * rng.normal(size=(n, 32)).astype(np.float32)

    r2 = compute_linear_probe_r2(latents, states)
    assert r2["mean_r2"] > 0.95

    # Surprise calibration & AUROC
    normal_res = rng.normal(0.05, 0.01, size=200)
    glitch_res = rng.normal(0.25, 0.03, size=40)
    cal = SurpriseCalibrator.fit(normal_res.tolist())
    z_norm, p_norm = cal.score(0.05)
    z_glitch, p_glitch = cal.score(0.30)
    assert p_glitch < 0.02 < p_norm
    assert z_glitch > 5.0

    auroc_metrics = compute_surprise_auroc_and_fpr(normal_res, glitch_res)
    assert auroc_metrics["auroc"] > 0.99
    assert 0.0 <= auroc_metrics["fpr_at_5pct"] <= 0.15

    # Manim PCA export + dark-mode plot + HUD frame
    pca_path = export_pca_3d_for_manim(latents, states, tmp_path / "pca3d.json")
    assert pca_path.exists()

    h_on = [{"step": 1, "eff_rank_h": 15.0, "eff_rank_z": 18.0, "forward_mse": 0.4}, {"step": 50, "eff_rank_h": 48.0, "eff_rank_z": 52.0, "forward_mse": 0.1}]
    h_off = [{"step": 1, "eff_rank_h": 14.0, "eff_rank_z": 18.0, "forward_mse": 0.4}, {"step": 50, "eff_rank_h": 3.0, "eff_rank_z": 49.0, "forward_mse": 0.12}]
    fig_path = plot_batchnorm_lie_and_ablation(h_on, h_off, tmp_path / "bn_lie.png")
    assert fig_path.exists()

    rgb = np.zeros((224, 224, 3), dtype=np.uint8)
    hud = render_hud_frame(rgb, "Test", 1, np.zeros(4), [0.05, 0.06, 0.25], p_value=0.004, goal_rgb=rgb, event_banner="/tp")
    assert hud.ndim == 3 and hud.shape[2] == 3


def test_crash_safe_hdf5_resume(tmp_path: Path) -> None:
    h5_path = tmp_path / "resume_test.h5"
    px = np.zeros((10, 64, 64, 3), dtype=np.uint8)
    act = np.zeros((10, 4), dtype=np.float32)
    st = np.zeros((10, 5), dtype=np.float32)
    ticks = np.arange(1, 11, dtype=np.int64)

    with MinecraftHDF5Writer(h5_path, img_size=64, resume=False) as w1:
        w1.add_episode(px, act, st, ticks)
        w1.add_episode(px, act, st, ticks + 100)
        assert w1.num_episodes == 2

    with MinecraftHDF5Writer(h5_path, img_size=64, resume=True) as w2:
        assert w2.num_episodes == 2
        assert w2.total_frames == 20
        w2.add_episode(px, act, st, ticks + 200)
        assert w2.num_episodes == 3
        assert w2.total_frames == 30

    rep = validate_sadl_hdf5(h5_path, expected_img_size=64)
    assert rep["num_episodes"] == 3
    assert rep["total_frames"] == 30
    assert rep["non_monotonic_episodes"] == 0
    assert rep["dropped_tick_gaps"] == 0


def test_episode_disjoint_probe_auroc_ties_and_bootstrap_ci(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    ep_ids = np.repeat(np.arange(10), 25)
    n = len(ep_ids)
    states = np.zeros((n, 5), dtype=np.float32)
    states[:, 0] = rng.uniform(-9, 9, n)
    states[:, 2] = rng.uniform(-9, 9, n)
    states[:, 3] = rng.uniform(-180, 180, n)

    yaw_rad = np.deg2rad(states[:, 3])
    basis = np.stack([states[:, 0], states[:, 2], np.sin(yaw_rad), np.cos(yaw_rad)], axis=1)
    proj = rng.normal(size=(4, 16)).astype(np.float32)
    latents = basis @ proj + 0.02 * rng.normal(size=(n, 16)).astype(np.float32)

    r2_ep = compute_linear_probe_r2(latents, states, episode_ids=ep_ids)
    assert r2_ep["mean_r2"] > 0.95

    direct = fit_episode_disjoint_ridge_probe(
        latents[ep_ids < 8], states[ep_ids < 8], latents[ep_ids >= 8], states[ep_ids >= 8]
    )
    assert direct["yaw_mean"] > 0.95

    # Exact Action-Swap Pixel-Diff invariance: identical distributions MUST give AUROC == 0.5000
    same = rng.uniform(0.01, 0.2, size=80)
    assert auroc_mann_whitney(same, same.copy()) == 0.5

    # Cluster bootstrap CI brackets sample mean cleanly
    lo, hi = episode_cluster_bootstrap_ci([0.80, 0.82, 0.85, 0.83, 0.84, 0.81], n_boot=500, seed=42)
    assert lo < 0.825 < hi

    synchronize_device("cpu")
    h_on = [{"step": 1, "eff_rank_h": 10.0, "eff_rank_z": 12.0, "forward_mse": 0.3}]
    h_off = [{"step": 1, "eff_rank_h": 5.0, "eff_rank_z": 11.0, "forward_mse": 0.3}]
    h_naive = [{"step": 1, "eff_rank_h": 2.0, "eff_rank_z": 3.0, "forward_mse": 0.05}]
    fig3 = plot_batchnorm_lie_and_ablation(h_on, h_off, tmp_path / "bn3.png", history_naive=h_naive)
    assert fig3.exists()
