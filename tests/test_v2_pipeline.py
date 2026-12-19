"""Automated unit & smoke verification for v2 Dynamic Arena, Geodesic Head `D_theta`,
Scale-Invariant Correlation Rank, and `INTACT+CEM` Controller."""

from __future__ import annotations

import asyncio
from pathlib import Path

import h5py
import numpy as np
import torch

from mc_sadl_jepa.collect_v2 import collect_dynamic_v2_dataset
from mc_sadl_jepa.dynamic_arena import (
    AStarArenaPlanner,
    DynamicLayout,
    build_layout_commands,
    compute_canonical_goal_pose,
    sample_dynamic_layout,
    sample_valid_spawn,
)
from mc_sadl_jepa.geodesic import (
    GeodesicDistanceHead,
    calibrate_latent_brake_from_train,
    compute_correlation_effective_rank,
    load_geodesic_checkpoint,
    save_geodesic_checkpoint,
    spearman_rank_corr,
    train_geodesic_head,
)
from mc_sadl_jepa.hdf5_dataset import validate_sadl_hdf5


def test_dynamic_layout_astar_detour_and_commands() -> None:
    # Explicit obstacle directly between (-6, 0) and (+6, 0)
    layout = DynamicLayout(
        layout_id=0,
        tower_xz=(6, -1),
        pillars=[(0, -1)],
        lighting_tick=6000,
        canonical_goal_pose=compute_canonical_goal_pose((6, -1), [(0, -1)], standoff=2.6) or (4.0, -60.0, 0.0, -90.0, 0.0),
    )
    planner = AStarArenaPlanner(layout, inflation=1)
    assert planner.line_hits_pillar((-6.0, 0.0), (6.0, 0.0))
    path = planner.plan_path((-6.0, 0.0), (4.0, 0.0))
    assert len(path) > 5
    euclid = 10.0
    geo = planner.geodesic_distance((-6.0, 0.0), (4.0, 0.0))
    assert geo > euclid + 0.5  # Must detour around central obsidian pillar!

    cmds = build_layout_commands(layout)
    assert any("obsidian" in c for c in cmds)
    assert any("gold_block" in c for c in cmds)
    assert any("time set 6000" in c for c in cmds)

    rng = np.random.default_rng(123)
    for i in range(15):
        ly = sample_dynamic_layout(i, rng=rng)
        assert 1 <= len(ly.pillars) <= 3
        sp = sample_valid_spawn(ly, rng=rng, min_goal_dist=7.0)
        assert len(sp) == 5


def test_scale_invariant_correlation_rank_resists_batchnorm_rescaling() -> None:
    rng = np.random.default_rng(42)
    # Create a low-rank (rank-3) signal embedded in 32 dims with wildly varying scales
    z3 = rng.normal(size=(400, 3))
    proj = rng.normal(size=(3, 32))
    x = z3 @ proj + 1e-4 * rng.normal(size=(400, 32))
    # Multiply dimensions by huge arbitrary scales (simulating BatchNorm / affine gamma)
    scales = np.geomspace(1e-2, 1e3, 32)
    x_scaled = x * scales[None, :]
    r_orig = compute_correlation_effective_rank(x)
    r_scaled = compute_correlation_effective_rank(x_scaled)
    assert abs(r_orig - r_scaled) < 1e-3  # Strictly scale-invariant!
    assert r_orig < 3.5


def test_mock_collect_v2_and_geodesic_head_roundtrip(tmp_path: Path) -> None:
    h5_path = tmp_path / "dynamic_v2_smoke.h5"
    rep = asyncio.run(
        collect_dynamic_v2_dataset(
            output_h5=h5_path,
            num_episodes=4,
            steps_per_episode=30,
            img_size=64,
            use_mock=True,
            seed=77,
        )
    )
    assert rep["num_episodes"] == 4
    assert rep["total_frames"] == 4 * 31
    validate_sadl_hdf5(h5_path, expected_img_size=64)

    with h5py.File(h5_path, "r") as f:
        assert f["tower_pos"].shape == (4, 2)
        assert f["pillars"].shape == (4, 3, 3)
        assert f["lighting"].shape == (4,)
        assert f["policy_type"].shape == (4,)
        assert f["canonical_goal_pixels"].shape == (4, 64, 64, 3)

    # Train GeodesicDistanceHead on synthetic linear trajectory embeddings (should correlate strongly with dt!)
    rng = np.random.default_rng(7)
    ep_z = [np.linspace(0.0, 1.0, 40)[:, None] * np.ones((1, 16), dtype=np.float32) + 0.01 * rng.normal(size=(40, 16)).astype(np.float32) for _ in range(6)]
    ep_zg = [z[-1].copy() for z in ep_z]
    ep_st = [np.column_stack([np.linspace(-6, 6, 40), np.full(40, -60.0), np.zeros(40), np.zeros(40), np.zeros(40)]).astype(np.float32) for _ in range(6)]
    head, info = train_geodesic_head(
        ep_z, ep_zg, ep_st, [1] * 6, [(6.0, 0.0)] * 6, steps=200, batch_size=64, device="cpu"
    )
    assert info["final_loss"] < 5.0
    brake_cfg = calibrate_latent_brake_from_train(head, ep_z, ep_zg, ep_st, [(6.0, 0.0)] * 6, device="cpu")
    assert brake_cfg["d_stop"] > 0.0

    ckpt_path = save_geodesic_checkpoint(tmp_path / "geodesic.pt", head, brake_cfg, info)
    head2, brake2 = load_geodesic_checkpoint(ckpt_path, device="cpu")
    assert brake2["d_stop"] == brake_cfg["d_stop"]

    with torch.inference_mode():
        za = torch.from_numpy(ep_z[0])
        zb = torch.from_numpy(np.broadcast_to(ep_zg[0][None, :], za.shape).copy())
        preds = head2(za, zb).numpy()
    true_dt = np.arange(39, -1, -1, dtype=np.float32) / 2.0
    assert spearman_rank_corr(preds, true_dt) > 0.85


def test_latent_policy_head_roundtrip_and_bounds(tmp_path: Path) -> None:
    from mc_sadl_jepa.policy_v2 import LatentPolicyHead, load_policy_checkpoint, save_policy_checkpoint

    head = LatentPolicyHead(latent_dim=16, hidden_dim=32, dropout=0.1)
    ckpt = save_policy_checkpoint(tmp_path / "policy.pt", head, {"calibrated_p_stop": 0.6, "val_brake_auroc": 0.91})
    loaded, metrics = load_policy_checkpoint(ckpt, device="cpu")
    assert metrics["calibrated_p_stop"] == 0.6

    h0 = torch.randn(1, 16)
    h1 = torch.randn(1, 16)
    h2 = torch.randn(1, 16)
    hg = torch.randn(1, 16)
    raw_4d, p_arr = loaded.predict_action_and_brake(h0, h1, h2, hg)
    assert raw_4d.shape == (4,)
    assert 0.0 <= raw_4d[0] <= 1.0
    assert -10.0 <= raw_4d[2] <= 10.0
    assert raw_4d[3] == 0.0
    assert 0.0 <= p_arr <= 1.0

