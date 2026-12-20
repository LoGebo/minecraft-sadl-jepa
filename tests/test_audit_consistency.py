"""Non-mock consistency tests verifying tracked logs, statistical math, and RESULTS.md generation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from mc_sadl_jepa.diagnostics import auroc_mann_whitney
from mc_sadl_jepa.policy_v2 import _compute_auroc

ROOT = Path(__file__).resolve().parent.parent


def _mcnemar_exact_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    m = min(b, c)
    return round(min(1.0, 2.0 * sum(math.comb(n, k) for k in range(m + 1)) / (2**n)), 4)


def test_results_md_matches_generator_byte_for_byte(tmp_path: Path) -> None:
    """Running generate_results_md.py against tracked data/logs reproduces RESULTS.md exactly."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("gen_results", ROOT / "scripts" / "generate_results_md.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    tracked_before = (ROOT / "RESULTS.md").read_text(encoding="utf-8")
    mod.generate_results(ROOT)
    tracked_after = (ROOT / "RESULTS.md").read_text(encoding="utf-8")
    assert tracked_after == tracked_before, "RESULTS.md is out of sync with scripts/generate_results_md.py"


def test_tracked_logs_schema_and_cross_consistency() -> None:
    """Verify key invariants across all tracked JSON artifacts in data/logs/."""
    expected_sha = "dc19e23622091251d84ce31cf69b6f8c9e5c493c"
    for cfg_name in (
        "sadl_on/config.json",
        "sadl_off/config.json",
        "naive_no_reg/config.json",
        "v2_sadl_on_config.json",
        "v2_sadl_off_config.json",
    ):
        cfg = json.loads((ROOT / "data" / "logs" / cfg_name).read_text(encoding="utf-8"))
        assert cfg["sadl_commit_sha"] == expected_sha

    v2_live = json.loads((ROOT / "data" / "logs" / "v2_live_benchmark.json").read_text(encoding="utf-8"))
    pr = v2_live["paired_sadl_vs_lewm"]
    on_trials = pr["arms"]["sadl_on_v2"]["trials"]
    off_trials = pr["arms"]["sadl_off_v2"]["trials"]
    assert len(on_trials) == 24 and len(off_trials) == 24

    b = sum(1 for a, o in zip(on_trials, off_trials) if a["final_within_4_5_tower"] and not o["final_within_4_5_tower"])
    c = sum(1 for a, o in zip(on_trials, off_trials) if (not a["final_within_4_5_tower"]) and o["final_within_4_5_tower"])
    assert b == pr["mcnemar_sadl_only_wins"]
    assert c == pr["mcnemar_lewm_only_wins"]
    assert _mcnemar_exact_p(b, c) == pr["mcnemar_exact_p"]

    d_on = np.array([t["final_tower_dist_blocks"] for t in on_trials], dtype=np.float64)
    d_off = np.array([t["final_tower_dist_blocks"] for t in off_trials], dtype=np.float64)
    assert int((d_on < d_off).sum()) == pr["paired_final_dist_sadl_closer_count"]
    assert round(float((d_on - d_off).mean()), 3) == pr["paired_final_dist_mean_diff_blocks"]

    grid = json.loads((ROOT / "data" / "logs" / "v2_geodesic_grid_scan.json").read_text(encoding="utf-8"))
    assert grid["grid_cells"] == 113
    assert grid["occluded_cells"] == 23
    assert "euclidean_gps_baseline" in grid
    assert 0.98 < grid["euclidean_gps_baseline"]["rho_all"] < 1.0


def test_policy_auroc_handles_ties_identically_to_mann_whitney() -> None:
    scores = np.array([0.2, 0.5, 0.5, 0.5, 0.9, 0.9], dtype=np.float32)
    labels = np.array([0.0, 0.0, 1.0, 0.0, 1.0, 1.0], dtype=np.float32)
    got = _compute_auroc(scores, labels)
    expected = round(float(auroc_mann_whitney(scores[labels <= 0.5], scores[labels > 0.5])), 4)
    assert got == expected
