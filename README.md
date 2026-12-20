# minecraft-sadl-jepa

[![Open In Colab v1](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LoGebo/minecraft-sadl-jepa/blob/main/notebooks/Minecraft_3D_SADL_Colab_A100.ipynb)
[![Open In Colab v2](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LoGebo/minecraft-sadl-jepa/blob/main/notebooks/Minecraft_3D_SADL_v2_Colab_A100.ipynb)

Training, representation auditing, and live closed-loop control of the official [`zju3dv/SADL`](https://github.com/zju3dv/SADL) JEPA world model (`LeWM + SADL + INTACT`, [arXiv:2611.21596](https://arxiv.org/abs/2611.21596), built on [LeWM](https://arxiv.org/abs/2603.19312)) inside **Minecraft Java Edition 1.21.1** across two custom datasets: a static 30×30 arena (v1, `36,150` frames) and a dynamic obstacle + moving-target arena (v2, `54,300` frames, 1–3 randomized obsidian pillars, randomized Gold Tower, 3 lighting ticks).

World-model pretraining is purely self-supervised from 224×224 pre-HUD RGB frames and continuous 4D actions—no reward function and no pixel decoder. At live inference time, controllers read only RGB frames (zero GPS coordinates); in v2, training-split A* trajectories and arrival labels are used offline to train the frozen-representation readouts (`D_θ` and `LatentPolicyHead`). On Apple Silicon MPS, synchronized compute-only model latency is `55.9 ms` median (`17.9 Hz`) for v1 `INTACT Direct` and `~22.5 ms` (`~44 Hz`) for the v2 frozen-encoder BC readout (excluding WebSocket RPC and framebuffer capture).

<table>
  <tr>
    <td align="center"><b>v2 Uncut Live Moving-Tower Detour (Zero GPS)</b><br/><sub>P1 detour around pillar (4.57 min / 4.99 final) → tower teleport + goal swap + D_θ scan → P2 detour &amp; park (4.04 blk)</sub></td>
    <td align="center"><b>v1 Live 4-Way Goal-Swap (Same Spawn, 4 PNGs)</b><br/><sub>4/4 cardinal goals reached ≤ 3.5 blk (2/4 final) · 14.37-blk separation</sub></td>
    <td align="center"><b>v1 Live Conformal Surprise Meter (/tp Glitch)</b><br/><sub>0 false alerts over 35 steps → +54.0σ (86.4×), p ≤ 0.005 (N=199 floor)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="data/demo_v2_moving_tower.gif" width="260" alt="Uncut live moving-tower obstacle detour in Minecraft 3D"/></td>
    <td align="center"><img src="data/demo_goalswap_2x2.gif" width="260" alt="Live 4-Way Goal-Swap 2x2 split screen in Minecraft 3D"/></td>
    <td align="center"><img src="data/demo_surprise_tp.gif" width="240" alt="Live conformal latent surprise meter in Minecraft 3D"/></td>
  </tr>
</table>

## Summary of Findings

All tables and statistics in [**`RESULTS.md`**](RESULTS.md) are regenerated deterministically from tracked JSON logs in [`data/logs/`](data/logs/) via `scripts/generate_results_md.py`.

### v2 — Dynamic 3D Obstacle Arena (`54,300` frames, 3,000 A100 steps/arm)

- **Scale-invariant encoder rank (controls for BatchNorm rescaling):** Using unit-variance Correlation Effective Rank with 30-episode leave-one-episode-out jackknife 95% CIs across all `5,430` held-out validation frames:
  - `sadl_on_v2` pre-BN `h`: `corr_rank = 24.11 [22.21, 26.01]` (`cov_rank = 22.94 [20.85, 25.03]`).
  - `sadl_off_v2` (`LeWM`, SIGReg only) pre-BN `h`: `corr_rank = 9.05 [8.57, 9.53]` (`cov_rank = 8.28 [7.68, 8.88]`).
  - Scale-invariant gap is `2.66×` with non-overlapping 95% CIs, whereas post-BN projector `z` narrows to `21.45` vs `17.75`.
- **Latent geodesic distance `D_θ(z_a, z_b)`:** Trained on frozen post-BN training embeddings, `D_θ` recovers spatial distance on a 113-cell live 11×11 grid scan (`ρ = 0.9585` for `sadl_on_v2`, `0.9717` for `sadl_off_v2`; behind-pillar `0.8562 / 0.8878`) where raw latent L2 fails (`-0.1150 / -0.7444`). On this fixed central-pillar layout, an oracle Euclidean-GPS ruler scores `ρ = 0.9915` (`0.9831` occluded); under arbitrary camera headings across all 30 held-out trajectories, `D_θ` scores `0.617 / 0.660` (`0.359 / 0.383` occluded).
- **High-DOF linear probes (`h`, 270 train / 30 val):** Both models decode randomized Gold Tower `(x, z)` above an untrained random-init ViT (`sadl_on_v2`: `0.573 / 0.509`; `sadl_off_v2`: `0.538 / 0.540` vs random ViT `0.462 / 0.366`), while `sadl_off_v2` scores higher on linear Steve `(x, z)` pose (`0.394 / 0.424` vs `0.261 / 0.352`). Global `pillar_count` fails from single-frame probes (`-0.471 / -0.390`).
- **Paired `n = 24` live dynamic benchmark (frozen encoder + identical BC readout + `D_θ` 360° search):**
  - On binary parked arrival (`≤ 4.5` blk), `sadl_on_v2` (`8/24 = 33.3%`, Wilson CI `[0.180, 0.533]`, `4/15` occluded) and `sadl_off_v2` (`9/24 = 37.5%`, `[0.212, 0.573]`, `3/15` occluded) tie (exact McNemar `p = 1.000`).
  - On continuous final distance, `sadl_on_v2` finishes closer on `16/24` layouts (median `5.62` vs `10.54` blk; mean diff `-2.70` blk; sign test `p = 0.1516`, exact permutation `p = 0.0898` — directional hint only, not statistically significant).
  - In a separate `n = 12` controller ablation (`seed + 500`), unsearched short-horizon `INTACT Direct` (`0/12`) and `ARPredictor CEM` (`0/12`) failed at `frameskip = 2`, while frozen-encoder BC reached `5/12` (`policy_no_brake` tied `policy_brake` at `5/12` with lower median distance `5.05` vs `6.70` blk).
- **Where `LeWM (SADL-OFF)` outperformed `SADL-ON`:** lower `k=1` prediction MSE in v1 (`0.0141` vs `0.0193`) and v2 (`0.0200` vs `0.0228`), higher v2 linear Steve pose R², higher v1 Action-Swap AUROC (`0.980` vs `0.974`), slightly higher `D_θ` ρ, and higher validation-split BC brake AUROC (`0.9467` vs `0.9320`, same 30-ep split used for checkpoint selection).

![Dense 11x11 Live Minecraft Geodesic Distance Heatmap](data/fig_v2_geodesic_heatmap.png)

![Dynamic v2 Scale-Invariant Rank and High-DOF Probes](data/fig_v2_rank_and_high_dof.png)

![v2 Paired Live Benchmark and Controller Ablation](data/fig_v2_live_benchmark.png)

### v1 — Static 30×30 Arena (`36,150` frames, 3-arm ablation + conformal surprise)

- **Pre-BN collapse cliff (1,500 A100 steps/arm, `3,390` held-out val windows):** `sadl_on` reaches `eff_rank(h) = 25.48 [17.66, 26.21]`, `sadl_off` sits at `7.18 [6.03, 7.26]` (`3.55×` lower, while post-BN `z` reads `15.22`), and `naive_no_reg` collapses to `3.22 [2.57, 3.87]` and fails live Portal control (`0/3`, matching `random_baseline` `0/3`, vs `3/3` for `sadl_on` and `sadl_off`; Fisher `p = 0.10` at `n = 3`).
- **Action-conditioned dynamics & glitch detection vs. raw Pixel-Diff:**
  - Swapping real actions for cross-episode shuffled actions increases `k=1` MSE by `23.38×` (`sadl_on`); `k=5` rollouts beat copy-last by `7.61×`.
  - On `/tp` (`1,264` pairs, `dist > 4.0` blk): JEPA `sadl_on` achieves `AUROC = 1.0000` (`100.00%` TPR@5%) vs Pixel-Diff `28.72%` TPR (`AUROC = 0.9307`). Live `/tp` spikes `+54.04σ` (`86.4×`, `p ≤ 0.005`, `0` false alerts); live obsidian `/wall` spawn spikes `+6.75σ` (`8.8×`).
  - On `Action-Swap` (`1,195` moving pairs with swapped cross-episode actions): any two-sided Pixel-Diff detector is mathematically blind (`AUROC = 0.5000`), while `sadl_on` reaches `AUROC = 0.9736` (`90.46%` TPR@5%).

<details>
<summary>v1 Pre-BN vs Post-BN Figure &amp; Dataset Contact Sheet</summary>
<p align="center"><img src="data/fig1_batchnorm_lie_minecraft3d.png" width="760" alt="v1 Pre-BN vs Post-BN Rank &amp; Forward MSE"/></p>
<p align="center"><img src="data/dataset_v2_qa_grid.png" width="520" alt="v2 Dynamic Arena 4x4 QA contact sheet"/></p>
</details>

## Repository Layout

- [`fabric-mod/`](fabric-mod/) — Fabric 1.21.1 client mod (`mc-jepa-bridge`) exposing `ws://127.0.0.1:8765`, capturing pre-HUD 224×224 frames in `WorldRenderEvents.END`, stepping 1 tick per RPC, and auto-dismissing pause screens (`client.setScreen(null)`).
- [`src/mc_sadl_jepa/`](src/mc_sadl_jepa/) — HDF5 collectors (`collect.py`, `collect_v2.py`), dynamic obstacle arena + A* generator (`dynamic_arena.py`), `zju3dv/SADL` dataset wrapper (`hdf5_dataset.py`), geodesic head `D_θ` + correlation rank (`geodesic.py`), frozen-JEPA BC policy (`policy_v2.py`), live controllers (`live_demo.py`, `controller_v2.py`), and diagnostics (`diagnostics.py`).
- [`notebooks/`](notebooks/) — Single-GPU Colab A100 training notebooks pinned to `zju3dv/SADL` SHA `dc19e23622091251d84ce31cf69b6f8c9e5c493c` (`Minecraft_3D_SADL_Colab_A100.ipynb`, `Minecraft_3D_SADL_v2_Colab_A100.ipynb`).
- [`scripts/`](scripts/) — v1 scripts (`build_arena_and_collect.py`, `run_all_live_demos.py`, `run_goal_swap.py`, `run_stress_tests.py`, `render_v1_visuals.py`), v2 scripts (`build_v2_colab_notebook.py`, `run_v2_offline_eval.py`, `train_v2_policy.py`, `scan_v2_geodesic_grid.py`, `run_v2_benchmark.py`, `render_v2_visuals.py`), macOS setup helper (`setup_mac_minecraft.sh`), and report generator (`generate_results_md.py`).
- [`data/logs/`](data/logs/) — Raw tracked JSON logs for all v1 and v2 training curves, offline evaluations, stress tests, grid scans, and live trials.

## Quickstart

### 1. Offline Verification (no GPU or Minecraft required)

Multi-GB HDF5 datasets (`data/*.h5`, 2–3.5 GiB each) and model checkpoints (`exports*/`) are excluded from git via `.gitignore`. All raw evaluation logs are tracked in `data/logs/` so every reported metric and unit test can be verified immediately on a clean clone:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[ml,dev]"
pytest tests/ -v
python scripts/generate_results_md.py  # regenerates RESULTS.md byte-for-byte from data/logs/
```

### 2. Full End-to-End Reproduction (Fabric 1.21.1 + Colab A100)

```bash
# 1. Build Fabric 1.21.1 mod (Java 21), copy jar to your Minecraft mods/ folder,
#    and set pauseOnLostFocus:false in Minecraft options.txt.
cd fabric-mod && ./gradlew build && cd ..

# 2. Clone pinned official zju3dv/SADL
git clone https://github.com/zju3dv/SADL.git external/SADL
git -C external/SADL checkout dc19e23622091251d84ce31cf69b6f8c9e5c493c

# 3. Collect dynamic v2 dataset (300 episodes, ~54k frames)
python -m mc_sadl_jepa.collect_v2 --episodes 300 --steps 180 --output data/minecraft_dynamic_v2.h5

# 4. Upload data/minecraft_dynamic_v2.h5 to Google Drive and run
#    notebooks/Minecraft_3D_SADL_v2_Colab_A100.ipynb on a Colab A100 to produce exports_v2/

# 5. Run local offline evaluation, frozen-encoder BC training, live benchmarks & figures
python scripts/run_v2_offline_eval.py
python scripts/train_v2_policy.py
python scripts/scan_v2_geodesic_grid.py
python scripts/run_v2_benchmark.py --mode all --n-trials 24
python scripts/render_v2_visuals.py
python scripts/generate_results_md.py
```

## Limitations & Scope

- **Single training seed per version** (`seed = 3072`) on single-GPU A100 budgets. Offline CIs use cluster resampling (v1: 15-ep bootstrap; v2: 30-ep leave-one-episode-out jackknife).
- **No binary navigation win for SADL in these arenas:** Despite `2.66×–3.55×` higher pre-BN encoder rank, `LeWM (SADL-OFF)` + `BatchNorm1d` matches binary live arrival (`9/24` vs `8/24`, McNemar `p = 1.00`) and beats `SADL-ON` on `k=1` prediction MSE and linear Steve pose R².
- **Short-horizon MPC vs. BC readout:** Unsearched `INTACT Direct` and `ARPredictor CEM` failed (`0/12`) on multi-pillar detours at `frameskip = 2` (tested without `visual_search_360` and with active `D_θ` coast-braking); dynamic obstacle navigation used a frozen-representation supervised BC head plus `D_θ` visual search.
- **Bounded arenas & tower-corner support:** 270 v2 training episodes cover `172/289` possible tower corners (`15/24` paired test layouts share an exact training corner, max nearest-train distance `1.0` blk; `0/24` strictly ≥ 2.5 blk OOD). Neither dataset covers open-world Minecraft survival.

## References

- [`zju3dv/SADL`](https://github.com/zju3dv/SADL) — *SADL: On the Demand-Supply Geometry of Representation Collapse* (`arXiv:2611.21596`, Supply And Demand Loss + INTACT)
- [`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm) — *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels* (`arXiv:2603.19312`)
