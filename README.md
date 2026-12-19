# minecraft-sadl-jepa

[![Open In Colab v1](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LoGebo/minecraft-sadl-jepa/blob/main/notebooks/Minecraft_3D_SADL_Colab_A100.ipynb)
[![Open In Colab v2](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LoGebo/minecraft-sadl-jepa/blob/main/notebooks/Minecraft_3D_SADL_v2_Colab_A100.ipynb)

End-to-end training, representation auditing, and real-time in-game control of the official [`zju3dv/SADL`](https://github.com/zju3dv/SADL) JEPA world model (`LeWM + SADL + INTACT`, [arXiv:2611.21596](https://arxiv.org/abs/2611.21596), built on [LeWM](https://arxiv.org/abs/2603.19312)) inside **Minecraft Java Edition 1.21.1** — across both a **static 30×30 arena (v1, `36,150` frames)** and a **dynamic obstacle + moving-target arena (v2, `54,300` frames, 1–3 randomized obsidian pillars, randomized Gold Tower, 3 lighting levels)**.

No reward function, no pixel decoder, and **zero GPS coordinates at inference** (in v2, training-split A* trajectories and GPS arrival labels supervise the frozen-representation readouts `D_θ` and `LatentPolicyHead`; world-model pretraining is pure self-supervised pixels + actions). The 20.9M-parameter model sees 224×224 first-person RGB frames from Minecraft's framebuffer (pre-HUD) and runs live on Apple Silicon MPS (`55.9 ms` / `17.9 Hz` for v1 `INTACT Direct`; `~22.5 ms` / `~44 Hz` for v2 frozen-JEPA BC readout + arrival brake).

<table>
  <tr>
    <td align="center"><b>v2 Uncut Live Moving-Tower Detour (Zero GPS)</b><br/><sub>P1 detour around pillar (4.57 min / 4.99 fin) → tower teleport + goal swap + D_θ scan → P2 detour & park (4.04 blk)</sub></td>
    <td align="center"><b>v1 Live 4-Way Goal-Swap (Same Spawn, 4 PNGs)</b><br/><sub>4/4 cardinal goals reached ≤ 3.5 blk (2/4 final) · 14.37-blk separation</sub></td>
    <td align="center"><b>v1 Live Conformal Surprise Meter (/tp Glitch)</b><br/><sub>0 false alerts over 35 steps → +54.0σ (86.4×), p ≤ 0.005 (N=199 floor)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="data/demo_v2_moving_tower.gif" width="260" alt="Uncut live moving-tower obstacle detour in Minecraft 3D"/></td>
    <td align="center"><img src="data/demo_goalswap_2x2.gif" width="260" alt="Live 4-Way Goal-Swap 2x2 split screen in Minecraft 3D"/></td>
    <td align="center"><img src="data/demo_surprise_tp.gif" width="240" alt="Live conformal latent surprise meter in Minecraft 3D"/></td>
  </tr>
</table>

## Headline Verified Findings

Every table in [**`RESULTS.md`**](RESULTS.md) is generated directly from tracked JSON artifacts in [`data/logs/`](data/logs/) (`scripts/generate_results_md.py`), with zero episode leakage.

### Part I — Dynamic 3D Obstacle Arena (v2: `54,300` Frames, 3,000 A100-80GB Steps/Arm)

- **Scale-invariant capacity proof (kills BatchNorm rescaling critique):** Computing **scale-invariant Correlation Effective Rank** (unit-variance standardized before eigendecomposition) with **30-episode leave-one-episode-out jackknife 95% CIs** (`± 1.96 SE_jk`, avoiding bootstrap duplicate-episode rank deflation) across all `5,430` held-out validation frames:
  - `sadl_on_v2` (pre-BN `h`): **`corr_rank = 24.11 [22.21, 26.01]`** (`cov_rank = 22.94 [20.85, 25.03]`).
  - `sadl_off_v2` (LeWM, pre-BN `h`): **`corr_rank = 9.05 [8.57, 9.53]`** (`cov_rank = 8.28 [7.68, 8.88]`).
  - **Real scale-invariant gap: `2.66×` with zero 95% CI overlap** (`post-BN z` rises to `21.45` vs `17.75` as the nonlinear MLP+BN projector lifts smaller directions in `LeWM`).
- **Latent geodesic distance `D_θ(z_a, z_b)` around obsidian pillars (zero GPS at inference):** A 2-hidden-layer MLP trained strictly on frozen post-BN training embeddings (using temporal pairs + training-split GPS arrival anchors `dist ≤ 4.4`) recovers spatial geometry across a **dense 113-cell 11×11 live arena scan** (tower-facing camera orientation on one fixed central-pillar layout, where an oracle Euclidean-GPS ruler scores `ρ = 0.9915` / `0.9831` occluded):
  - `sadl_on_v2`: **`ρ = 0.9585`** (`ρ = 0.8562` behind the obsidian pillar) vs raw latent L2 **`ρ = -0.1150`** (`0.7839` behind pillar).
  - `sadl_off_v2`: **`ρ = 0.9717`** (`ρ = 0.8878` behind the pillar) vs raw latent L2 **`ρ = -0.7444`** (`-0.6586` behind pillar).
  - Under arbitrary camera headings across all 30 held-out trajectories, `D_θ` scores `ρ = 0.617` (`0.359` occluded) for `sadl_on_v2` and `0.660` (`0.383` occluded) for `sadl_off_v2`, still well above raw latent L2 (`0.469` / `0.153` and `0.328` / `0.124`).
- **High-DOF probes (`270 train → 30 val` dynamic layouts):** Pre-BN `h` linear probes decode the **randomized Gold Tower `(x, z)`** cleanly above an untrained random-init ViT (`sadl_on_v2`: `0.573 / 0.509`; `sadl_off_v2`: `0.538 / 0.540` vs random ViT `0.462 / 0.366`), while `sadl_off_v2` scores higher on linear Steve `(x, z)` pose (`0.394 / 0.424` vs `0.261 / 0.352`). Global `pillar_count` fails from single-frame linear probes (`-0.471` / `-0.390` vs random ViT `-0.132`).
- **Paired `n = 24` live unseen dynamic layouts (`SADL v2` vs `LeWM v2`, zero GPS at inference) & 4-controller ablation (`n = 12`):**
  - On 1–3 pillar layouts (`6–18` blk geodesic detours), our unsearched short-horizon `INTACT Direct` (`0/12`) and `ARPredictor + D_θ CEM` (`0/12`) baselines fail due to yaw-rotation dominance at `frameskip = 2` (tested without `visual_search_360` and with active `D_θ` coast-braking, so `0/12` is not a general verdict on `zju3dv/SADL`). Pairing frozen `h_cls` embeddings with an identical lightweight **frozen-representation Behavioral Cloning (BC) & Arrival Brake readout** (`LatentPolicyHead`, 2-hidden-layer MLP trained on training-split A*/Approach actions + GPS-labeled arrival, bypassing `ARPredictor` at inference; `val_brake_auroc = 0.9320 / 0.9467`) + pure-visual `D_θ` 360° search reaches **`5/12` (`41.7%`)** at `~22.5 ms` (`~44 Hz`) on MPS (with `policy_no_brake` tying `5/12` and attaining lower median final distance `5.05` vs `6.70` blk).
  - Across `n = 24` paired unseen layout combinations (`15/24` share an exact training tower corner out of `172/289` train corners, max nearest-train dist `1.0` blk; `15/24` occluded): **`SADL ON v2` and `LeWM v2` tie on binary parked success (`8/24 = 33.3%` vs `9/24 = 37.5%`, `4/15` vs `3/15` occluded, McNemar exact `p = 1.000`)**, while `SADL ON v2` finishes closer to the Gold Tower on **`16/24` layouts** (sign test `p = 0.1516`, **median `5.62` blk** vs `10.54` blk, paired **mean diff `-2.70` blk**, exact $2^{24}$ two-sided sign-flip permutation on the mean difference `p = 0.0898`).
  - **Where `LeWM (SADL OFF)` beat `SADL ON`:** lower `k=1` latent prediction MSE in both v1 (`0.0141` vs `0.0193`) and v2 (`0.0200` vs `0.0228`), higher linear Steve pose R² in v2 (`0.394/0.424` vs `0.261/0.352`), higher v1 Action-Swap AUROC (`0.980` vs `0.974`), slightly higher `D_θ` ρ (`0.9717` vs `0.9585`), and higher BC brake AUROC (`0.9467` vs `0.9320`).

![Dense 11x11 Live Minecraft Geodesic Distance Heatmap](data/fig_v2_geodesic_heatmap.png)

![Dynamic v2 Scale-Invariant Rank and High-DOF Probes](data/fig_v2_rank_and_high_dof.png)

![v2 Paired Live Benchmark and Controller Ablation](data/fig_v2_live_benchmark.png)

### Part II — Static 30×30 Arena (v1: `36,150` Frames, 3-Arm Ablation + Conformal Surprise)

- **3-Arm pre-BN capacity cliff (1,500 A100-40GB steps/arm, `3,390` exact val windows):** `sadl_on` reaches `eff_rank(h) = 25.48 [17.66, 26.21]`, `sadl_off` plateaus at `7.18 [6.03, 7.26]` (**3.55× lower**), and `naive_no_reg` collapses to **`3.22 [2.57, 3.87]`** and fails live Portal control **`0/3`** (`19.24` blk mean final vs `3/3` for both `sadl_on` and `sadl_off`).
- **Action-conditioned dynamics & glitch detection vs Raw Pixel-Diff (exact same `val_test` pairs):**
  - Swapping real actions for cross-episode shuffled actions explodes `k=1` MSE by **`23.38×`** (`0.01925 → 0.45007`); `k=5` autoregressive rollouts (`0.5 s` ahead) beat copy-last by **`7.61×`**.
  - On `/tp` (`dist > 4.0` blk, `1,264` pairs): JEPA `sadl_on` scores **`AUROC = 1.0000`, `TPR@5% = 100.00%`** vs Pixel-Diff **`28.72%` TPR** (`AUROC = 0.9307`, actual test `FPR = 0.61%` under the `val_cal` threshold). Live `/tp` spikes **`+54.04σ`** (`86.4×`, `p ≤ 0.005`, `0` false alerts); live obsidian `/wall` spawn spikes **`+6.75σ`** (`8.8×`).
  - On **Action-Swap** (`1,195` moving pairs with swapped cross-episode action): even an oracle two-sided Pixel-Diff detector is provably blind (**`AUROC = 0.5000`**), while JEPA `sadl_on` scores **`AUROC = 0.9736`** (`90.46%` TPR@5%).

<details>
<summary>v1 Eval-Mode BatchNorm Lie Figure & Dataset QA Contact Sheets</summary>
<p align="center"><img src="data/fig1_batchnorm_lie_minecraft3d.png" width="760" alt="v1 BatchNorm Lie & Forward MSE"/></p>
<p align="center"><img src="data/dataset_v2_qa_grid.png" width="520" alt="v2 Dynamic Arena 4x4 QA contact sheet"/></p>
</details>

## Repository Layout

- [`fabric-mod/`](fabric-mod/) — Fabric 1.21.1 client mod (`mc-jepa-bridge`) exposing `ws://127.0.0.1:8765`, capturing pre-HUD 224×224 frames in `WorldRenderEvents.END`, stepping 1 tick per RPC, and auto-dismissing background pause screens.
- [`src/mc_sadl_jepa/`](src/mc_sadl_jepa/) — v1 & v2 HDF5 collectors (`collect.py`, `collect_v2.py`), dynamic obstacle arena + A* generator (`dynamic_arena.py`), official `zju3dv/SADL` dataset wrapper (`hdf5_dataset.py`), geodesic head `D_θ` + scale-invariant correlation rank (`geodesic.py`), frozen-JEPA BC policy & arrival brake (`policy_v2.py`), closed-loop controllers (`live_demo.py`, `controller_v2.py`), and diagnostics (`diagnostics.py`).
- [`notebooks/`](notebooks/) — Single-GPU Colab A100 notebooks pinned to `zju3dv/SADL` SHA `dc19e23622091251d84ce31cf69b6f8c9e5c493c` (`Minecraft_3D_SADL_Colab_A100.ipynb` and `Minecraft_3D_SADL_v2_Colab_A100.ipynb`).
- [`scripts/`](scripts/) — Full reproducible pipeline for v1 (`run_all_live_demos.py`, `run_goal_swap.py`, `run_stress_tests.py`) and v2 (`run_v2_offline_eval.py`, `train_v2_policy.py`, `scan_v2_geodesic_grid.py`, `run_v2_benchmark.py`, `render_v2_visuals.py`), plus log-verified [`generate_results_md.py`](scripts/generate_results_md.py).

## Quickstart

```bash
# 1. Build Fabric 1.21.1 mod (Java 21) and drop jar into mods/
cd fabric-mod && ./gradlew build && cd ..

# 2. Python environment + pinned official zju3dv/SADL
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[ml,dev]"
git clone https://github.com/zju3dv/SADL.git external/SADL
git -C external/SADL checkout dc19e23622091251d84ce31cf69b6f8c9e5c493c
pytest tests/ -v

# 3. Dynamic v2 pipeline (collect -> train on Colab A100 -> eval -> BC policy -> live benchmark -> visuals -> report)
python -m mc_sadl_jepa.collect_v2 --episodes 300 --steps 180 --output data/minecraft_dynamic_v2.h5
python scripts/run_v2_offline_eval.py
python scripts/train_v2_policy.py
python scripts/scan_v2_geodesic_grid.py
python scripts/run_v2_benchmark.py --mode all --n-trials 24
python scripts/render_v2_visuals.py
python scripts/generate_results_md.py
```

## Scope & Honest Limits

- Single matched training seed (`3072`) per version (v1: `1,500` steps/arm; v2: `3,000` steps/arm). Offline CIs use cluster resampling (v1: 15-ep bootstrap; v2: 30-ep leave-one-episode-out jackknife `± 1.96 SE_jk` for spectral rank).
- **SADL vs. LeWM live tie:** SADL reliably prevents pre-BN encoder collapse (`2.66×` higher scale-invariant rank in v2, `3.55×` in v1, zero CI overlap) and finishes closer to the Gold Tower on `16/24` paired dynamic layouts (`median 5.62` vs `10.54` blk, exact permutation `p = 0.0898`), but binary parked success ties (`8/24` vs `9/24`, McNemar `p = 1.00`)—showing `LeWM` + `BatchNorm1d` still suffices for this bounded arena while `naive_no_reg` collapses completely (`0/3`).
- Short-horizon `INTACT Direct` (`0/12`) and `ARPredictor CEM` (`0/12`) fail on 1–3 pillar detours (`6–18` blk) at `frameskip = 2` (and were tested without `visual_search_360` and with active `D_θ` coast-braking); navigating unseen dynamic layouts required a frozen-representation supervised BC readout trained on training-split A* trajectories (bypassing `ARPredictor` at inference) plus `D_θ` visual search (`33–42%` live success).
- Live v2 test layouts test novel `(pillars, tower, lighting, spawn)` combinations whose tower corners overlap dense 182-cell training support; the live 11×11 geodesic grid scan uses tower-facing orientations on one fixed layout. Neither dataset covers open-world Minecraft survival.

## References

- [`zju3dv/SADL`](https://github.com/zju3dv/SADL) — *SADL: On the Demand-Supply Geometry of Representation Collapse* (`arXiv:2611.21596`, Supply And Demand Loss + INTACT)
- [`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm) — *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels* (`arXiv:2603.19312`)
