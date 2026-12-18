# Experimental Report: Official `zju3dv/SADL` in Real 3D Minecraft

Metric tables below are generated directly from logged JSON artifacts (`scripts/generate_results_md.py`); setup and provenance notes match the audited dataset and pinned codebase.

## 1. Setup & Data Provenance

- **World model codebase:** Official [`zju3dv/SADL`](https://github.com/zju3dv/SADL) pinned at commit `dc19e23622091251d84ce31cf69b6f8c9e5c493c` (`20,938,008` parameters: 12-layer ViT encoder `d=192`, BatchNorm1d MLP projector, 6-layer `ARPredictor`, `IntentActionActor`).
- **Dataset (`data/minecraft_arena.h5`):** `150` episodes × `241` frames = **`36,150` real 3D RGB frames** (`224×224`, captured in `WorldRenderEvents.END` before HUD draw) from Minecraft Java 1.21.1 (`y = -60` Superflat 30×30 arena).
- **Integrity & provenance audit:** `non_monotonic_episodes = 0`, `dropped_tick_gaps = 0`, exact matches of `goals/*.png` inside training/validation HDF5 = `0/4`. Collected across two sessions (episodes 0–75 + resumed 76–149); `19 / 36,000` transitions (`0.053%`, episodes 7/94/95) showed `|dyaw - Δyaw| > 0.05°` (`13 / 36,000` or `0.036%` exceeding `0.5°`) from brief macOS pointer focus jitter.
- **Dataset size & SHA256:** `2084.54 MiB` (`2.04 GiB` LZF on disk, `5.07 GiB` uncompressed `uint8`) · `a429fd68aaa44d0db11116d5b6264b7056ae1f4e61692722f8a214bc0271adee`.
- **Training budget (matched across all 3 arms):** 1× NVIDIA A100-SXM4-40GB, `BF16` with FlashAttention-2, global batch `256` (`2,048` BatchNorm rows/step), `1,500` steps, seed `3072`, `SIGReg = 0.02`, `SADL = 0.01`, strict episode split (`135 train / 15 val` → `30,510 train / 3,390 val` windows).

## 2. Offline 3-Arm Ablation (Zero Episode Leakage)

- **Effective rank (`h` pre-BN vs `z` post-BN):** measured under `model.eval()` (running BN stats, dropout off) over all `3,390` held-out validation windows.
- **Linear probes (`R²`):** Ridge regression fitted strictly on training episodes and evaluated on all `15` held-out validation episodes (zero window overlap).
- **`/tp` glitch AUROC & FPR@5%:** 95th-percentile threshold calibrated on `7` validation episodes and tested on the disjoint `8` remaining validation episodes (`1,301` far `> 4`-block pairs, tie-corrected Mann-Whitney AUROC).

| Arm | Eff. Rank `h` (pre-BN) | Eff. Rank `z` (post-BN) | Rollout MSE (`k=1`) | Copy-Last Baseline | Probe `h` pre-BN `R²(x / z / yaw)` | Probe `z` post-BN `R²(x / z / yaw)` | `/tp` AUROC | TPR / FPR @ 5% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sadl_on` | **`25.48`** | `21.7` | `0.0193` | `0.21641` | `0.738` / `0.620` / `0.936` | `0.684` / `0.357` / `0.924` | `1.0` | `100.00%` / `4.65%` |
| `sadl_off` | **`7.18`** | `15.22` | `0.01417` | `0.19836` | `0.796` / `0.604` / `0.935` | `0.719` / `0.698` / `0.928` | `1.0` | `100.00%` / `5.03%` |
| `naive_no_reg` | **`3.22`** | `4.66` | `0.00229` | `0.01133` | `0.670` / `0.423` / `0.903` | `0.665` / `0.550` / `0.899` | `0.9995` | `99.77%` / `6.14%` |

![Eval-Mode BatchNorm Lie & Forward MSE in 3D Minecraft](data/fig1_batchnorm_lie_minecraft3d.png)

**Key offline takeaway:** Because `BatchNorm1d` equalizes per-dimension variances, it mechanically raises eigenvalue entropy on `z`, which is why representation capacity must be audited **pre-BN (`h`)**. Comparing identical architectures pre-BN (`h` vs `h`), `sadl_off` plateaus at `eff_rank(h) = 7.18` (while post-BN `z` reads `15.22`), whereas turning SADL on raises pre-BN encoder effective rank by **3.55× (`7.18 → 25.48`)** and beats the copy-last-latent baseline by **11.2×** (`0.0193` vs `0.21641`). Note honestly that inside a small static 30×30 arena, `sadl_off` still retains high linear-probe `R²` and `/tp` AUROC despite its compressed pre-BN representation; the unregularized `naive_no_reg` arm collapses to `eff_rank(h) = 3.22` (producing a deceptively tiny MSE of `0.00229` on a shrunk latent scale).

## 3. Live In-Game Minecraft 3D Control (Apple Silicon MPS, `sadl_on` ~18 ms median / ~56 Hz)

Each arm is spawned at the **exact same 3 starting poses facing away from the Nether Portal** (`13.60`, `13.66`, and `8.52` blocks away), given only `goals/portal.png` (no GPS, no reward function), and executed for `210` ticks (`35` replan chunks). Success criterion: reach within `≤ 3.5` blocks of the portal.

| Controller (Live in Minecraft 1.21.1) | Success Rate (`≤ 3.5` blk) | Mean Min Dist (blk) | Mean Final Dist (blk) | Trial Min Distances (blk) |
|---|---:|---:|---:|---|
| `sadl_on` (INTACT + SADL) | **`3/3`** | `1.76` | `2.22` | `1.96`, `1.12`, `2.20` |
| `sadl_off` (INTACT + SIGReg) | **`3/3`** | `1.32` | `2.02` | `1.50`, `1.87`, `0.59` |
| `naive_no_reg` (INTACT, No Reg) | **`0/3`** | `11.97` | `19.24` | `13.65`, `13.70`, `8.58` |
| `random_baseline` (Smooth Explorer) | **`0/3`** | `5.63` | `9.00` | `4.67`, `3.85`, `8.35` |

- **Secondary landmark (`goals/gold.png`, `sadl_on`):** started `14.56` blocks away facing away → reached **`2.99` blocks** (latent L2 `11.16 → 5.39`).
- **Out-of-distribution moved-landmark stress test (`gold_moved_antigps`):** after relocating the Gold Tower live to an unseen quadrant, `sadl_on` navigated closer to the **original** East quadrant (`6.74` blocks from old vs `10.71` from new). This confirms the encoder relies on global static-arena layout rather than object-centric OOD tracking.

## 4. Live Conformal-Calibrated Physics Surprise Meter (`sadl_on`, MPS)

Calibrated over `199` macro-steps across randomized normal-walking episodes (multi-episode exchangeable null distribution, empirical conformal alert threshold `p ≤ 0.0075` due to finite `N = 199` granularity), then tested live with zero prior exposure to glitches:

| Test | Normal Null Mean ± Std | Pre-Glitch False Alerts (`p ≤ 0.0075` & `≤ 0.01`) | Glitch-Frame Residual | Jump vs Mean | Live `z`-score | Empirical `p`-value |
|---|---:|---:|---:|---:|---:|---:|
| Live `/tp` jump (step `36`) | `0.0237 ± 0.0374` | **`0`** (`min p = 0.02`) | **`2.0451`** | **`86.4×`** | **`+54.04σ`** | **`≤ 0.0050`** *(N=199 floor)* |

## 5. Anti-Refutation Stress Tests (Baselines, Multi-Step Rollouts & 4-Way Goal-Swap)

Evaluated on `570` held-out validation windows (`538` active-motion windows for Frozen-World) to close the sharpest Reviewer-#2 objections:

### 5.1 Delta Over Untrained Random-Init ViT (Episode-Disjoint Ridge Probe)

| Feature Extractor | `R²(x)` | `R²(z)` | `R²(yaw)` (mean sin/cos) |
|---|---:|---:|---:|
| Untrained Random-Init ViT (same arch/seed) | `0.361` | `0.077` | `0.690` |
| Trained `sadl_on` (`h` pre-BN) | **`0.738`** (`+0.377`) | **`0.620`** (`+0.543`) | **`0.936`** (`+0.246`) |

### 5.2 Action-Conditioned Dynamics: JEPA vs. Pixel-Diff & Multi-Step Rollouts (`k = 1..5`)

In the **Frozen-World** glitch, Steve commands forward/yaw motion while reality stays frozen (`frame_{t+1} = frame_t`). Raw pixel difference drops to `0.0` (**AUROC = `0.000`** — completely blind), whereas JEPA predicts motion from `a_t` and flags the violation:

| Model / Baseline | `/tp` AUROC | Frozen-World AUROC | Rollout `k=1` | Rollout `k=3` | Rollout `k=5` | `k=5` Gain vs Copy-Last |
|---|---:|---:|---:|---:|---:|---:|
| Raw Pixel-Diff Baseline | `0.8817` | **`0.0000`** *(blind)* | — | — | — | — |
| `sadl_on` | `1.0000` | **`0.8776`** | `0.01813` | `0.06488` | `0.12367` | **`7.84×`** |
| `sadl_off` | `1.0000` | **`0.8835`** | `0.01351` | `0.05726` | `0.11204` | **`9.00×`** |
| `naive_no_reg` | `0.9995` | **`0.7090`** | `0.00219` | `0.00571` | `0.00928` | **`8.60×`** |

### 5.3 Live 4-Way Goal-Swap Control (Identical Center Spawn `(0, -60, 0, yaw=180°)`)

Swapping **only the target PNG** from the exact same starting pose drives `sadl_on` in all 4 cardinal directions (`4/4` reached within `≤ 3.5` blocks; mean pairwise final-position separation = **`14.37` blocks**):

| Goal PNG (Same Spawn) | Target `(x, z)` | Final `(x, z)` | Min Dist (blk) | Final Dist (blk) | Reached (`≤ 3.5` blk) |
|---|---|---|---:|---:|---|
| `goals/portal.png` | `(+0.0, +9.0)` | `(-2.73, +9.69)` | **`2.55`** | `2.82` | `YES` |
| `goals/gold.png` | `(+9.0, +0.0)` | `(+7.99, -3.97)` | **`1.86`** | `4.09` | `YES` |
| `goals/chest.png` | `(+0.0, -7.5)` | `(-2.30, -8.40)` | **`2.40`** | `2.47` | `YES` |
| `goals/tree.png` | `(-9.0, +0.0)` | `(-8.44, -5.60)` | **`2.78`** | `5.63` | `YES` |

## 6. Honest Limitations

- **Static in-distribution arena:** All training trajectories come from a single 30×30 Superflat arena with fixed noon lighting and 6 landmarks. Policies and probes are valid inside this distribution, not open-world Minecraft survival.
- **Global scene encoding vs. object tracking:** As shown directly in `gold_moved_antigps`, moving a landmark out-of-distribution breaks visual goal-reaching because the encoder anchors on global arena geometry.
- **What surprise measures:** The live meter quantifies conformal-calibrated latent prediction error `||predict(z_hist, a_hist) - z_{t+1}||^2 / d` — deviations from learned visual-action dynamics, not human symbolic physical reasoning.
- **Short-horizon continuous control:** INTACT plans over a 5-macro-step horizon (10 ticks) without an inventory system, pathfinder, or block-building policy.
