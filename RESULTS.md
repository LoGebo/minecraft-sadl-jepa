# Experimental Report: Official `zju3dv/SADL` in Real 3D Minecraft

All metric tables below are generated directly from tracked JSON artifacts (`scripts/generate_results_md.py`) under one unified, zero-leakage evaluation protocol (`scripts/run_stress_tests.py`, `data/logs/stress_tests.json`, and `data/logs/live_demos_summary.json`).

## 1. Setup & Data Provenance

- **World model codebase:** Official [`zju3dv/SADL`](https://github.com/zju3dv/SADL) pinned at commit `dc19e23622091251d84ce31cf69b6f8c9e5c493c` (`20,938,008` parameters: 12-layer ViT encoder `d=192`, BatchNorm1d MLP projector, 6-layer `ARPredictor`, `IntentActionActor`).
- **Dataset (`data/minecraft_arena.h5`):** `150` episodes × `241` frames = **`36,150` real 3D RGB frames** (`224×224`, captured in `WorldRenderEvents.END` before HUD draw) from Minecraft Java 1.21.1 (`y = -60` Superflat 30×30 arena).
- **Integrity & provenance audit:** `non_monotonic_episodes = 0`, `dropped_tick_gaps = 0`, exact matches of `goals/*.png` inside training/validation HDF5 = `0/4` (min pixel MAE `15.75–22.03 / 255`). Collected across two sessions (episodes 0–75 + resumed 76–149); `19 / 36,000` transitions (`0.053%`, episodes 7/94/95) showed `|dyaw - Δyaw| > 0.05°` (`13 / 36,000` or `0.036%` exceeding `0.5°`) from brief macOS pointer focus jitter.
- **Dataset size & SHA256:** `2084.54 MiB` (`2.04 GiB` LZF on disk, `5.07 GiB` uncompressed `uint8`) · `a429fd68aaa44d0db11116d5b6264b7056ae1f4e61692722f8a214bc0271adee`.
- **Training budget (matched across all 3 arms):** 1× NVIDIA A100-SXM4-40GB, `BF16` with FlashAttention-2, global batch `256` (`2,048` BatchNorm rows/step), `1,500` steps, single seed `3072`, `SIGReg = 0.02`, `SADL = 0.01`, strict episode split (`135 train / 15 val` → `30,510 train / 3,390 val` windows).

## 2. Offline 3-Arm Ablation & Pre-BN Capacity Audit (Zero Episode Leakage)

- **Unified full-validation protocol:** All metrics below are evaluated in `model.eval()` (running BN stats, dropout off) on **all `3,390` held-out validation windows (`15` episodes)** with **15-episode cluster bootstrap 95% CIs**. Rollout `k=1` MSE matches the Colab A100 BF16 export (`all_arms_summary.json`) within `5e-5` (probes below fit across all `135` training episodes evenly rather than the first 4,096 sequential windows in the initial Colab export).
- **Matched episode-disjoint linear probes (`R²`):** Ridge regression (`alpha = 1e-2`) fitted on `10,935` frames strided evenly across **all `135` training episodes** (`stride = 3`) and evaluated on all `3,390` held-out validation windows — identically for all 3 trained arms and the untrained random-init ViT baseline.

| Model / Arm | Eff. Rank `h` pre-BN (95% CI) | Eff. Rank `z` post-BN (95% CI) | Rollout `k=1` MSE (95% CI) | Copy-Last `k=1` | Probe `h` pre-BN `R²(x / z / yaw)` | Probe `z` post-BN `R²(x / z / yaw)` |
|---|---:|---:|---:|---:|---:|---:|
| `untrained_random_vit` | — | — | — | — | `0.456` / `0.257` / `0.751` | — |
| `sadl_on` | **`25.48`** `[17.66, 26.21]` | `21.7` `[15.23, 22.02]` | `0.01925` `[0.0151, 0.0238]` | `0.21633` | `0.822` / `0.774` / `0.951` | `0.782` / `0.669` / `0.945` |
| `sadl_off` | **`7.18`** `[6.03, 7.26]` | `15.22` `[11.93, 15.37]` | `0.01414` `[0.0105, 0.0183]` | `0.19826` | `0.813` / `0.683` / `0.943` | `0.817` / `0.747` / `0.953` |
| `naive_no_reg` | **`3.22`** `[2.57, 3.87]` | `4.65` `[3.96, 4.87]` | `0.00225` `[0.0018, 0.0028]` | `0.01130` | `0.715` / `0.459` / `0.914` | `0.736` / `0.499` / `0.925` |

![Eval-Mode BatchNorm Lie & Forward MSE in 3D Minecraft](data/fig1_batchnorm_lie_minecraft3d.png)

**Key offline takeaways:**
- **Pre-BN capacity gap (non-overlapping 95% CIs):** Because `BatchNorm1d` equalizes per-dimension variances, it mechanically raises eigenvalue entropy on `z` (`sadl_off` reads `z = 15.22` even while `h = 7.18`). Comparing identical architectures pre-BN (`h` vs `h`), SADL raises encoder effective rank by **3.55× (`7.18 → 25.48`)** with non-overlapping 15-episode cluster bootstrap CIs (`[6.03, 7.26]` vs `[17.66, 26.21]`), while `naive_no_reg` collapses to **`3.22`** (`[2.57, 3.87]`).
- **Zero-GPS spatial emergence over Random-Init ViT (zero CI overlap):** On identical 135-train / 15-val splits, `sadl_on` pre-BN `h` jumps over `untrained_random_vit` by **`+0.365`** on `x` (`0.456 → 0.822`), **`+0.517`** on `z` (`0.257 → 0.774`, **>3×**), and **`+0.201`** on `yaw` (`0.751 → 0.951`), also outperforming `sadl_off` pre-BN `h` on all three pose axes (`R²(z)`: **`0.774`** vs `0.683`).
- **Why `sadl_off` still performs strongly in this room:** A static 30×30 arena has a 3-DOF pose manifold `(x, z, yaw)`, so `eff_rank(h) = 7.18` is not yet rank-starved for single-room navigation; `naive_no_reg` (`3.22`) crosses the collapse cliff and fails live control (`0/3`).

## 3. Action-Conditioned Dynamics Proof (`k = 1..5` Rollouts, Counterfactuals & Pixel-Diff Baselines)

Evaluated on **all `3,390` held-out validation windows** (`7` calibration / `8` test episodes for glitch AUROC & TPR@5%):

### 3.1 Multi-Step Autoregressive Rollouts & Action-Counterfactual Sensitivity

Proves the predictor genuinely uses action `a_t` rather than extrapolating visual momentum (`z_t - z_{t-1}`): commanding `a_t = 0` matches the stationary `copy_last` baseline (`0.21656` vs `0.21633`), whereas swapping real actions for cross-episode shuffled actions explodes `k=1` MSE by **`23.4×`** (`sadl_on`) and **`29.1×`** (`sadl_off`):

| Arm | Real `k=1` | Real `k=3` | Real `k=5` (95% CI) | `k=5` Gain vs Copy-Last | Zero-Action `k=1` | Shuffled-Action `k=1` | Shuffled / Real (`k=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sadl_on` | `0.01925` | `0.06440` | `0.12852` `[0.0918, 0.1711]` | **`7.61×`** | `0.21656` | `0.45007` | **`23.38×`** |
| `sadl_off` | `0.01414` | `0.05466` | `0.11522` `[0.0763, 0.1628]` | **`8.90×`** | `0.19664` | `0.41172` | **`29.12×`** |
| `naive_no_reg` | `0.00225` | `0.00565` | `0.00913` `[0.0066, 0.0119]` | **`8.76×`** | `0.01167` | `0.02168` | **`9.64×`** |

### 3.2 Exact-Protocol Glitch Detection: JEPA vs. Raw Pixel-Diff

- **`/tp` teleport (`1,264` cross-episode `val_test` pairs with strict `dist > 4.0` blocks):** evaluated on the **exact same pairs** for both Pixel-Diff and JEPA using the `val_cal` 95th-percentile threshold. Normal rapid camera turns inflate Pixel-Diff's upper tail, crushing its TPR@5% to **`28.72%`** (misses 71% of teleports), whereas JEPA predicts camera turns accurately and achieves **`100.00%` TPR**.
- **`Action-Swap` glitch (`1,195` active-motion `val_test` pairs where the real moving transition `(o_t, o_{t+1})` is paired with a different cross-episode real action `a'_t`):** because pixel frames are unchanged real motion, **even an oracle two-sided Pixel-Diff detector is mathematically blind (`AUROC = 0.5000`)**, while action-conditioned JEPA flags the dynamics mismatch. *(Note: a frozen-frame glitch `frame_{t+1} = frame_t` yields `pixel_diff = 0` identically, which a trivial lower-tail check detects at `AUROC = 1.0`, so `Action-Swap` is the decisive test where pixel-only baselines are provably blind.)*

| Model / Baseline | `/tp` AUROC | `/tp` TPR @ 5% FPR | `/tp` Actual FPR | `Action-Swap` AUROC | `Action-Swap` TPR @ 5% |
|---|---:|---:|---:|---:|---:|
| Raw Pixel-Diff Baseline | `0.9307` | `28.72%` | `0.61%` | **`0.5000`** *(provably blind)* | — |
| `sadl_on` | **`1.0000`** | **`100.00%`** | `4.76%` | **`0.9736`** | **`90.46%`** |
| `sadl_off` | **`1.0000`** | **`100.00%`** | `5.09%` | **`0.9800`** | **`92.30%`** |
| `naive_no_reg` | **`0.9999`** | **`100.00%`** | `5.70%` | **`0.9514`** | **`83.01%`** |

## 4. Live In-Game Minecraft 3D Control (Synchronized MPS: `55.9 ms` median / `17.9 Hz`)

- **Synchronized inference benchmark (`sadl_on`, Apple Silicon MPS):** `torch.mps.synchronize()` before & after `model.get_action(horizon=5) + .cpu()` (`20` warmup, `100` timed) → **`55.86 ms` median** (`mean 55.55 ms`, `p95 63.15 ms`, **`17.9 Hz`**). Because INTACT executes `3` macro-steps (`6` ticks = `300 ms`) per replan, local MPS inference runs **>5× faster than real-time**.
- **4-Arm Portal benchmark:** Each arm spawns at the **exact same 3 starting poses facing away from the Nether Portal** (`13.60`, `13.66`, and `8.52` blocks away), given only `goals/portal.png` (no GPS, no reward), executed for `210` ticks (`35` replans). Success criterion: reach within `≤ 3.5` blocks (`3/3` vs `0/3` corresponds to two-sided Fisher exact `p = 0.10`, one-sided `p = 0.05` at `n = 3` trials/arm).

| Controller (Live in Minecraft 1.21.1) | Success Rate (`≤ 3.5` blk) | Mean Min Dist (blk) | Mean Final Dist (blk) | Trial Min Distances (blk) |
|---|---:|---:|---:|---|
| `sadl_on` (INTACT + SADL) | **`3/3`** | `1.76` | `2.22` | `1.96`, `1.12`, `2.20` |
| `sadl_off` (INTACT + SIGReg) | **`3/3`** | `1.32` | `2.02` | `1.50`, `1.87`, `0.59` |
| `naive_no_reg` (INTACT, No Reg) | **`0/3`** | `11.97` | `19.24` | `13.65`, `13.70`, `8.58` |
| `random_baseline` (Smooth Explorer) | **`0/3`** | `5.63` | `9.00` | `4.67`, `3.85`, `8.35` |

- **Secondary landmark (`goals/gold.png`, `sadl_on`):** started `14.56` blocks away facing away → reached **`2.99` blocks** (then orbited to final `5.89` blocks without a stopping controller; latent L2 `11.16 → 5.39`).
- **Out-of-distribution moved-landmark stress test (`gold_moved_antigps`):** after relocating the Gold Tower live to an unseen quadrant, `sadl_on` navigated closer to the **original** East quadrant (`6.74` blocks from old vs `10.71` from new). This confirms the encoder relies on global static-arena layout rather than object-centric OOD tracking.

### 4.1 Live 4-Way Goal-Swap Compass Test (Identical Center Spawn `(0, -60, 0, yaw=180°)`)

Reproducible via [`scripts/run_goal_swap.py`](scripts/run_goal_swap.py). Swapping **only the target PNG** from the exact same center pose drives `sadl_on` in all 4 cardinal directions (`4/4` reached within `≤ 3.5` blocks; mean pairwise final-position separation = **`14.37` blocks**). Because INTACT has no terminal stopping controller, `2/4` (`portal`, `chest`) remained within `≤ 3.5` blocks at tick 210 while `gold` and `tree` overshot after reaching the target:

| Goal PNG (Same Spawn) | Target `(x, z)` | Final `(x, z)` | Min Dist (blk) | Final Dist (blk) | Reached (`≤ 3.5` blk) |
|---|---|---|---:|---:|---|
| `goals/portal.png` | `(+0.0, +9.0)` | `(-2.73, +9.69)` | **`2.55`** | `2.82` | `YES` |
| `goals/gold.png` | `(+9.0, +0.0)` | `(+7.99, -3.97)` | **`1.86`** | `4.09` | `YES` |
| `goals/chest.png` | `(+0.0, -7.5)` | `(-2.30, -8.40)` | **`2.40`** | `2.47` | `YES` |
| `goals/tree.png` | `(-9.0, +0.0)` | `(-8.44, -5.60)` | **`2.78`** | `5.63` | `YES` |

## 5. Live Conformal-Calibrated Physics Surprise Meter (`sadl_on`, MPS)

Calibrated over `199` macro-steps across randomized normal-walking episodes (multi-episode exchangeable null distribution, empirical conformal alert threshold `p ≤ 0.0075` due to finite `N = 199` granularity), then tested live (`n = 1` episode per glitch) with zero prior exposure to glitches:

| Live Glitch Test | Normal Null Mean ± Std | Pre-Glitch False Alerts | Glitch-Frame Residual | Jump vs Mean | Live `z`-score | Empirical `p`-value |
|---|---:|---:|---:|---:|---:|---:|
| Live `/tp` jump (step `36`) | `0.0237 ± 0.0374` | **`0`** (`min p = 0.02`) | **`2.0451`** | **`86.4×`** | **`+54.04σ`** | **`≤ 0.0050`** *(N=199 floor)* |
| Live obsidian `/wall` spawn (step `36`) | `0.0195 ± 0.0223` | **`0`** (`min p = 0.05`) | **`0.1703`** | **`8.8×`** | **`+6.75σ`** | **`≤ 0.0050`** *(N=199 floor)* |

## 6. Honest Limitations & Scope

- **Single training seed & small live `n`:** All 3 arms were trained under one matched seed (`3072`) on one A100 budget (`1,500` steps/arm). Offline metrics report 15-episode cluster bootstrap 95% CIs, whereas live Portal trials have `n = 3` per arm (two-sided Fisher `p = 0.10`, one-sided `p = 0.05`) and live `/tp` & `/wall` surprise demos are `n = 1` episode each.
- **Static in-distribution arena:** All training trajectories come from a single 30×30 Superflat arena with fixed noon lighting and 6 landmarks. Policies and probes are valid inside this distribution, not open-world Minecraft survival.
- **Global scene encoding vs. object tracking:** As shown directly in `gold_moved_antigps`, moving a landmark out-of-distribution breaks visual goal-reaching because the encoder anchors on global arena geometry.
- **No terminal stopping controller:** INTACT continuously outputs 5-macro-step plans without a goal-reached halt condition, causing orbit/overshoot after arrival on `gold_goal` (`2.99 → 5.89` blk) and `gold`/`tree` in the 4-Way Goal-Swap (`4/4` reached within `≤ 3.5` blk, `2/4` at final tick 210).
- **What surprise measures:** The live meter quantifies conformal-calibrated latent prediction error `||predict(z_hist, a_hist) - z_{t+1}||^2 / d` — deviations from learned visual-action dynamics, not human symbolic physical reasoning.
