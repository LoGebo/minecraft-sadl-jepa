# Experimental Report: Official `zju3dv/SADL` in Real 3D Minecraft

All metric tables below are generated directly from tracked JSON artifacts (`scripts/generate_results_md.py`) under unified, zero-leakage evaluation protocols (`data/logs/stress_tests.json`, `data/logs/live_demos_summary.json`, `data/logs/v2_all_arms_summary.json`, `data/logs/v2_geodesic_grid_scan.json`, `data/logs/v2_policy_head_metrics.json`, and `data/logs/v2_live_benchmark.json`).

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

Proves the predictor genuinely uses action `a_t` rather than extrapolating visual momentum (`z_t - z_{t-1}`): commanding `a_t = 0` matches the stationary `copy_last` baseline (`0.21656` vs `0.21633`), whereas swapping real actions for cross-episode shuffled actions increases `k=1` MSE by **`23.4×`** (`sadl_on`) and **`29.1×`** (`sadl_off`):

| Arm | Real `k=1` | Real `k=3` | Real `k=5` (95% CI) | `k=5` Gain vs Copy-Last | Zero-Action `k=1` | Shuffled-Action `k=1` | Shuffled / Real (`k=1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sadl_on` | `0.01925` | `0.06440` | `0.12852` `[0.0918, 0.1711]` | **`7.61×`** | `0.21656` | `0.45007` | **`23.38×`** |
| `sadl_off` | `0.01414` | `0.05466` | `0.11522` `[0.0763, 0.1628]` | **`8.90×`** | `0.19664` | `0.41172` | **`29.12×`** |
| `naive_no_reg` | `0.00225` | `0.00565` | `0.00913` `[0.0066, 0.0119]` | **`8.76×`** | `0.01167` | `0.02168` | **`9.64×`** |

### 3.2 Exact-Protocol Glitch Detection: JEPA vs. Raw Pixel-Diff

- **`/tp` teleport (`1,264` cross-episode `val_test` pairs with strict `dist > 4.0` blocks):** evaluated on the **exact same pairs** for both Pixel-Diff and JEPA using the `val_cal` 95th-percentile threshold. Normal rapid camera turns inflate Pixel-Diff's upper tail (yielding an overly conservative test threshold with actual test `FPR = 0.61%` vs nominal `5%`), pushing its TPR to **`28.72%`** (overall Pixel-Diff `AUROC = 0.9307`), whereas JEPA predicts camera turns accurately and achieves **`100.00%` TPR (`AUROC = 1.0000`)**.
- **`Action-Swap` glitch (`1,195` active-motion `val_test` pairs where the real moving transition `(o_t, o_{t+1})` is paired with a different cross-episode real action `a'_t`):** because pixel frames are unchanged real motion, **even an oracle two-sided Pixel-Diff detector is mathematically blind (`AUROC = 0.5000`)**, while action-conditioned JEPA flags the dynamics mismatch. *(Note: a frozen-frame glitch `frame_{t+1} = frame_t` yields `pixel_diff = 0` identically, which a trivial lower-tail check detects at `AUROC = 1.0`, so `Action-Swap` is the decisive test where pixel-only baselines are provably blind.)*

| Model / Baseline | `/tp` AUROC | `/tp` TPR @ 5% FPR | `/tp` Actual FPR | `Action-Swap` AUROC | `Action-Swap` TPR @ 5% |
|---|---:|---:|---:|---:|---:|
| Raw Pixel-Diff Baseline | `0.9307` | `28.72%` | `0.61%` | **`0.5000`** *(provably blind)* | — |
| `sadl_on` | **`1.0000`** | **`100.00%`** | `4.76%` | **`0.9736`** | **`90.46%`** |
| `sadl_off` | **`1.0000`** | **`100.00%`** | `5.09%` | **`0.9800`** | **`92.30%`** |
| `naive_no_reg` | **`0.9999`** | **`100.00%`** | `5.70%` | **`0.9514`** | **`83.01%`** |

## 4. Live In-Game Minecraft 3D Control (Compute-Only MPS: `55.9 ms` median / `17.9 Hz`)

- **Synchronized compute-only inference benchmark (`sadl_on`, Apple Silicon MPS):** `torch.mps.synchronize()` before & after `model.get_action(horizon=5) + .cpu()` (`20` warmup, `100` timed; excludes WebSocket RPC and frame capture) → **`55.86 ms` median** (`mean 55.55 ms`, `p95 63.15 ms`, **`17.9 Hz`**). Because INTACT executes `3` macro-steps (`6` ticks = `300 ms`) per replan, local MPS model compute runs **>5× faster than the 300 ms replan budget**.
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

---

## 6. v2 Upgrade: Dynamic 3D Obstacle Arena (`54,300` Frames, Moving Gold Tower, 1–3 Obsidian Pillars & 3 Lighting Levels)

To stress-test v1 limitations—randomized landmark positions, non-Euclidean obstacle detours, scale-invariant capacity, and larger live sample size—we recorded a second dataset (`data/minecraft_dynamic_v2.h5`, backed up externally) and trained both official arms (`sadl_on_v2` vs `sadl_off_v2` / LeWM) from scratch for **`3,000` steps** on an **NVIDIA A100-SXM4-80GB** (`batch = 256`, `BF16` FlashAttention-2, seed `3072`, strict `270 train / 30 val` episode split):

- **Dynamic v2 dataset provenance (`data/minecraft_dynamic_v2.report.json`; v2 training curves/configs archived in `data/logs/v2_sadl_*`):** `300` episodes × `181` frames = **`54,300` real 3D RGB frames** (`224×224`, pre-HUD, `3520.57 MiB`, SHA256 `d9a59613419a1b7cc0b859041a0d1016632434e51adaf9d36a609b8b3ef14667`). Balanced across 1/2/3 randomized 2×2 obsidian pillars (`[102, 96, 102]`), randomized Gold Tower corners (`172/289` unique corners across the 270 training episodes, `182/289` across all 300), and 3 Minecraft lighting ticks (`1000 / 6000 / 12000` → `[87, 96, 117]`). Integrity audit: **`0` frozen/paused episodes** (`min_disp = 2.83` blk, `median_disp = 10.18` blk), `0` non-monotonic episodes, `7` dropped tick gaps.
- **Anti-pause setup:** Upgraded `McJepaBridgeMod.java` with automatic pause-screen dismissal (`client.setScreen(null)`), paired with `pauseOnLostFocus:false` in Minecraft `options.txt` so long autonomous runs do not stall when window focus changes.

### 6.1 Scale-Invariant Correlation Effective Rank & High-DOF Probes

To close the BatchNorm / per-dimension rescaling critique, we report **both** standard Covariance Effective Rank and **Scale-Invariant Correlation Effective Rank** (unit-variance standardized before eigendecomposition) with **leave-one-episode-out jackknife 95% CIs** (`point ± 1.96 × SE_jk`, avoiding bootstrap duplicate-episode rank deflation) across all `30` held-out dynamic layouts (`5,430` frames):

| Model / Arm (Dynamic v2) | Cov Rank `h` pre-BN (95% JK CI) | **Corr Rank `h` scale-invar (95% JK CI)** | Cov / Corr Rank `z` post-BN | Rollout `k=1` MSE (Shuf/Real) | `Steve (x / z / yaw)` `R²` | **`Moved Tower (x / z)` `R²`** | `Pillar Count` `R²` | Lighting 3-cls Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `untrained_random_vit` | — | — | — | — | `0.254` / `0.284` / `0.713` | `0.462` / `0.366` | `-0.132` | `76.8%` |
| `sadl_on_v2` | **`22.94`** `[20.85, 25.03]` | **`24.11`** `[22.21, 26.01]` | `20.5` / `21.45` | `0.02278` (`3.42×`) | `0.261` / `0.352` / `0.855` | **`0.573` / `0.509`** | `-0.471` | `79.7%` |
| `sadl_off_v2` | **`8.28`** `[7.68, 8.88]` | **`9.05`** `[8.57, 9.53]` | `16.85` / `17.75` | `0.01995` (`4.46×`) | `0.394` / `0.424` / `0.884` | **`0.538` / `0.540`** | `-0.390` | `80.8%` |

- **Scale-invariant capacity proof:** Even after stripping all per-dimension scaling via correlation-matrix standardization, SADL sustains **`2.66×` higher pre-BN rank (`24.11` vs `9.05`)** with **zero 95% jackknife CI overlap** (`[22.21, 26.01]` vs `[8.57, 9.53]`).
- **High-DOF probe nuance:** Pre-BN `h` linear probes decode the **randomized Gold Tower `(x, z)`** cleanly above the untrained ViT baseline (`sadl_on_v2`: `0.573 / 0.509`; `sadl_off_v2`: `0.538 / 0.540` vs random ViT `0.462 / 0.366`), while `sadl_off_v2` scores higher on linear Steve `(x, z)` pose (`0.394 / 0.424` vs `0.261 / 0.352`). Global `pillar_count` fails from single-frame linear probes across all models (`-0.471` / `-0.390` vs random ViT `-0.132`), since pillars behind Steve or outside the single-frame FOV are unobserved.

![Dynamic v2 Scale-Invariant Rank & High-DOF Probes](data/fig_v2_rank_and_high_dof.png)

### 6.2 Latent Geodesic Distance Head `D_θ(z_a, z_b)` Around Obsidian Pillars (Zero GPS at Inference)

A 2-hidden-layer (3-linear-layer) MLP `D_θ(z_a, z_b)` trained strictly on frozen post-BN training embeddings `z` (using within-episode temporal steps plus privileged training-split GPS arrival anchors `dists ≤ 4.4` for 1/3 of batches, upweighting A*/Approach episodes `2.5×`) predicts macro-step geodesic distance to the canonical goal image. We evaluate it under two complementary protocols: **(a) arbitrary camera headings** across all 30 held-out validation episodes, and **(b) a dense 11×11 live arena grid scan** on one fixed central-pillar layout (pillar corner `(0, 0)`, tower corner `(6, 6)` / center `(+7, +7)`, `tick = 6000`) where every cell's camera is oriented directly toward the Gold Tower. **Crucial geometric baseline:** on this single central-pillar layout, oracle straight-line Euclidean GPS distance already correlates with A* at **`ρ = 0.9915` overall (`0.9831` behind the pillar)**, so `D_θ` (`0.9585 / 0.9717`) does *not* beat a GPS ruler—it shows that frozen JEPA latents recover spatial geometry where raw latent L2 (`||z - z_goal||`) breaks down:

| Arm (Frozen Encoder) | Offline 30-Ep Trajectory `D_θ` ρ (Occluded) | Offline Raw L2 ρ (Occluded) | **Live 11×11 Grid (113 cells, tower-facing) `D_θ` ρ** | **Live Grid Behind-Pillar (23 cells) `D_θ` ρ** | Live Grid Raw L2 ρ (Behind-Pillar) |
|---|---:|---:|---:|---:|---:|
| *Oracle Euclidean-GPS (ruler baseline)* | — | — | **`0.9915`** | **`0.9831`** | — |
| `sadl_on_v2` | `0.617` (`0.359`) | `0.469` (`0.153`) | **`0.9585`** | **`0.8562`** | `-0.1150` (`0.7839`) |
| `sadl_off_v2` | `0.660` (`0.383`) | `0.328` (`0.124`) | **`0.9717`** | **`0.8878`** | `-0.7444` (`-0.6586`) |

![Dense 11x11 Live Minecraft Geodesic Distance Heatmap](data/fig_v2_geodesic_heatmap.png)

### 6.3 Paired `n = 24` Live Dynamic Obstacle Benchmark (`SADL v2` vs `LeWM v2`) & 4-Controller Ablation

On 1–3 pillar dynamic layouts (`6–18` blk geodesic detours), official short-horizon `INTACT Direct` (`0/12`) and short-horizon `ARPredictor + D_θ CEM` (`0/12`) fail because at `frameskip = 2` a single forward macro-step moves only `0.23` blocks while yaw turns shift the full FOV, letting short-horizon optimization exploit yaw uncertainty instead of advancing. To evaluate frozen representation quality on live closed-loop obstacle navigation without fine-tuning either backbone, we train an identical lightweight **frozen-representation Behavioral Cloning (BC) & Arrival Brake readout** (`LatentPolicyHead` in `src/mc_sadl_jepa/policy_v2.py`, trained via Smooth-L1 on privileged training-split A*/Approach actions + BCE on GPS-labeled arrival `dist ≤ 4.0 & |yaw_err| ≤ 65°`, bypassing `ARPredictor` at inference; checkpoint selected on the 30-ep validation split with validation-split brake AUROC = `0.9320` for `sadl_on_v2`, `0.9467` for `sadl_off_v2`; note both calibrated thresholds hit the `0.55` lower bound of the `[0.55, 0.90]` calibration grid) paired with pure-visual `D_θ` 360° re-orientation search (`visual_search_360`), with compute-only policy latency `22.4–22.7 ms` (`~44 Hz`, excluding WebSocket RPC & capture) on MPS and zero GPS at inference.

**A. Paired `n = 24` Unseen Dynamic Layouts (Novel 1–3 Pillar / Tower / Lighting / Spawn Combinations; `15/24` Share an Exact Training Tower Corner, Max Nearest-Train Dist `1.0` blk; 15/24 Occluded):**

| Arm (Identical Frozen BC Readout) | Final Parked `≤ 4.5` blk (Wilson 95% CI) | Reached `≤ 4.5` blk | Occluded Detours Parked | **Median Final Tower Dist (blk)** | Mean Final Dist (blk) | Median Latency |
|---|---:|---:|---:|---:|---:|---:|
| `sadl_on_v2` | **`8/24` (33.3%)** `[0.180, 0.533]` | `10/24` (41.7%) | `4/15` | **`5.62`** | `8.58` | `22.4 ms` |
| `sadl_off_v2` | **`9/24` (37.5%)** `[0.212, 0.573]` | `11/24` (45.8%) | `3/15` | **`10.54`** | `11.28` | `22.7 ms` |

- **Statistical verdict (`SADL v2` vs `LeWM v2`):** On binary parked success (`≤ 4.5` blk), the two arms tie (`8/24` vs `9/24`, discordant `3 vs 4`, exact McNemar **`p = 1.0000`**). On continuous final proximity to the Gold Tower, `sadl_on_v2` finishes closer on **`16/24` paired layouts** (two-sided exact sign test `p = 0.1516`; `median 5.62` vs `10.54` blk; paired mean diff `-2.70` blk, exact $2^{24}$ two-sided sign-flip permutation on the mean difference **`p = 0.0898`** — directional hint only, not `p < 0.05`).
- **Metrics where `LeWM (SADL OFF)` outperformed `SADL ON` (full transparency):** `LeWM` achieved lower 1-step latent prediction MSE in both v1 (`0.0141` vs `0.0192`) and v2 (`0.0199` vs `0.0228`), higher linear Steve `(x, z)` pose R² in v2 (`0.394 / 0.424` vs `0.261 / 0.352`), higher Action-Swap AUROC in v1 (`0.980` vs `0.974`), slightly higher `D_θ` Spearman ρ (`0.9717` vs `0.9585` live grid; `0.660` vs `0.617` arbitrary headings), and higher validation-split BC brake AUROC (`0.9467` vs `0.9320`). Higher pre-BN effective rank under SADL does **not** automatically translate into superior dynamics MSE or downstream control in these bounded arenas.

**B. 4-Controller Ablation (`n = 12` Independent Paired Layouts, `seed + 500`, `sadl_on_v2`):**

| Controller Mode | Reached `≤ 4.5` blk | Final Parked `≤ 4.5` blk (Wilson 95% CI) | Median Min Dist (blk) | Median Final Dist (blk) | Early Latent Brake | Median Latency |
|---|---:|---:|---:|---:|---:|---:|
| `intact_direct` | `0/12` | **`0/12` (0.0%)** `[0.000, 0.242]` | `11.09` | `11.43` | `1/12` | `29.6 ms` |
| `cem_cold` | `0/12` | **`0/12` (0.0%)** `[0.000, 0.242]` | `8.60` | `12.46` | `2/12` | `36.3 ms` |
| `policy_no_brake` | `5/12` | **`5/12` (41.7%)** `[0.193, 0.680]` | `4.81` | `5.05` | `0/12` | `22.5 ms` |
| `policy_brake` | `5/12` | **`5/12` (41.7%)** `[0.193, 0.680]` | `6.70` | `6.70` | `5/12` | `22.7 ms` |

- **Important ablation disclosures:** (1) The `n=12` ablation uses an independent layout seed (`seed + 500`, not a subset of the `n=24` paired suite). (2) Pure-visual `visual_search_360` (initial `d0 > 22` scan + up to 2× mid-episode stall scans, extending total ticks beyond the 170-tick navigation loop up to `291` ticks in `n=12` and up to `308` ticks in `n=24`) was enabled **only** for `policy_brake` and `policy_no_brake`, not for `intact_direct` or `cem_cold`. (3) `intact_direct` and `cem_cold` had `D_θ` coast-braking enabled (clamped at `d_stop = 1.8`), causing false early aborts on `1/12` and `2/12` trials respectively. (4) Between the two BC modes, `policy_no_brake` **tied** `policy_brake` on success (`5/12`, `0%` overshoot) while achieving lower median final distance (`5.05` vs `6.70` blk)—the arrival brake saved steps (`5/12` early halts) without raising success rate.
- **Uncut Live Moving-Tower Showcase (tracked GIF: `data/demo_v2_moving_tower.gif`; local untracked full MP4: `outputs/v2_moving_tower_uncut.mp4`):** In one continuous zero-GPS take, `sadl_on_v2` (`policy_brake`) detours around the central pillar (corner `(0, 0)`) from `(-6.5, -5.5)` toward the Phase 1 tower (corner `(6, 6)` / center `(+7, +7)`; **Phase 1 `min = 4.57` blk, `final = 4.99` blk** — narrowly missing the `4.5` blk zone). The script then teleports the Gold Tower live to the opposite corner `(-6, -6)` (center `(-5, -5)`, an in-support corner seen during training), swaps the pre-captured canonical goal PNG, and initiates a pure-visual `D_θ` 360° scan; Steve detours back around the central obsidian pillar and brakes in front of the moved tower (**Phase 2 `min = 4.04` blk, `final = 4.04` blk, `stopped_in_zone = True`**).

![v2 Paired Live Benchmark and Controller Ablation](data/fig_v2_live_benchmark.png)

## 7. Honest Limitations & Scope

- **Single training seed per version:** Both v1 (`1,500` steps) and v2 (`3,000` steps) arms were trained under one matched seed (`3072`) on single-GPU A100 budgets. Offline CIs use cluster resampling (v1: 15-ep bootstrap; v2: 30-ep leave-one-episode-out jackknife `± 1.96 SE_jk` for spectral rank).
- **Why `SADL` vs `LeWM` ties on binary live success despite `2.66×` higher scale-invariant rank:** Even in our dynamic 1–3 pillar arena, `LeWM`'s pre-BN rank (`9.05`) plus nonlinear projector + `BatchNorm1d` (`17.75`) retains enough visual features for an identical 2-hidden-layer (3-linear-layer) BC readout to match binary arrival (`9/24` vs `8/24`, McNemar `p = 1.0`) and outperform `SADL` on `k=1` MSE, Steve linear pose, `D_θ` Spearman ρ, and brake AUROC—even though `SADL` preserves `2.66×` more pre-BN dimensions (`24.11` vs `9.05`) and finishes closer on `16/24` paired layouts (`median 5.62` vs `10.54` blk, mean diff `-2.70` blk, exact permutation `p = 0.0898`, sign test `p = 0.1516`).
- **Short-horizon `INTACT` & `ARPredictor` MPC limit vs. supervised BC readout:** In v1's open static room, official `INTACT Direct` reached `100%` (`3/3` Portal, `4/4` Goal-Swap). In v2's dynamic obstacle arena (`6–18` blk detours), our unsearched short-horizon `INTACT Direct` (`0/12`) and `ARPredictor CEM` (`0/12`) configurations failed due to yaw-rotation dominance at `frameskip = 2` (and were tested without `visual_search_360` and with active `D_θ` coast-braking, so `0/12` is not a general verdict on `zju3dv/SADL`); navigating unseen dynamic layouts required a frozen-representation supervised BC readout trained on training-split A* trajectories (bypassing `ARPredictor` at inference) plus `D_θ` visual search (`33–42%` live success; `4/15` occluded).
- **In-support tower coverage & oracle-heading grid scan:** Because 270 v2 training episodes cover `172/289` possible tower corners (`182/289` across all 300), live v2 test layouts evaluate novel `(pillars, tower, lighting, spawn)` combinations where `15/24` paired (`10/12` ablation) share an exact training tower corner (`max` nearest-train distance `1.0` blk; `0/24` strictly ≥ 2.5 blk OOD). Similarly, the live 11×11 geodesic grid scan (`ρ = 0.9585 / 0.9717`) evaluates tower-facing camera angles on one fixed layout where oracle Euclidean-GPS already scores `ρ = 0.9915` (`0.9831` occluded); arbitrary-heading held-out trajectories score `ρ = 0.617 / 0.660` (`0.359 / 0.383` occluded).
- **No survival / open-world generalization:** Both datasets live inside bounded `22×22`–`30×30` arenas; policies and probes apply strictly to this visual distribution, not open-world Minecraft survival.
- **What surprise measures:** The live meter quantifies conformal-calibrated latent prediction error `||predict(z_hist, a_hist) - z_{t+1}||^2 / d` — deviations from learned visual-action dynamics, not human symbolic physical reasoning.
