# minecraft-sadl-jepa

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/LoGebo/minecraft-sadl-jepa/blob/main/notebooks/Minecraft_3D_SADL_Colab_A100.ipynb)

End-to-end training and real-time in-game control of the official [`zju3dv/SADL`](https://github.com/zju3dv/SADL) world model (`LeWM + SADL + INTACT`, [arXiv:2611.21596](https://arxiv.org/abs/2611.21596), built on [LeWM](https://arxiv.org/abs/2603.19312)) inside **Minecraft Java Edition 1.21.1**.

No reward function, no GPS coordinates fed to the model, and no pixel decoder. The 20.9M-parameter model sees 224×224 first-person RGB frames from Minecraft's framebuffer (pre-HUD) and predicts next states in latent space given continuous 4D actions `[forward, strafe, dyaw, dpitch]`, running live on Apple Silicon MPS at **`55.9 ms` synchronized wall-clock median (`17.9 Hz` replanning — >5× faster than real-time for 300 ms replan chunks)**.

<table>
  <tr>
    <td align="center"><b>Live 4-Way Goal-Swap (Same Center Spawn, 4 PNGs)</b><br/><sub>4/4 cardinal goals reached ≤ 3.5 blk (2/4 final) · 14.37-blk separation</sub></td>
    <td align="center"><b>Live Visual Goal-Reaching (INTACT + SADL, MPS)</b><br/><sub>Trial 2 of 3 (arm mean min 1.76 blk): 13.7 → 1.12 blk (final 1.28)</sub></td>
    <td align="center"><b>Live Conformal Surprise Meter (/tp Glitch)</b><br/><sub>0 false alerts over 35 steps → +54.0σ (86.4×), p ≤ 0.005 (N=199 floor)</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="data/demo_goalswap_2x2.gif" width="270" alt="Live 4-Way Goal-Swap 2x2 split screen in Minecraft 3D"/></td>
    <td align="center"><img src="data/demo_portal_goal.gif" width="240" alt="Live INTACT + SADL goal reaching in Minecraft 3D"/></td>
    <td align="center"><img src="data/demo_surprise_tp.gif" width="240" alt="Live conformal latent surprise meter in Minecraft 3D"/></td>
  </tr>
</table>

## Headline Verified Findings

All offline tables are computed under one unified full-validation protocol (`3,390` exact held-out windows, `15`-episode cluster bootstrap 95% CIs, zero episode leakage) in [**`RESULTS.md`**](RESULTS.md), generated directly from [`data/logs/`](data/logs/).

- **Pre-BN capacity audit (non-overlapping 95% CIs):** Because `BatchNorm1d` equalizes per-dimension variances, it mechanically inflates post-BN rank (`z`), so representation capacity must be audited **pre-BN (`h` vs `h`)** on identical architectures and training budget (1× A100-40GB, global batch `256`, `1,500` steps/arm, seed `3072`, `eval` mode):
  - `sadl_on` reaches **`eff_rank(h) = 25.48`** (`95% CI [17.66, 26.21]`, `z = 21.70`).
  - `sadl_off` (SIGReg without SADL) plateaus at **`eff_rank(h) = 7.18`** (`[6.03, 7.26]`, **3.55× lower**) while post-BN `z` reads `15.22`.
  - `naive_no_reg` collapses to **`eff_rank(h) = 3.22`** (`[2.57, 3.87]`) and fails live Portal control **`0/3`** (`19.24` blk mean final distance, worse than random).
- **Zero-GPS spatial emergence over Untrained Random-Init ViT (all 135 train → all 15 val eps):** Episode-disjoint Ridge probe on `sadl_on` (`h` pre-BN) jumps over random-init ViT on every coordinate with zero CI overlap: `R²(x) = 0.456 → 0.822` (`+0.365`), `R²(z) = 0.257 → 0.774` (`+0.517`, **>3×**), and `R²(yaw) = 0.751 → 0.951` (`+0.201`) — also beating `sadl_off` pre-BN `h` (`0.813 / 0.683 / 0.943`).
- **Action-conditioned dynamics (not visual momentum):** On all `3,390` val windows, `sadl_on` beats copy-last-latent by **`11.24×`** at `k=1` and **`7.61×`** at `k=5` autoregressive steps (`0.5 s` ahead). Feeding `a_t = 0` matches `copy_last` (`0.21656` vs `0.21633`), while swapping real actions for shuffled actions explodes `k=1` MSE by **`23.38×`** (`0.01925 → 0.45007`).
- **Beats Raw Pixel-Diff on `/tp` AND Action-Swap glitches (exact same `val_test` pairs):**
  - On `/tp` (`dist > 4.0` blk, `1,264` pairs): JEPA `sadl_on` gets **`AUROC = 1.0000`, `TPR@5% = 100.00%`** (`FPR = 4.76%`), whereas Pixel-Diff gets `AUROC = 0.9307` and only **`28.72%` TPR@5%** (normal fast turns inflate pixel deltas). Live `/tp` spikes **`+54.04σ`** (`86.4×`, `p ≤ 0.005` floor of `N=199`, `0` false alerts); live obsidian `/wall` spawn spikes **`+6.75σ`** (`8.8×`).
  - On **Action-Swap** (`1,195` moving pairs paired with wrong cross-episode real action): even an oracle two-sided Pixel-Diff detector is mathematically blind (**`AUROC = 0.5000`**), while JEPA `sadl_on` scores **`AUROC = 0.9736`** (`90.46%` TPR@5%).
- **Live 4-Way Goal-Swap (`4/4` reached, `2/4` final):** From the exact same center spawn `(0, -60, 0, yaw=180°)`, swapping only the target PNG drives Steve in all 4 cardinal directions (`14.37`-block mean separation, `4/4` within `≤ 3.5` blocks; `gold` and `tree` overshoot slightly at tick 210 because INTACT has no stopping controller).

![Eval-Mode BatchNorm Lie and Forward MSE in 3D Minecraft](data/fig1_batchnorm_lie_minecraft3d.png)

## Repository Layout

- [`fabric-mod/`](fabric-mod/) — Fabric 1.21.1 client mod (`mc-jepa-bridge`) exposing `ws://127.0.0.1:8765`, capturing pre-HUD 224×224 frames in `WorldRenderEvents.END`, and stepping 1 tick per RPC call.
- [`src/mc_sadl_jepa/`](src/mc_sadl_jepa/) — Crash-safe per-episode HDF5 recorder (`collect.py`), exact `zju3dv/SADL` windowed dataset (`boundary_aware_raw_zero_left_pad_v1`, `ddof=1`, `hdf5_dataset.py`), episode-disjoint diagnostics & bootstrap CIs (`diagnostics.py`), and synchronized live MPS/CUDA controller + conformal HUD (`live_demo.py`).
- [`notebooks/Minecraft_3D_SADL_Colab_A100.ipynb`](notebooks/Minecraft_3D_SADL_Colab_A100.ipynb) — Single-GPU Colab notebook pinned to official `zju3dv/SADL` SHA `dc19e23622091251d84ce31cf69b6f8c9e5c493c`. Preloads the `2.04 GiB` LZF HDF5 (`5.07 GiB` uncompressed `uint8`) into Colab RAM + normalizes on GPU (`~0.73–0.75 s/step` on A100-40GB).
- [`scripts/`](scripts/) — Arena builder (`build_arena_and_collect.py`), 4-arm live demo suite (`run_all_live_demos.py`), reproducible 4-Way Goal-Swap runner (`run_goal_swap.py`), unified full-val stress-test & latency benchmark (`run_stress_tests.py`), vertical animation renderer (`render_reel_visuals.py`), and log-verified `RESULTS.md` generator (`generate_results_md.py`).
- [`data/dataset_qa_grid.png`](data/dataset_qa_grid.png) & [`data/minecraft_arena.report.json`](data/minecraft_arena.report.json) — Visual QA contact sheet and sync audit (`150` episodes, `36,150` frames, `0` dropped ticks).

<details>
<summary>Dataset QA sample grid (16 random frames across 36,150 recorded frames)</summary>
<p align="center"><img src="data/dataset_qa_grid.png" width="520" alt="Dataset 4x4 QA contact sheet"/></p>
</details>

## Quickstart

### 1. Build the Fabric mod (Java 21)

```bash
cd fabric-mod
./gradlew build
```

Drop `fabric-mod/build/libs/mc-jepa-bridge-1.0.0.jar` alongside Fabric API (`0.105.0+1.21.1`) into your Minecraft 1.21.1 Fabric `mods/` directory and launch into a Superflat Creative world (cheats enabled).

### 2. Install the Python package and run tests

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[ml,dev]"
pytest tests/ -v
```

Clone official `zju3dv/SADL` at the exact pinned commit for local MPS/CPU inference:

```bash
git clone https://github.com/zju3dv/SADL.git external/SADL
git -C external/SADL checkout dc19e23622091251d84ce31cf69b6f8c9e5c493c
```

### 3. Build the 30×30 arena and collect trajectories

```bash
python scripts/build_arena_and_collect.py --skip-collect
python -m mc_sadl_jepa.collect --episodes 150 --steps 240 --output data/minecraft_arena.h5
```

Every episode is flushed and closed cleanly on disk; pass `--resume` if a capture is interrupted.

### 4. Train on Google Colab (1× A100 recommended)

Upload `data/minecraft_arena.h5` to `MyDrive/minecraft_sadl_jepa/minecraft_arena.h5`, open [`notebooks/Minecraft_3D_SADL_Colab_A100.ipynb`](notebooks/Minecraft_3D_SADL_Colab_A100.ipynb) with an **A100** runtime (exact global batch 256), and run all cells.

### 5. Run live Minecraft demos, stress tests, and regenerate report

Download `exports/` from Drive into `./exports/`, keep Minecraft running (unpaused) in the arena world, and run:

```bash
python scripts/run_all_live_demos.py --ablation-arms sadl_off naive_no_reg
python scripts/run_goal_swap.py
python scripts/run_stress_tests.py
python scripts/render_reel_visuals.py
python scripts/generate_results_md.py
```

## Scope & Honest Limits

- Single training seed (`3072`), `n = 3` live Portal trials per arm (two-sided Fisher `p = 0.10`), and `n = 1` live `/tp` & `/wall` surprise episodes; offline metrics carry 15-episode cluster bootstrap 95% CIs.
- Trained and evaluated inside one 30×30 Superflat arena with fixed noon lighting and 6 landmarks — not open-world Minecraft survival. On this 3-DOF single room, `sadl_off` (`eff_rank(h) = 7.18`) still ties `sadl_on` (`25.48`) on live Portal control (`3/3`), whereas `naive_no_reg` (`3.22`) collapses completely (`0/3`).
- Moving the Gold Tower live to an unseen quadrant (`gold_moved_antigps`) caused `sadl_on` to head toward the original East quadrant (`6.74` vs `10.71` blocks), showing the encoder anchors on global static-arena geometry rather than OOD object tracking.
- INTACT plans short-horizon continuous motion (`horizon=5` macro-steps) without a stopping controller, inventory management, or block building (causing post-arrival orbit/overshoot on `gold_goal` and `gold`/`tree` in Goal-Swap).
- The surprise meter measures conformal-calibrated latent prediction residual (`||predict(z_hist, a_hist) - z_{t+1}||^2 / d`), i.e., deviations from learned visual-action dynamics rather than symbolic physical reasoning.

## References

- [`zju3dv/SADL`](https://github.com/zju3dv/SADL) — *SADL: On the Demand-Supply Geometry of Representation Collapse* (`arXiv:2611.21596`, Supply And Demand Loss + INTACT)
- [`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm) — *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels* (`arXiv:2603.19312`)
