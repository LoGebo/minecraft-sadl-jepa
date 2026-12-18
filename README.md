# minecraft-sadl-jepa

Training and running the official [`zju3dv/SADL`](https://github.com/zju3dv/SADL) world model (`LeWM + SADL + INTACT`, [arXiv:2611.21596](https://arxiv.org/abs/2611.21596), built on [LeWM](https://arxiv.org/abs/2603.19312)) live inside **Minecraft Java Edition 1.21.1**.

No reward function, no GPS coordinates fed to the model, and no pixel decoder. The encoder sees 224×224 first-person RGB frames straight off Minecraft's framebuffer (before HUD rendering) and predicts next states in latent space given continuous 4D actions `[forward, strafe, dyaw, dpitch]`.

## What this repo actually contains

- [`fabric-mod/`](fabric-mod/) — Self-contained Fabric 1.21.1 client mod (`mc-jepa-bridge`) that exposes a local WebSocket (`ws://127.0.0.1:8765`), captures clean 224×224 frames in `WorldRenderEvents.END` (before HUD draw), and executes exactly one tick per RPC step.
- [`src/mc_sadl_jepa/`](src/mc_sadl_jepa/) — Crash-safe per-episode HDF5 collector (`collect.py`), exact `stable_worldmodel` / `zju3dv/SADL` windowed dataset with `boundary_aware_raw_zero_left_pad_v1` (`hdf5_dataset.py`), diagnostics (`diagnostics.py`), and the local Apple Silicon MPS / CUDA live controller + conformal surprise HUD (`live_demo.py`).
- [`notebooks/Minecraft_3D_SADL_Colab_A100.ipynb`](notebooks/Minecraft_3D_SADL_Colab_A100.ipynb) — Single-GPU Colab notebook that clones official `zju3dv/SADL` unmodified, trains three arms on the same held-out episode split (`sadl_on`, `sadl_off`, `naive_no_reg`), evaluates effective rank (`h` pre-BN vs `z` post-BN), rollout MSE against a copy-last-latent baseline, linear probes for `(x, z, yaw)`, and `/tp` anomaly AUROC, then exports lightweight checkpoints (`~80 MB`) for local live inference.
- [`scripts/`](scripts/) — Arena builder (`build_arena_and_collect.py`), live demo suite (`run_all_live_demos.py`), dark-mode animation renderer (`render_reel_visuals.py`), and log-driven `RESULTS.md` generator (`generate_results_md.py`).
- [`RESULTS.md`](RESULTS.md) — Auto-generated strictly from logged JSON outputs (`data/minecraft_arena.report.json`, `exports/all_arms_summary.json`, `outputs/live_demos_summary.json`).

## Pipeline overview

```text
Minecraft Java 1.21.1 + mc-jepa-bridge (ws://127.0.0.1:8765)
   │  224x224 RGB (pre-HUD) + raw [forward, strafe, dyaw, dpitch] (1 tick/step)
   ▼
data/minecraft_arena.h5 (150 episodes, 36,150 frames, 0 dropped ticks)
   │
   ▼  Train on 1x A100 (global batch 256, exact zju3dv/SADL model classes)
exports/{sadl_on, sadl_off, naive_no_reg}/
   │
   ▼  Live inference on macOS Apple Silicon MPS (~20.7 ms / 48 Hz for horizon=5)
1. Goal-reaching from a target PNG (INTACT Direct vs matched random baseline)
2. Conformal-calibrated latent surprise meter (/tp and sudden obsidian wall)
3. 3D PCA latent manifold + BatchNorm effective-rank ablation
```

## Quickstart

### 1. Build the Fabric mod (Java 21)

```bash
cd fabric-mod
./gradlew build
```

Copy `fabric-mod/build/libs/mc-jepa-bridge-1.0.0.jar` alongside Fabric API (`0.105.0+1.21.1`) into your Minecraft 1.21.1 Fabric instance's `mods/` directory and launch into a Superflat Creative world (cheats enabled).

### 2. Install the Python package and verify tests

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[ml,dev]"
pytest tests/ -v
```

Clone official `zju3dv/SADL` locally for MPS/CPU inference:

```bash
git clone --depth 1 https://github.com/zju3dv/SADL.git external/SADL
```

### 3. Build the 30×30 arena and record trajectories

```bash
python scripts/build_arena_and_collect.py --skip-collect
python -m mc_sadl_jepa.collect --episodes 150 --steps 240 --output data/minecraft_arena.h5
```

Every episode is flushed and closed cleanly on disk; pass `--resume` if a capture is interrupted.

### 4. Train on Google Colab (1× A100 recommended)

Upload `data/minecraft_arena.h5` to `MyDrive/minecraft_sadl_jepa/minecraft_arena.h5`, open [`notebooks/Minecraft_3D_SADL_Colab_A100.ipynb`](notebooks/Minecraft_3D_SADL_Colab_A100.ipynb) with an **A100** runtime (preserves exact global batch 256), and run all cells.

### 5. Run live Minecraft demos and render visuals

Download `exports/` from Drive into `./exports/`, keep Minecraft running in the arena world, and execute:

```bash
python scripts/run_all_live_demos.py
python scripts/render_reel_visuals.py
python scripts/generate_results_md.py
```

## Scope & honest limits

- Everything is trained and evaluated inside a single 30×30 Superflat arena with fixed noon lighting and 6 visual landmarks — not open-world survival Minecraft.
- The surprise meter measures conformal-calibrated latent prediction error (`||predict(z_hist, a_hist) - z_{t+1}||^2 / d`), i.e., deviations from learned visual-action dynamics rather than symbolic physical reasoning.
- INTACT handles short-horizon continuous navigation toward visible goal images; it does not manage inventory, crafting, or multi-step block building.

## References

- [`zju3dv/SADL`](https://github.com/zju3dv/SADL) — *SADL: Spectral-Aligned Dynamics Learning & INTACT* (`arXiv:2611.21596`)
- [`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm) — *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from Pixels* (`arXiv:2603.19312`)
