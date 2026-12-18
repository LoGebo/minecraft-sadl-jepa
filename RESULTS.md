# Verified Experiment Results

Every number on this page is generated directly from logged JSON outputs (`scripts/generate_results_md.py`). Nothing is hand-edited or extrapolated.

## 1. Real 3D Minecraft Dataset (`data/minecraft_arena.h5`)

- **Episodes:** `150` (`241` frames each, 20 TPS tick-locked, collected in 2 sessions: ep 0–75 + resumed ep 76–149)
- **Total RGB frames:** `36,150` at `224x224` (captured in `WorldRenderEvents.END` before HUD draw)
- **Sync & provenance audit:** `non_monotonic_episodes = 0`, `dropped_tick_gaps = 0`, `goals/*.png` exact matches in H5 = `0/4`; 13 of 36,000 transitions (`0.036%`, ep 7/94/95) had `|dyaw - Δyaw| > 0.05°` from brief macOS pointer focus jitter
- **File size & SHA256:** `2084.54 MB` · `a429fd68aaa44d0db11116d5b6264b7056ae1f4e61692722f8a214bc0271adee`
- **Pinned `zju3dv/SADL` SHA:** `dc19e23622091251d84ce31cf69b6f8c9e5c493c`

## 2. Offline Ablation (`zju3dv/SADL`)

_Pending Colab run — pull `exports/all_arms_summary.json` from Google Drive and re-run `scripts/generate_results_md.py`._

## 4. Honest Limitations

- **In-distribution arena:** Training data comes from a single 30x30 Superflat arena with fixed noon lighting and 6 landmarks. Policies and latent probes are valid inside this visual distribution, not open-world Minecraft survival.
- **What surprise measures:** The live surprise meter tracks conformal-calibrated latent prediction residual `||predict(z_hist, a_hist) - z_{t+1}||^2 / d`. It flags transitions that violate the learned visual-action dynamics, not human symbolic physics.
- **Short-horizon control:** INTACT plans over a 5-macro-step horizon (10 ticks) without an external pathfinder or inventory controller; it navigates toward visible landmarks, not multi-stage crafting or block building.
