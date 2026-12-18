# Verified Experiment Results

Every number on this page is generated directly from logged JSON outputs (`scripts/generate_results_md.py`). Nothing is hand-edited or extrapolated.

## 1. Real 3D Minecraft Dataset (`data/minecraft_arena.h5`)

- **Episodes:** `150` (`241` frames each, 20 TPS tick-locked, collected in 2 sessions: ep 0–75 + resumed ep 76–149)
- **Total RGB frames:** `36,150` at `224x224` (captured in `WorldRenderEvents.END` before HUD draw)
- **Sync & provenance audit:** `non_monotonic_episodes = 0`, `dropped_tick_gaps = 0`, `goals/*.png` exact matches in H5 = `0/4`; 13 of 36,000 transitions (`0.036%`, ep 7/94/95) had `|dyaw - Δyaw| > 0.05°` from brief macOS pointer focus jitter
- **File size & SHA256:** `2084.54 MB` · `a429fd68aaa44d0db11116d5b6264b7056ae1f4e61692722f8a214bc0271adee`
- **Pinned `zju3dv/SADL` SHA:** `dc19e23622091251d84ce31cf69b6f8c9e5c493c`

## 2. Offline Ablation on Held-Out Validation Episodes (`zju3dv/SADL`)

| Arm | Eff. Rank `h` (pre-BN) | Eff. Rank `z` (post-BN) | Rollout MSE (k=1) | Copy-Last Baseline MSE | Probe `R²(x)` (`z` / `h`) | Probe `R²(z)` (`z` / `h`) | `/tp` Glitch AUROC | TPR @ 5% FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `sadl_on` | `25.48` | `21.7` | `0.0193` | `0.21641` | `0.684 / 0.738` | `0.357 / 0.620` | `1.0` | `1.0` |
| `sadl_off` | `7.18` | `15.22` | `0.01417` | `0.19836` | `0.719 / 0.796` | `0.698 / 0.604` | `1.0` | `1.0` |
| `naive_no_reg` | `3.22` | `4.66` | `0.00229` | `0.01133` | `0.665 / 0.670` | `0.550 / 0.423` | `0.9995` | `0.9977` |

![Eval-Mode BatchNorm Lie & Forward MSE in 3D Minecraft](data/fig1_batchnorm_lie_minecraft3d.png)

## 3. Live In-Game Minecraft 3D Evaluations (Apple Silicon MPS)

### `portal_goal`
- `num_trials`: `3`
- `success_radius_blocks`: `3.5`
- `success_count`: `3`
- `mean_final_dist_blocks`: `2.216`
- `mean_min_dist_blocks`: `1.76`
- `trials`: `[{'mode': 'goal', 'device': 'mps', 'steps_executed': 210, 'start_xyz': [-4.0, -60.0, -4.0], 'final_xyz': [-2.364, -60.0, 10.592], 'initial_latent_error': 22.278409957885742, 'final_latent_error': 8.756063461303711, 'video_path': 'outputs/live_portal_goal.mp4', 'initial_dist_blocks': 13.601, 'final_dist_blocks': 2.85, 'min_dist_blocks': 1.959, 'success': True}, {'mode': 'goal', 'device': 'mps', 'steps_executed': 210, 'start_xyz': [5.5, -60.0, -3.5], 'final_xyz': [-1.072, -60.0, 9.7], 'initial_latent_error': 17.340442657470703, 'final_latent_error': 2.3974437713623047, 'video_path': 'outputs/live_portal_goal_t2.mp4', 'initial_dist_blocks': 13.656, 'final_dist_blocks': 1.28, 'min_dist_blocks': 1.122, 'success': True}, {'mode': 'goal', 'device': 'mps', 'steps_executed': 210, 'start_xyz': [-5.5, -60.0, 2.5], 'final_xyz': [-2.3, -60.0, 10.028], 'initial_latent_error': 18.148401260375977, 'final_latent_error': 5.089043140411377, 'video_path': 'outputs/live_portal_goal_t3.mp4', 'initial_dist_blocks': 8.515, 'final_dist_blocks': 2.519, 'min_dist_blocks': 2.198, 'success': True}]`

### `portal_random_baseline`
- `num_trials`: `3`
- `success_radius_blocks`: `3.5`
- `success_count`: `0`
- `mean_final_dist_blocks`: `8.995`
- `mean_min_dist_blocks`: `5.626`
- `trials`: `[{'mode': 'random_baseline', 'device': 'mps', 'steps_executed': 210, 'start_xyz': [-4.0, -60.0, -4.0], 'final_xyz': [-4.595, -60.0, 1.398], 'initial_latent_error': 22.278409957885742, 'final_latent_error': 21.679033279418945, 'video_path': 'outputs/live_portal_random_baseline.mp4', 'initial_dist_blocks': 13.601, 'final_dist_blocks': 8.883, 'min_dist_blocks': 4.675, 'success': False}, {'mode': 'random_baseline', 'device': 'mps', 'steps_executed': 210, 'start_xyz': [5.5, -60.0, -3.5], 'final_xyz': [-5.029, -60.0, 0.979], 'initial_latent_error': 17.355440139770508, 'final_latent_error': 19.3226318359375, 'video_path': 'outputs/live_portal_random_baseline_t2.mp4', 'initial_dist_blocks': 13.656, 'final_dist_blocks': 9.467, 'min_dist_blocks': 3.854, 'success': False}, {'mode': 'random_baseline', 'device': 'mps', 'steps_executed': 210, 'start_xyz': [-5.5, -60.0, 2.5], 'final_xyz': [4.159, -60.0, 1.431], 'initial_latent_error': 18.148447036743164, 'final_latent_error': 26.284273147583008, 'video_path': 'outputs/live_portal_random_baseline_t3.mp4', 'initial_dist_blocks': 8.515, 'final_dist_blocks': 8.636, 'min_dist_blocks': 8.348, 'success': False}]`

### `gold_goal`
- `mode`: `goal`
- `device`: `mps`
- `steps_executed`: `210`
- `start_xyz`: `[-5.0, -60.0, 4.0]`
- `final_xyz`: `[7.555, -60.0, -5.713]`
- `initial_latent_error`: `11.164963722229004`
- `final_latent_error`: `5.392266273498535`
- `video_path`: `outputs/live_gold_goal.mp4`
- `initial_dist_blocks`: `14.56`
- `final_dist_blocks`: `5.893`
- `min_dist_blocks`: `2.994`

### `gold_moved_antigps`
- `mode`: `goal`
- `device`: `mps`
- `steps_executed`: `210`
- `start_xyz`: `[1.0, -60.0, 2.0]`
- `final_xyz`: `[4.208, -60.0, -4.74]`
- `initial_latent_error`: `18.690895080566406`
- `final_latent_error`: `14.393841743469238`
- `video_path`: `outputs/live_gold_moved_antigps.mp4`
- `initial_dist_blocks`: `10.259`
- `final_dist_blocks`: `10.711`
- `min_dist_blocks`: `10.288`
- `dist_to_old_gold_blocks`: `6.74`
- `dist_to_new_gold_blocks`: `10.711`

### `surprise_tp`
- `device`: `mps`
- `null_mean`: `0.023669`
- `null_std`: `0.03741`
- `glitch_step`: `{'step': 36, 'residual': 2.045143, 'z_score': 54.036, 'p_value': 0.005, 'is_glitch_step': True}`
- `pre_glitch_min_p`: `0.02`
- `pre_glitch_false_alerts_p01`: `0`
- `video_path`: `outputs/live_surprise_tp.mp4`

### `surprise_wall`
- `device`: `mps`
- `null_mean`: `0.019451`
- `null_std`: `0.02234`
- `peak_post_wall_step`: `{'step': 36, 'residual': 0.170321, 'z_score': 6.753, 'p_value': 0.005, 'is_glitch_step': True}`
- `video_path`: `outputs/live_surprise_wall.mp4`

## 4. Honest Limitations

- **In-distribution arena:** Training data comes from a single 30x30 Superflat arena with fixed noon lighting and 6 landmarks. Policies and latent probes are valid inside this visual distribution, not open-world Minecraft survival.
- **What surprise measures:** The live surprise meter tracks conformal-calibrated latent prediction residual `||predict(z_hist, a_hist) - z_{t+1}||^2 / d`. It flags transitions that violate the learned visual-action dynamics, not human symbolic physics.
- **Short-horizon control:** INTACT plans over a 5-macro-step horizon (10 ticks) without an external pathfinder or inventory controller; it navigates toward visible landmarks, not multi-stage crafting or block building.
