# SuperMimic-Reproduced

An independent reproduction of **SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model** ([arXiv:2610.28480](https://arxiv.org/abs/2610.28480), CoRL 2026), built on [mjlab](https://github.com/mujocolab/mjlab) / MuJoCo Warp. The original reproduction was implemented from the paper before the official code was released.

The experimental branch `feat/official-window-value-normalization` adapts the newly released [official SuperMimic](https://github.com/HybridRobotics/supermimic): window-value reset sampling, WM/actor input normalization, LayerNorm/GELU hidden layers, analytic soft termination and critic value bounds. Fresh Khan training now uses `q_target=q_ref_raw(t+1)+0.5*decoder_residual`; the clean reference bypasses encoder noise and running normalization. See [Khan branch configuration and training commands](docs/KHAN_OFFICIAL_PORT.md). The benchmark results below describe the earlier reproduction, not this unbenchmarked training configuration.

![G1 policy tracking BONES-SEED motions](media/g1_boneseed_highlights.gif)

*One policy, trained with the paper's observation layout on the full BONES-SEED set (129.9k clips) in 7.1 h on 4×RTX 5090. Solid robot: the policy in simulation (MuJoCo Warp, deterministic Appendix-F protocol). Blue ghost: the reference motion. Clips: high jump, getting up from lying face-down, 360° spin, one-leg hopping, a jog into a 270° turning jump and a drop to a crawl, inchworm. A longer cut with 18 motions (also dance turns, frog jumps, push-ups, kneeling, moonwalk, …) is in [`media/g1_boneseed_showcase.mp4`](media/g1_boneseed_showcase.mp4).*

## Headline results

Evaluation follows the paper's Appendix F: every clip is played once from its first frame, deterministic policy, no noise, no domain randomization; **normalized return** = Σ step reward / (0.1 × steps), 1.0 is perfect tracking; a clip *fails* when the training termination fires.

| Benchmark | Ours | Paper |
|---|---|---|
| **BONES-SEED, full set, paper observations** (4×RTX 5090, 7.1 h ≈ 28 GPU·h, 100k iterations) | **0.930** normalized return, **145 / 129,491 failures (0.11 %)** | >0.90, 25 / 129,514 (0.02 %) on 1×H100 in 3 h; 0 failures on 2×H100 in 9.8 h |
| LAFAN1, 40 whole clips (100–300 s), paper observations (1×5090) | 0.56–0.59, 3–9 / 40 failures (three independent runs) | 0.82 on 1×H100 in 1.2 h (Fig. 4a) |
| LAFAN1, 40 whole clips, + anchor-relative observations (1×5090, 3.3 h) | 0.904, 3 / 40 failures | not comparable (extra observation) |
| World-model 8-step open-loop normalized error | 0.0065–0.0099 | 0.007–0.011 |

Other measurements: 4096 environments simulate at ~2×10⁵ env-steps/s on one 5090; one compiled imagination forward+backward (batch 2048, H=32) takes 0.33 s; 4-GPU data parallelism (explicit gradient all-reduce, no NVLink) reaches 91 % scaling efficiency.

Three findings that the numbers above depend on:

- **Proprioception-only observations drift on long clips.** The paper's policy observation (Table A.1) has no state estimate. On whole 100–300 s LAFAN1 clips the yaw error exceeds 15° within ~9 s, after which the world-frame root and velocity reward terms cannot be earned; the whole-clip return saturates at ~0.58 in three independent runs. Adding BeyondMimic's anchor-relative pose (9 extra goal dims) lifts it to 0.904. BONES-SEED clips are short (median 5.8 s), so the same policy design reaches 0.93 there. We therefore report BONES-SEED with the paper's observations as the headline and label the anchor-observation runs as not comparable.
- **The paper's name filter includes acrobatics.** Our first filter kept SONIC's acrobatics keywords (cartwheel, handstand, safety roll, …), giving 129,943 clips vs the paper's 129,514. Those 452 clips account for 350 of our 495 failures (handstand 134/134, cartwheel 108/120). With the keywords restored the count is 129,491 (23 off the paper) and the failure rate 0.11 %; the filter script now matches.
- **The remaining gap is concentrated in flips.** Of the 145 failures, all 54 flip clips fail (the paper reports 1 failure on 44 flips after 3 h). Training return had plateaued at 0.81 with the learning rate not yet decayed (stopped at 100k of 320k scheduled iterations); longer training with the cosine decay is the obvious next step.

The headline checkpoint (100k iterations, 223 MB) is attached to the [GitHub release `e8-boneseed-100k`](https://github.com/CuboiLeo/SuperMimic-Reproduced/releases/tag/e8-boneseed-100k); it loads directly into `scripts/eval_benchmark.py`, `scripts/play.py` and the media scripts below.

Full per-experiment logs (configs, curves, checkpoints, failure breakdowns, dead ends) are in [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) (Chinese).

## What is implemented

Paper section → code. Everything is torch; nothing from rsl_rl.

| Paper | Implementation |
|---|---|
| Appendix E data: LAFAN1 (2.45 h) and BONES-SEED (142k CSV → 129.9k clips / 264 h after name + feasibility filters) | `scripts/data/csv_to_npz_batch.py`, `filter_bones_seed.py`, `build_library.py`; `src/supermimic/data/` (own vectorized slerp: mjlab's returns early on near-identical quaternions and lags the pose by a frame) |
| Multi-clip motion library, K=10 future-frame goal, return-based reset sampling over 1 s bins (50 % uniform / 40 % softmax(−25 G/Gmax) / 10 % memory) | `src/supermimic/envs/mdp/motion_library.py` (fp16 compact library kept on GPU with online FK), `commands.py` |
| Table A.1–A.4 observations, BeyondMimic reward (8 terms), termination (\|Δh\| > 0.25 m or tilt > 0.8), sim context ξ = friction / joint offsets / torso CoM | `src/supermimic/envs/mdp/{observations,rewards,terminations}.py`, `sim_context.py`, `state_io.py` |
| Differentiable G1 FK (positions and velocities), matches MuJoCo to 1e-10 in fp64 | `src/supermimic/kinematics/g1_fk.py` |
| World model: MLP dynamics on heading-canonical features with explicit integration, learned termination head, **analytic** reward and observation heads through the FK; k=8 autoregressive loss (Eq. 1) | `src/supermimic/world_model/` |
| Imagination: H=32 BPTT actor update with survival weighting and critic bootstrap (Eq. 2), TD(λ=0.95) critic (Eq. 3), `torch.compile`d fwd+bwd | `src/supermimic/imagination/` |
| Algorithm A.1 loop, UTD 0.4, Table A.5/A.6 hyper-parameters, cosine LR decay, torchrun data parallelism (one simulator per rank, explicit all-reduce, lr × √world) | `src/supermimic/training/loop.py`, `src/supermimic/scripts/train.py` |
| Appendix F benchmark, push test, drift diagnostic, interactive replay | `src/supermimic/eval/benchmark.py`, `scripts/eval_benchmark.py`, `eval_push.py`, `diag_drift.py`, `play.py` |

Deviations and choices the paper leaves open (U1–U20 in [`docs/PAPER_SPEC.md`](docs/PAPER_SPEC.md), decisions D1–D20 in [`docs/REPRODUCTION_PLAN.md`](docs/REPRODUCTION_PLAN.md)) are recorded with their reasons; the ones that changed after measurement are in the experiment log. Not done: velocity interface and distillation, PPO baselines, the H×critic ablation, real-robot deployment.

## Setup

Python 3.12 with [`uv`](https://docs.astral.sh/uv/). Pinned: torch 2.14.1+cu130, mujoco 3.16, warp 1.18, mjlab commit `8bb2bc9` (see `[tool.uv.sources]` in `pyproject.toml`). Tested on RTX 5090 (driver 580). If your system `PYTHONPATH` carries other Python packages (e.g. ROS), prefix commands with `env -u PYTHONPATH`.

```bash
uv sync --group dev
env -u PYTHONPATH uv run pytest tests -q
```

For a small CUDA training check on the existing LAFAN1 data:

```bash
env -u PYTHONPATH uv run python scripts/smoke_train.py
```

This runs 32 environments for 16 steps, performs five world-model / actor / critic updates,
checks finite metrics and changed parameters, and reloads the saved checkpoint. Results are
saved to `logs/smoke_lafan1/summary.json`; use `--run-name` for another run. See
[`docs/LOCAL_SETUP.md`](docs/LOCAL_SETUP.md) for the local setup and validation record and
[`docs/LAFAN1_DATA.md`](docs/LAFAN1_DATA.md) for the NPZ schema and full dataset audit.

### Khan_mini robot asset

The local Khan_mini URDF is converted to `assets/robots/khan_mini/` with its original
27 joints, visual meshes, inertias and `Khan_mini_CFG` actuator settings. Preview it
in mjlab with:

```bash
env -u PYTHONPATH uv run python scripts/preview_khan_mini.py --viewer native --steps 0
```

See [`docs/KHAN_MINI.md`](docs/KHAN_MINI.md) for rebuilding, headless GPU checks,
the Python entity API and the asset configuration.

The retargeted Khan LAFAN1 joblib pack can be converted with
`uv run python scripts/data/convert_khan_pkl.py` and independently checked with
`uv run python scripts/data/validate_khan_dataset.py`. The generated 27-joint,
45-body NPZ data and validation results are described in
[`docs/KHAN_LAFAN_DATA.md`](docs/KHAN_LAFAN_DATA.md).

Replay the converted reference directly in mjlab, with foot-ground clearance
shown in the viewer (Space to play/pause, arrow keys to inspect frames):

```bash
env -u PYTHONPATH uv run python scripts/replay_khan_npz.py \
  --npz data/npz/khan_mini/lafan1/walk1_subject1.npz --viewer native --geometry both --loop
```

See [`docs/KHAN_REPLAY.md`](docs/KHAN_REPLAY.md) for headless MP4 export and the
full-dataset ground audit. Replay is kinematic and preserves the original heights.

Khan training keeps the original hidden layers and optimizer settings, with 15 tracked
bodies including `Neck_pitch_Link`, `base_link` as root/anchor, and explicit neck
position/velocity rewards. COM randomization remains on `waist_yaw_Link`.
Khan now defaults to the Isaac observation layout: five reference frames give a
155-dimensional goal with no reference noise in either simulation or imagination;
five future anchor orientations plus five sensor-history
frames give a 465-dimensional policy input. Actor angular/joint velocity scales
are 0.5/0.2, matching SuperMimic. The critic receives clean command, future orientation
and five frames of reference velocities/gravity alongside canonical state and context,
plus 78 current tracking-error features (545 dimensions in total). The layout name does not imply Isaac's original scales.
The dynamics model separately consumes 125 values: canonical physical state67,
noisy normalized command27 (before actuator delay) and normalized context31. It uses the original
fixed state scales and does not consume noisy actor observations or reference goals.

```bash
env -u PYTHONPATH uv run sm-train --robot khan_mini --run-name khan_lafan1_delay_convex
env -u PYTHONPATH uv run python scripts/smoke_train_khan.py
```

Current fresh-training defaults use an encoder with hidden widths `1024,512,256`,
a decoder with `2048,1024,512,256`, and actor EMA decay `0.995`.
Collection and optimization use the live actor; eval/play/ONNX export prefer saved
EMA weights (`--policy-weights live` selects live explicitly). Existing checkpoints
keep their saved architecture. Use a new run for the compact encoder; see
[`docs/KHAN_ACTOR_EMA.md`](docs/KHAN_ACTOR_EMA.md) for server commands and resume rules.
The InstantTrack evaluation-guided reset review is in
[`docs/INSTANTTRACK_RESET_REVIEW.md`](docs/INSTANTTRACK_RESET_REVIEW.md);
this update keeps the existing Khan reset sampler.

The smoke command keeps production hidden layers, batches, H=32 and UTD=0.4, with
32 environments for 50 steps; activation recomputation stays off by default.
See [`docs/KHAN_ISAAC_OBSERVATIONS.md`](docs/KHAN_ISAAC_OBSERVATIONS.md) for exact
coordinates, term order, noise/scales and remaining differences from Isaac PPO;
[`docs/KHAN_TRAINING.md`](docs/KHAN_TRAINING.md) covers rewards and optimization.
Khan's `train_ret` divides by `0.112 * executed_steps`, so its theoretical maximum
remains 1.0. G1 retains its original observations and 0.1 reward upper bound.
TensorBoard records each weighted physical reward under `train/reward_terms/episode`,
`train/reward_terms/first_step`, and `train/reward_terms/post_first_step`. Each phase
averages completed episodes equally and divides each episode's per-step mean by the
robot's reward upper bound. Single-step episodes contribute to the first two groups.
`train/reward_terms/episode_sum_error` tracks roundoff between the sum of the full
episode terms and `train/episode_norm_return`.
The historical version-4 clean-goal configuration passed 168 tests and an 8-environment, 50-step
production-network smoke run, including model/optimizer/sampler restoration.
The run confirmed dynamics input125, goal155, prop465, decoder497 and critic467.
Activation recomputation was explicitly enabled for that local 12 GB test;
the formal server command leaves it off. The linked observation document separates
historical validation from earlier noisy-goal and 287-input critic versions, and
records the warnings and validation limits.

Fresh training retains the official `window_value` reset sampler (20 physical
steps per update, count memory 256). Both Khan server launchers also accept
`--reset-sampler partymimic` to select the cluster-balanced and failure-aware
sampler adapted from [PartyMimic](https://github.com/Roboparty/PartyMimic), commit
`8ee98945`. Its defaults are 24 clusters, cluster power 0 and failure share 0.3.
The five bin features are root height mean/std, log horizontal root speed,
absolute world-z angular velocity and log joint-speed norm. Nonempty clusters
receive equal exploration mass; bins are uniform within each cluster. With
failure history, the default distribution is `0.35 cluster + 0.28 return +
0.07 history + 0.30 failure`. Failure rates are measured at the episode-ending
bin and reset mass moves to its preceding legal bin in the same clip. Episode
start returns use mean-reward continuation at normal cutoffs. Without failure
history, the full `0.5 cluster + 0.4 return + 0.1 history` mixture is retained.

The port keeps Khan's merged tails and strict H32 reset eligibility. Clustering
runs once on CPU without consuming the simulation RNG; checkpointed labels,
features, returns, failure rates and actual reset counts are restored together.
The sampler contract fingerprints the reference contents as well as bin layout.
Resume inherits the saved algorithm and parameters; switching algorithms
requires a new run. TensorBoard records both per-cluster probabilities and
cumulative actual reset shares.

On `codex/khan-party-poststep`, fresh Khan training uses the PartyMimic
control-step convention. At source frame `f` the actor takes its action.
The physical or imagined next state is scored against `f+1`. Reaching the
inclusive final frame earns the last reward and ends the clip in that step.
An N-frame clip played from frame zero therefore has N−1 transitions. Replay
action rows carry the source frame. An imagined window ending exactly at the
clip boundary uses zero continuation for both the actor and critic targets.
Earlier 32-step windows retain their critic bootstrap. Evaluation reads the
timing from the checkpoint; older checkpoints without the field use `legacy`.

```bash
bash scripts/training/train_khan_compact_server.sh \
  --library data/pt/khan_combined_8452_compact_optimized.pt \
  --run-name khan_8452_adam_drv4_delay20_sharedfeet_partywm1024_optimized_no_seconddiff_partyreset_poststep_4096 \
  --num-envs 4096 --reference-timing post_step --optimizer adam \
  --wm-representation partymimic --no-ankle-action-second-diff \
  --reset-sampler partymimic --reset-diversity-clusters 24 \
  --reset-cluster-power 0 --reset-failure-share 0.3
```

This option does not guarantee more single-leg practice. The reference-only
features omit foot support and static pose: on the current optimized library,
the 12 name-selected balance/single-leg clips have 0.340% initial reset mass,
versus 0.434% in the previous trained window sampler's final snapshot. These
are different training stages, not a comparison of trained policy quality.
Simulation-successful but hardware-unstable motions cannot trigger the failure
share through their hardware outcomes. Existing return-sampler history is in
[`docs/KHAN_SERVER_TRAINING.md`](docs/KHAN_SERVER_TRAINING.md#起始-bin-采样器2026-11-02).

For server training, use
`bash scripts/training/train_khan_server.sh --num-envs 4096 --run-name khan_lafan1_delay_convex`.
See [`docs/KHAN_SERVER_TRAINING.md`](docs/KHAN_SERVER_TRAINING.md) for deployment,
dry-run, a 50-step verification and checkpoint resume. The legacy 9-dimensional
anchor goal is replaced by the 30-dimensional future orientation in policy inputs.
Khan now randomizes actuator delay over 0/5/10/15/20 ms per environment and fused
actuator group, held for each episode. Nominal evaluation disables delay. The world
model and imagination keep context31/input125 and approximate this hidden delay
without an explicit queue. Each physical tracking reset starts the robot 5 cm above
the unmodified reference, including evaluation resets; reference goals stay unchanged.
Each foot uses separate convex rear and forefoot colliders. The measured sole stays
87 mm wide behind the flare and reaches 105 mm at the forefoot. The instep follows
the original CAD. [3D comparison](media/khan_sole_comparison_3d.png) ·
[Top view and widths](media/khan_sole_top_view.png)

Start a **new run**: the Khan version-5 checkpoint contract records these physics
settings and the expanded critic. Version-4 checkpoints, including the existing
clean-goal 100k policy, cannot resume, evaluate or export under this configuration;
use their matching historical checkout for those operations.
The old 40k policy's frozen-model replay and 90 push-test conditions are documented in
[`docs/KHAN_40K_ROBUSTNESS.md`](docs/KHAN_40K_ROBUSTNESS.md); they do not evaluate the new training configuration.
Legacy full-clip benchmarks use an isolated Git snapshot, leaving the current training
checkout unchanged; commands and the 100k comparison are in
[`docs/KHAN_LEGACY_BENCHMARK.md`](docs/KHAN_LEGACY_BENCHMARK.md).

Play a named motion directly from a compact PT library with online reference FK:

```bash
env -u PYTHONPATH -u PYTHONHOME MUJOCO_GL=glfw .venv/bin/python scripts/play_pt.py \
  --ckpt logs/khan_bones_seed_pt/ckpt_0100000.pt \
  --library data/pt/khan_combined_8452_compact.pt \
  --clips lafan1__fightAndSports1_subject4 --viewer native
```

Only selected motions are loaded onto the GPU; no NPZ conversion is needed.
See [`docs/KHAN_PT_TO_NPZ.md`](docs/KHAN_PT_TO_NPZ.md) for multiple motions,
browser playback and bounded smoke tests. The existing NPZ `scripts/play.py` is unchanged.

Export the current Khan actor and ordered robot parameters as a single FP32 ONNX:

```bash
uv sync --extra export
env -u PYTHONPATH .venv/bin/python scripts/export_onnx.py \
  --ckpt logs/khan_lafan1_delay_convex/ckpt_latest.pt \
  --out exports/khan_mini/ckpt_latest.onnx
```

The default interface is `obs[batch,620] = [goal155, policy_obs465]` to
`actions[batch,27]`; ONNX Runtime parity checks run before the file is published.
See [`docs/KHAN_ONNX_EXPORT.md`](docs/KHAN_ONNX_EXPORT.md) for input offsets,
single/split input exports and the joint-order/scale differences from the older
Isaac ONNX. Reference motions remain external to the model.

### Data

Neither dataset is redistributed here.

| Dataset | Source | Result |
|---|---|---|
| LAFAN1, 40 clips retargeted to the G1 (30 fps CSV) | HF [`lvhaidong/LAFAN1_Retargeting_Dataset`](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset), folder `g1/` | `data/npz/lafan1/`, 2.451 h |
| BONES-SEED, 142,220 clips (120 fps CSV) | HF [`bones-studio/seed`](https://huggingface.co/datasets/bones-studio/seed), `g1.tar.gz` | 50 Hz npz → name + feasibility filter → 129,491 clips → fp16 compact library `data/library/bones_seed_compact.pt` (6.7 GB, resident on GPU) |

```bash
uv run python scripts/data/csv_to_npz_batch.py --help
uv run python scripts/data/filter_bones_seed.py --help
uv run python scripts/data/build_library.py --help
```

### Training

```bash
# LAFAN1, paper observations, one GPU
env -u PYTHONPATH uv run sm-train --run-name lafan1 --data.npz-dir data/npz/lafan1 \
  --env.num-envs 4096 --policy-trainer.batch-size 4096 --schedule.max-hours 3

# BONES-SEED, full set, 4 GPUs (one process per GPU; this is the headline run)
env -u PYTHONPATH uv run torchrun --nproc_per_node 4 -m supermimic.scripts.train --run-name boneseed \
  --data.library data/library/bones_seed_compact.pt --env.num-envs 4096 --policy-trainer.batch-size 2048

# Options: --env.anchor-obs (BeyondMimic anchor-relative observation, deviates from the paper), --resume <ckpt>
```

Defaults follow Table A.5/A.6: 4096 environments, H=32, UTD 0.4, γ=0.99, critic 5 epochs × 4 minibatches, 10 world-model batches per update, cosine decay to 0.03× over 250k iterations. Logs go to TensorBoard under `logs/<run>/tb`; checkpoints every `--schedule.checkpoint-interval` iterations.

### Evaluation and media

```bash
# Appendix F whole-clip benchmark (shard over GPUs with --clip-list, merge with scripts/merge_benchmark_shards.py)
env -u PYTHONPATH uv run python scripts/eval_benchmark.py --ckpt logs/boneseed/ckpt_latest.pt --npz-dir data/npz/bones_seed --num-envs 1024

# Interactive replay (native MuJoCo viewer, or viser in the browser without a display)
env -u PYTHONPATH uv run python scripts/play.py --ckpt logs/boneseed/ckpt_latest.pt --npz-dir data/npz/bones_seed --clips high_jump_R_001__A450

# Record deterministic rollouts and render them (solid = policy, ghost = reference); the GIF above was made this way
env -u PYTHONPATH uv run python scripts/media/record_rollout.py --ckpt logs/boneseed/ckpt_latest.pt \
  --npz-dir data/npz/bones_seed --clips high_jump_R_001__A450 fancy_spin_R_001__A430_M --out media/rollouts.npz
MUJOCO_GL=glfw env -u PYTHONPATH uv run python scripts/media/render_rollout.py --traj media/rollouts.npz --out-dir media/clips \
  --segments high_jump_R_001__A450:0:3 fancy_spin_R_001__A430_M:0.5:4.5 --titles "high_jump_R_001__A450=High jump" --concat media/showcase.mp4
ffmpeg -i media/showcase.mp4 -vf "fps=10,scale=560:-1,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer" media/showcase.gif
```

## Repository layout

```
src/supermimic/
  config.py            TrainConfig (tyro CLI: data / env / world_model / policy / wm_trainer / policy_trainer / schedule)
  data/                CSV → 50 Hz npz conversion, replay buffer, simulator recorder
  envs/                mjlab ManagerBasedRlEnv config: multi-clip motion command, return-based resets, full-state I/O, sim context
    mdp/               motion_library (fp16 compact library + online FK), commands, observations, rewards, terminations
  kinematics/          differentiable G1 position + velocity FK (torch)
  world_model/         canonical-state MLP dynamics, termination head, analytic reward/observation heads, trainer
  imagination/         imagined rollouts, Eq. 2 objective + GAE critic targets, BPTT policy trainer, torch.compile wrapper
  policy/              MotionEncoder (680 → 32) + policy / critic MLPs
  training/            main loop (Algorithm A.1), cosine LR, data parallelism (torchrun, explicit all-reduce)
  eval/                Appendix F benchmark
  scripts/train.py     training entry point (sm-train)
scripts/               data pipeline, benchmark, push test, drift diagnostic, replay viewer, media, throughput benchmarks
tests/                 numerical parity (FK, analytic heads, world model, imagination, motion conversion) and smoke tests
docs/                  PAPER_SPEC, REPRODUCTION_PLAN, REVIEW_LOG, EXPERIMENTS (Chinese)
media/                 demo GIF / mp4 rendered from the headline checkpoint
```

## Documentation

The design documents are in Chinese; a full Chinese version of this README follows the English one below.

| File | Content |
|---|---|
| [docs/PAPER_SPEC.md](docs/PAPER_SPEC.md) | Every number, equation and protocol in the paper transcribed; the "unspecified" list U1–U20 |
| [docs/REPRODUCTION_PLAN.md](docs/REPRODUCTION_PLAN.md) | Plan: goals, environment, design decisions D1–D20, repo skeleton, phased steps, tests, budget, risks |
| [docs/REVIEW_LOG.md](docs/REVIEW_LOG.md) | Self-review and two adversarial reviews of the plan |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Experiment log: configuration, curves, evaluation, decisions that deviated from the plan, pitfalls |

## Engineering notes

- mjlab's `csv_to_npz` quaternion slerp returns early when consecutive frames are almost identical (pose lags by a frame); the converter here uses its own vectorized slerp (matches scipy to 1e-9).
- MuJoCo Warp's solver-overflow `printf` is a compile-time constant; it must be disabled after `put_model` and before graph capture, otherwise early policies trigger it every step and the simulation runs 10× slower.
- Under torchrun MuJoCo Warp always lands on the first visible GPU; `scripts/train.py` sets `CUDA_VISIBLE_DEVICES` per rank.
- Resuming from a checkpoint restarts the replay-buffer warm-up relative to the resume point (the headline run was resumed once after an accidental kill).

## Attribution and license

- Method: Q. Liao, Y. Shao, J. Long, K. Zakka, R. Horowitz, P. Abbeel, K. Sreenath, *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*, CoRL 2026, arXiv:2610.28480. This is an independent re-implementation, not affiliated with the authors.
- mjlab, MuJoCo and MuJoCo Warp are used unmodified under their own licenses. LAFAN1 motions (Ubisoft La Forge, CC BY-NC-ND 4.0), their G1 retargets and the BONES-SEED data are not redistributed; the demo media show reference motions for illustration only and are not covered by this repository's license.
- Code: [MIT](LICENSE), Copyright (c) 2026 Yuxi Liu.

---

# 中文版

从零复现 **SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model**（[arXiv:2610.28480](https://arxiv.org/abs/2610.28480)，CoRL 2026），目标机器人 Unitree G1，底座 [mjlab](https://github.com/mujocolab/mjlab) / MuJoCo Warp。论文没有公开代码，这里的动作库、可微 FK、世界模型、BPTT 训练器、基于回报的重置采样、多卡训练、Appendix F 评测全部按论文自己实现，不使用 rsl_rl。

开头的 GIF：同一个策略，按论文的观测口径在 BONES-SEED 全量（12.99 万条）上训练，四卡 RTX 5090 共 7.1 h。实体 = 仿真中的策略（MuJoCo Warp，Appendix F 的确定性协议），蓝色半透明 = 参考动作。片段依次为：高跳、趴着起身、原地 360° 旋转、单腿跳、慢跑接 270° 转体跳再趴下爬行、尺蠖爬行。18 段的完整版在 [`media/g1_boneseed_showcase.mp4`](media/g1_boneseed_showcase.mp4)。

## 主要结果

评测协议为论文 Appendix F：每条 clip 从首帧整条确定性播放，无噪声、无域随机化；**归一化回报** = Σ每步奖励 / (0.1 × 步数)，1.0 为完美跟踪；"失败" = 训练终止条件触发。

| 基准 | 本仓库 | 论文 |
|---|---|---|
| **BONES-SEED 全量，论文观测**（4×RTX 5090，7.1 h ≈ 28 GPU·h，10 万次迭代） | **0.930**，**145 / 129,491 失败（0.11%）** | >0.90，25 / 129,514（0.02%），1×H100 3 h；2×H100 9.8 h 为 0 失败 |
| LAFAN1 40 条整条（100–300 s），论文观测（1×5090） | 0.56–0.59，3–9 / 40 失败（三次独立 run） | 0.82，1×H100 1.2 h（Fig. 4a） |
| LAFAN1 40 条整条，+ 锚点相对观测（1×5090，3.3 h） | 0.904，3 / 40 失败 | 不可比（多了观测项） |
| 世界模型 8 步开环归一化误差 | 0.0065–0.0099 | 0.007–0.011 |

其他：4096 环境在一张 5090 上约 2×10⁵ env-steps/s；编译后一次想象 fwd+bwd（批 2048，H=32）0.33 s；四卡数据并行（显式梯度 all-reduce，无 NVLink）效率 91%。

上面的数字建立在三个结论上：

- **纯本体观测在长 clip 上会漂移。** 论文 Table A.1 的策略观测没有状态估计。在整条 100–300 s 的 LAFAN1 上，偏航误差约 9 s 内超过 15°，之后世界系的根部与速度奖励项拿不到，整条回报在三个独立 run 里一致封顶 ~0.58；加上 BeyondMimic 的锚点相对位姿（goal 组追加 9 维）可到 0.904。BONES-SEED 的 clip 很短（中位 5.8 s），同样的设计能到 0.93。因此正式结果以论文观测口径的 BONES-SEED 为准，锚点观测的 run 标为不可比。
- **论文的名字过滤包含杂技类。** 最初的过滤保留了 SONIC 关键词表里的杂技项（cartwheel、handstand、safety roll 等），得到 129,943 条而论文是 129,514 条；这 452 条贡献了 495 个失败中的 350 个（handstand 134/134、cartwheel 108/120）。加回关键词后为 129,491 条（与论文差 23 条）、失败率 0.11%，过滤脚本已同步。
- **剩余差距集中在翻转类。** 145 个失败里 54 条 flip 全部失败（论文 3 h 后 44 条 flip 只失败 1 条）。训练回报在 0.81 平台、学习率尚未衰减（计划 32 万次迭代，10 万次即停），延长训练让余弦衰减生效是最直接的下一步。

正式检查点（10 万次迭代，223 MB）挂在 [GitHub release `e8-boneseed-100k`](https://github.com/CuboiLeo/SuperMimic-Reproduced/releases/tag/e8-boneseed-100k)，可直接用于 `scripts/eval_benchmark.py`、`scripts/play.py` 和录制脚本。

每个实验的配置、曲线、评测、失败构成和踩坑见 [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md)。

## 实现内容

论文章节 → 代码（全部 torch）：

| 论文 | 实现 |
|---|---|
| Appendix E 数据：LAFAN1（2.45 h）与 BONES-SEED（14.2 万 CSV → 名字 + 可行性过滤后 12.99 万条 / 264 h） | `scripts/data/csv_to_npz_batch.py`、`filter_bones_seed.py`、`build_library.py`；`src/supermimic/data/`（自己的向量化 slerp：mjlab 的在相邻帧几乎相同时提前返回、姿态滞后一帧） |
| 多 clip 动作库、K=10 未来帧目标、1 s 分桶的回报重置采样（50% 均匀 / 40% softmax(−25 G/Gmax) / 10% 记忆） | `src/supermimic/envs/mdp/motion_library.py`（fp16 紧凑库常驻显存、在线 FK）、`commands.py` |
| Table A.1–A.4 观测、BeyondMimic 8 项奖励、终止（\|Δh\| > 0.25 m 或 tilt > 0.8）、sim context ξ = 摩擦 / 关节偏置 / 躯干质心 | `src/supermimic/envs/mdp/{observations,rewards,terminations}.py`、`sim_context.py`、`state_io.py` |
| 可微 G1 FK（位置与速度），fp64 下与 MuJoCo 一致到 1e-10 | `src/supermimic/kinematics/g1_fk.py` |
| 世界模型：朝向规范化特征上的 MLP 动力学 + 显式积分、学习式终止头、经 FK 的**解析**奖励/观测头；k=8 自回归损失（Eq. 1） | `src/supermimic/world_model/` |
| 想象：H=32 BPTT 策略更新（生存加权 + critic 自举，Eq. 2）、TD(λ=0.95) critic（Eq. 3）、`torch.compile` 的 fwd+bwd | `src/supermimic/imagination/` |
| Algorithm A.1 主循环、UTD 0.4、Table A.5/A.6 超参、余弦学习率、torchrun 数据并行（每 rank 一个仿真器、显式 all-reduce、lr × √卡数） | `src/supermimic/training/loop.py`、`src/supermimic/scripts/train.py` |
| Appendix F 评测、推力测试、漂移诊断、交互回放 | `src/supermimic/eval/benchmark.py`、`scripts/eval_benchmark.py`、`eval_push.py`、`diag_drift.py`、`play.py` |

论文未指明之处（U1–U20，见 [`docs/PAPER_SPEC.md`](docs/PAPER_SPEC.md)）和设计决策（D1–D20，见 [`docs/REPRODUCTION_PLAN.md`](docs/REPRODUCTION_PLAN.md)）都记录了理由；实测后改动的决定在实验日志里。未做：速度接口与蒸馏、PPO 基线、H×critic 消融、ONNX 导出、真机。

## 环境、数据、训练、评测

命令与英文版相同，见上文 Setup / Data / Training / Evaluation and media 四节。要点：

- Python 3.12 + `uv`；固定 torch 2.14.1+cu130、mujoco 3.16、warp 1.18、mjlab `8bb2bc9`；在 RTX 5090（驱动 580）上验证。系统 `PYTHONPATH` 若带有其他 Python 包（例如 ROS），命令前加 `env -u PYTHONPATH`。
- 数据不随仓库分发：LAFAN1 来自 HF `lvhaidong/LAFAN1_Retargeting_Dataset` 的 `g1/`；BONES-SEED 来自 HF `bones-studio/seed` 的 `g1.tar.gz`，转 50 Hz npz → 过滤 → fp16 紧凑库（6.7 GB，常驻显存）。
- 训练默认超参按 Table A.5/A.6；多卡用 `torchrun --nproc_per_node 4 -m supermimic.scripts.train`，一进程一卡。
- 录制与渲染：`scripts/media/record_rollout.py` 按 Appendix F 协议记录每步的机器人与参考 qpos，`scripts/media/render_rollout.py` 用 MuJoCo 离屏渲染（实体 = 策略，半透明 = 参考），`--segments` 选时间窗、`--titles` 写标题、`--concat` 拼接。

## 文档

| 文件 | 内容 |
|---|---|
| [docs/PAPER_SPEC.md](docs/PAPER_SPEC.md) | 论文全部数值、公式、协议的逐条转录；"未指明"清单 U1–U20 |
| [docs/REPRODUCTION_PLAN.md](docs/REPRODUCTION_PLAN.md) | 复现计划：目标、环境、设计决策 D1–D20、repo 骨架、分阶段步骤、测试、预算、风险 |
| [docs/REVIEW_LOG.md](docs/REVIEW_LOG.md) | 计划的自审与两轮对抗审查记录 |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | 实验日志：每个实验的配置、曲线、评测、偏离计划的决定、踩坑记录 |

## 工程备注

- mjlab 的 `csv_to_npz` 四元数 slerp 在相邻帧几乎相同时会提前返回（姿态滞后一帧），本仓库用自己的向量化 slerp（与 scipy 一致到 1e-9）。
- MuJoCo Warp 的 solver 溢出 printf 是编译期常量，必须在 `put_model` 后、图捕获前关闭，否则早期策略每步触发、仿真慢 10×。
- torchrun 下 MuJoCo Warp 总在第一张可见卡上，`scripts/train.py` 按 rank 设置 `CUDA_VISIBLE_DEVICES`。
- 续训时回放缓冲区的预热相对续训点重新计数（正式 run 曾因误杀续训过一次）。

## 致谢与许可

- 方法：Q. Liao, Y. Shao, J. Long, K. Zakka, R. Horowitz, P. Abbeel, K. Sreenath, *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*, CoRL 2026, arXiv:2610.28480。本仓库为独立复现，与作者无关。
- mjlab、MuJoCo、MuJoCo Warp 按各自许可原样使用。LAFAN1 动作（Ubisoft La Forge，CC BY-NC-ND 4.0）、其 G1 重定向数据和 BONES-SEED 数据均不随仓库分发；演示视频中的参考动作仅作展示，不在本仓库许可范围内。
- 代码：[MIT](LICENSE)，Copyright (c) 2026 Yuxi Liu。
