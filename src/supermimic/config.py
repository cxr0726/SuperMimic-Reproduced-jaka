"""All training configuration in one dataclass tree (tyro-friendly)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from supermimic.imagination.policy_trainer import PolicyTrainerCfg
from supermimic.observation_layout import (
    goal_dimension,
    resolve_observation_layout,
    resolve_observation_sizes,
)
from supermimic.policy.nets import CriticCfg, PolicyCfg
from supermimic.reference_timing import ReferenceTiming, checkpoint_reference_timing, resolve_reference_timing
from supermimic.robots.registry import RobotName, resolve_action_noise_std
from supermimic.sim_context import (
    CONTROL_SUBSTEPS,
    PHYSICS_STEP_MS,
    ContextKind,
    resolve_context_layout,
    validate_ankle_encoder_bias_half_range,
)
from supermimic.world_model.state_spec import StateSpecCfg, WMRepresentation
from supermimic.world_model.wm_trainer import WMTrainerCfg
from supermimic.world_model.world_model import LEGACY_WM_HIDDEN, WorldModelCfg


@dataclass
class DataCfg:
    npz_dir: Path | None = None  # None selects the robot's default dataset directory
    clips: list[str] | None = None  # None = all npz in npz_dir
    limit: int | None = None
    manifest: Path | None = None  # csv with name,keep (filter_bones_seed.py output)
    library: Path | None = None  # packed compact library (.pt from build_library.py); overrides npz_dir


@dataclass
class EnvCfg:
    num_envs: int = 4096
    episode_length_s: float = 10.0
    action_noise_std: float | None = None  # Khan: clean collection; G1: 0.1.
    obs_noise: bool = True
    reset_noise: bool = True
    domain_randomization: bool = True
    actuator_delay: bool | None = None  # Khan: episode-held 0–20 ms delay; G1: off
    actuator_delay_max_ms: float = 20.0
    delay_reset_first_step_no_delay: bool | None = None  # Khan: prime the queue with the first command
    wm_delay_history: bool | None = None  # Khan delayed training defaults to explicit command history.
    reset_root_z_offset: float | None = None  # Actual robot only: Khan .05 m, G1 zero
    sampling_mode: str = "return"
    # PartyMimic is opt-in; resume inherits the saved algorithm and parameters.
    reset_sampler: Literal["legacy", "window_value", "partymimic"] | None = None
    reset_diversity_clusters: int | None = None
    reset_cluster_power: float | None = None
    reset_failure_share: float | None = None
    return_horizon: int = 20
    return_memory: int = 256
    replay_capacity: int = 1000
    future_frames: int | None = None  # robot/layout default: G1=10, Khan Isaac=5
    observation_layout: Literal["auto", "supermimic", "isaac_khan"] = "auto"
    context_layout: ContextKind | None = None  # None resolves fresh robot defaults.
    foot_tracking: bool = False  # Extra foot rewards, independent of the DR layout.
    ankle_action_second_diff_weight: float = 0.0  # Khan server launchers set -0.02.
    compact_library: bool = False
    reference_fk_compile: bool = False  # Opt-in: benchmark CUDA compact FK on the target GPU
    merge_short_tail_bins: bool | None = None  # Training default: Khan on, original G1 off
    tail_bin_merge_fraction: float | None = None  # Khan: merge every incomplete final bin (1.0)
    reset_min_remaining_steps: int | None = None  # Khan: policy horizon; G1: one reference step
    anchor_obs: bool = False
    disable_neck_action_noise: bool = False  # Historical Khan runs with nonzero action_noise_std.
    ankle_encoder_bias_half_range: float | None = None  # Fresh Khan DR v3/v4: .02 rad; legacy/G1: .01.
    foot_mass_shared: bool | None = None  # Fresh Khan DR v4 shares one added mass between both feet.
    reference_timing: ReferenceTiming | None = None  # Fresh Khan: post_step; resume: saved convention.


@dataclass
class ScheduleCfg:
    total_iterations: int = 320_000  # env steps (plan D12 reading A)
    updates_per_env_step: float = 0.4  # UTD
    policy_updates_per_wm_update: int = 1
    warmup_iterations: int = 40  # env steps before the first update (fills k-step windows)
    lr_final_ratio: float = 0.03
    lr_decay_fraction: float = 250_000 / 320_000
    log_interval: int = 50  # iterations
    checkpoint_interval: int = 4000  # iterations
    max_hours: float | None = None
    stop_after_iterations: int | None = None  # execution limit; does not shorten the LR schedule


@dataclass
class TrainConfig:
    run_name: str = "debug"
    log_root: Path = Path("logs")
    seed: int = 0
    device: str = "cuda:0"
    robot: RobotName = "g1"
    replay_sampling: Literal["multinomial", "cdf"] = "cdf"  # Execution only; uniform legal env/time pairs.
    data: DataCfg = field(default_factory=DataCfg)
    env: EnvCfg = field(default_factory=EnvCfg)
    world_model: WorldModelCfg = field(default_factory=lambda: WorldModelCfg(
        hidden=None,  # Fresh Khan: 1024 x 3. Resume: inherit the saved architecture.
        state_spec=StateSpecCfg(representation=None),  # Fresh: PartyMimic. Resume: inherit the checkpoint.
        input_normalization=True, hidden_layer_norm=True, hidden_activation="gelu",
        termination_mode="analytic",
    ))
    wm_trainer: WMTrainerCfg = field(default_factory=lambda: WMTrainerCfg(cuda_graph=True))
    # Auto applies only to fresh training. Standalone PolicyCfg/checkpoint loading
    # retains the original action space when these fields are absent.
    policy: PolicyCfg = field(default_factory=lambda: PolicyCfg(
        history=None, action_mode="auto", goal_noise_z=None, goal_noise_joint_pos=None,
        running_normalization=True, hidden_layer_norm=True, hidden_activation="gelu",
    ))
    critic: CriticCfg = field(default_factory=lambda: CriticCfg(
        hidden_layer_norm=True, hidden_activation="gelu",
    ))
    policy_trainer: PolicyTrainerCfg = field(default_factory=lambda: PolicyTrainerCfg(
        critic_value_bound=True, cuda_graph=True, batch_reference_encoder=True,
    ))
    schedule: ScheduleCfg = field(default_factory=ScheduleCfg)
    resume: Path | None = None


def checkpoint_wm_representation(saved_config: dict) -> WMRepresentation:
    """Checkpoints predating the frame change store MuJoCo body angular velocity."""
    name = saved_config.get("world_model", {}).get("state_spec", {}).get("representation", "legacy")
    if name not in ("legacy", "partymimic"):
        raise ValueError(f"Unknown checkpoint WM representation {name!r}")
    return name


def resolve_training_observations(cfg: TrainConfig, *, checkpoint_config: dict | None = None) -> None:
    """Resolve robot defaults before constructing networks or saving configuration.

    None denotes an unspecified window, so an explicit incompatible Isaac window
    is rejected rather than silently replaced. Network hidden layers and all
    optimization settings remain independent of the observation layout.
    """
    from supermimic.robots.registry import get_robot_spec, resolve_robot_environment

    robot = get_robot_spec(cfg.robot)
    saved_env = checkpoint_config.get("env", {}) if checkpoint_config is not None else {}
    if checkpoint_config is not None:
        saved_timing = checkpoint_reference_timing(checkpoint_config)
        if cfg.env.reference_timing is not None and cfg.env.reference_timing != saved_timing:
            raise ValueError(f"Checkpoint reference timing is {saved_timing!r}; changing it requires a fresh run")
        cfg.env.reference_timing = saved_timing
    else:
        cfg.env.reference_timing = resolve_reference_timing(cfg.robot, cfg.env.reference_timing)
    if cfg.env.reset_sampler is None:
        cfg.env.reset_sampler = (saved_env.get("reset_sampler", "legacy") if checkpoint_config is not None
                                 else "window_value")
    for name, default in (("reset_diversity_clusters", 24), ("reset_cluster_power", 0.0),
                          ("reset_failure_share", 0.3)):
        if getattr(cfg.env, name) is None:
            setattr(cfg.env, name, saved_env.get(name, default))
    if checkpoint_config is not None:
        saved_hidden = tuple(checkpoint_config.get("world_model", {}).get("hidden", LEGACY_WM_HIDDEN))
        if cfg.world_model.hidden is not None and cfg.world_model.hidden != saved_hidden:
            raise ValueError(
                f"Checkpoint WM hidden layers {saved_hidden} differ from requested {cfg.world_model.hidden}. "
                "A different architecture requires a fresh WM."
            )
        cfg.world_model.hidden = saved_hidden
    elif cfg.world_model.hidden is None:
        cfg.world_model.hidden = (1024, 1024, 1024) if cfg.robot == "khan_mini" else LEGACY_WM_HIDDEN
    spec = cfg.world_model.state_spec
    saved = checkpoint_wm_representation(checkpoint_config) if checkpoint_config is not None else None
    if spec.representation is None:
        spec.representation = saved or "partymimic"
    if spec.representation not in ("partymimic", "legacy"):
        raise ValueError(f"Unknown WM representation {spec.representation!r}")
    if saved is not None and spec.representation != saved:
        raise ValueError(
            f"Checkpoint WM representation {saved!r} differs "
            f"from requested {spec.representation!r}. A different representation requires a fresh WM."
        )
    cfg.env.action_noise_std = resolve_action_noise_std(cfg.robot, cfg.env.action_noise_std)
    cfg.env.context_layout = resolve_context_layout(cfg.robot, cfg.env.context_layout)
    cfg.world_model.state_spec.context_layout = cfg.env.context_layout
    if cfg.env.foot_mass_shared is None:
        cfg.env.foot_mass_shared = cfg.env.context_layout == "khan_dr_v4"
    if cfg.env.ankle_encoder_bias_half_range is None:
        cfg.env.ankle_encoder_bias_half_range = 0.02 if cfg.env.context_layout in ("khan_dr_v3", "khan_dr_v4") else 0.01
    cfg.env.ankle_encoder_bias_half_range = validate_ankle_encoder_bias_half_range(
        cfg.robot, cfg.env.ankle_encoder_bias_half_range,
    )
    settings = resolve_robot_environment(
        cfg.robot, actuator_delay=cfg.env.actuator_delay,
        actuator_delay_max_ms=cfg.env.actuator_delay_max_ms,
        reset_root_z_offset=cfg.env.reset_root_z_offset,
    )
    for name, value in settings.items():
        setattr(cfg.env, name, value)
    if cfg.env.merge_short_tail_bins is None:
        cfg.env.merge_short_tail_bins = cfg.robot == "khan_mini"
    if cfg.env.delay_reset_first_step_no_delay is None:
        cfg.env.delay_reset_first_step_no_delay = cfg.robot == "khan_mini"
    delay_active = (cfg.robot == "khan_mini" and cfg.env.actuator_delay and cfg.env.domain_randomization
                    and cfg.env.actuator_delay_max_ms > 0)
    if cfg.env.wm_delay_history is None:
        cfg.env.wm_delay_history = delay_active and cfg.env.delay_reset_first_step_no_delay
    if cfg.env.wm_delay_history and (
        not delay_active or not cfg.env.delay_reset_first_step_no_delay
        or round(cfg.env.actuator_delay_max_ms / PHYSICS_STEP_MS) > CONTROL_SUBSTEPS
    ):
        raise ValueError(
            "WM command history requires Khan actuator delay with DR, first-step priming, and "
            f"a maximum of {PHYSICS_STEP_MS * CONTROL_SUBSTEPS} ms. "
            "Set --env.wm-delay-history False to reproduce legacy implicit delay."
        )
    cfg.world_model.delay_history = cfg.env.wm_delay_history
    if cfg.env.tail_bin_merge_fraction is None:
        cfg.env.tail_bin_merge_fraction = 1.0 if cfg.robot == "khan_mini" else 0.5
    if cfg.env.reset_min_remaining_steps is None:
        cfg.env.reset_min_remaining_steps = cfg.policy_trainer.horizon if cfg.robot == "khan_mini" else 1
    if not 0 < cfg.env.tail_bin_merge_fraction <= 1:
        raise ValueError("tail_bin_merge_fraction must be in (0, 1]")
    if cfg.env.reset_min_remaining_steps < 1:
        raise ValueError("reset_min_remaining_steps must be positive")
    layout = resolve_observation_layout(cfg.robot, cfg.env.observation_layout)
    future, history = resolve_observation_sizes(
        layout, cfg.env.future_frames, cfg.policy.history, cfg.env.anchor_obs,
    )
    if cfg.env.ankle_action_second_diff_weight and history < 3:
        raise ValueError("Ankle action second-difference training requires at least three replay history states")
    cfg.env.observation_layout = layout
    cfg.env.future_frames = future
    cfg.policy.observation_layout = layout
    cfg.policy.future_frames = future
    cfg.policy.history = history
    cfg.policy.num_joints = robot.num_joints
    cfg.policy.num_tracked_bodies = len(robot.tracked_bodies)
    cfg.policy.goal_dim = goal_dimension(layout, robot.num_joints, future, cfg.env.anchor_obs)
    if cfg.policy.action_mode == "auto":
        cfg.policy.action_mode = "default"
    if cfg.policy.goal_noise_z is None:
        cfg.policy.goal_noise_z = 0.01 if layout == "isaac_khan" else 0.0
    if cfg.policy.goal_noise_joint_pos is None:
        cfg.policy.goal_noise_joint_pos = 0.05 if layout == "isaac_khan" else 0.0
    if layout == "isaac_khan":
        # The environment and analytic observations already apply Isaac's scales.
        cfg.policy.obs_term_scale = (1.0,) * 6
        cfg.policy.goal_term_scale = (1.0,) * 3
    cfg.policy_trainer.observation_layout = layout
    cfg.policy_trainer.anchor_obs = cfg.env.anchor_obs
    cfg.policy_trainer.future_frames = future
    cfg.policy_trainer.history = history
