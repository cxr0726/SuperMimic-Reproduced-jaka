"""The portable server launcher validates paths and parses the real CLI on CPU."""

import os
import shlex
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest
import tyro

from supermimic.config import TrainConfig, resolve_training_observations

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/training/train_khan_server.sh"


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "portable project"
    script = root / "scripts/training/train_khan_server.sh"
    script.parent.mkdir(parents=True)
    shutil.copyfile(SCRIPT, script)
    python = root / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    # Dry-run must never execute this fake interpreter.
    python.write_text("#!/bin/sh\nexit 93\n")
    python.chmod(0o755)
    assets = root / "assets/robots/khan_mini"
    assets.mkdir(parents=True)
    for name in ("robot.xml", "profile.json"):
        (assets / name).touch()
    data = root / "data/npz/khan_mini/lafan1"
    data.mkdir(parents=True)
    (data / "synthetic.npz").touch()
    return root, script


def run_launcher(project, *args):
    root, script = project
    env = os.environ.copy()
    env.update(PYTHONPATH="/unwanted/ros", PYTHONHOME="/unwanted/python")
    return subprocess.run(["bash", str(script), *args], cwd=root.parent,
                          env=env, text=True, capture_output=True, check=False)


def parse_config(output):
    line = next(line for line in output.splitlines() if line.startswith("[COMMAND]"))
    command = shlex.split(line.removeprefix("[COMMAND]"))
    assert command[1:4] == ["-u", "-m", "supermimic.scripts.train"]
    return tyro.cli(TrainConfig, args=command[4:], console_outputs=False)


def test_learning_execution_flags_can_disable_capture_without_changing_batches(project):
    result = run_launcher(project, "--dry-run", "--no-update-capture", "--no-batch-reference-encoder")
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    assert not cfg.wm_trainer.cuda_graph and not cfg.policy_trainer.cuda_graph
    assert not cfg.policy_trainer.batch_reference_encoder
    assert cfg.wm_trainer.batch_size == 2048 and cfg.policy_trainer.batch_size == 4096
    assert cfg.policy_trainer.horizon == 32 and cfg.schedule.updates_per_env_step == .4


def test_fusion_and_cdf_controls_keep_original_budget(project):
    result = run_launcher(project, "--dry-run", "--no-learner-fusion", "--replay-sampling", "multinomial")
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    assert not cfg.wm_trainer.compile_full_window and not cfg.policy_trainer.compile_networks
    assert cfg.replay_sampling == "multinomial"
    assert cfg.wm_trainer.batches_per_update == 10 and cfg.policy_trainer.critic_epochs == 5
    assert cfg.wm_trainer.cuda_graph and cfg.policy_trainer.cuda_graph
    invalid = run_launcher(project, "--dry-run", "--replay-sampling", "invalid")
    assert invalid.returncode != 0 and "cdf or multinomial" in invalid.stderr


@pytest.mark.parametrize("num_envs", [4096, 1024])
def test_dry_run_selects_isaac_observations_without_overriding_production_budget(project, num_envs):
    root, _ = project
    result = run_launcher(project, "--dry-run", "--num-envs", str(num_envs))
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    assert cfg.robot == "khan_mini" and cfg.env.num_envs == num_envs
    assert cfg.data.npz_dir == root / "data/npz/khan_mini/lafan1"
    assert cfg.run_name == "khan_lafan1_adam_clean_dr_v4_4096" and cfg.log_root == root / "logs"
    assert cfg.data.clips is cfg.data.limit is cfg.data.manifest is cfg.data.library is None
    assert cfg.env.actuator_delay is True and cfg.env.merge_short_tail_bins is True
    assert cfg.env.delay_reset_first_step_no_delay is True
    assert cfg.env.tail_bin_merge_fraction == 1.0 and cfg.env.reset_min_remaining_steps == 32
    assert "actuator delay True" in result.stdout
    assert cfg.env.foot_tracking is False
    assert cfg.env.context_layout == "khan_dr_v4"
    assert cfg.env.action_noise_std == 0.0 and cfg.env.obs_noise
    assert cfg.env.ankle_action_second_diff_weight == -0.02
    assert cfg.env.ankle_encoder_bias_half_range == 0.02 and cfg.env.domain_randomization
    assert "Physical collection execution noise: 0 on all 27 joints" in result.stdout
    assert "Knee soft lower -0.03 rad" in result.stdout
    assert "nominal frictionloss 0.1 N m on all 27 hinges" in result.stdout
    assert "--env.no-foot-tracking" in result.stdout
    assert "raw reward cap 0.112" in result.stdout
    assert "critic upper bound 11.2" in result.stdout
    baseline = TrainConfig(robot="khan_mini")
    baseline.env.action_noise_std = 0.0
    baseline.env.ankle_action_second_diff_weight = -0.02
    resolve_training_observations(cfg)
    resolve_training_observations(baseline)
    assert cfg.env.foot_mass_shared and cfg.env.wm_delay_history and cfg.world_model.delay_history
    for name in ("world_model", "wm_trainer", "policy", "critic", "policy_trainer", "schedule"):
        assert asdict(getattr(cfg, name)) == asdict(getattr(baseline, name)), name
    current_env, original_env = asdict(cfg.env), asdict(baseline.env)
    current_env.pop("num_envs")
    original_env.pop("num_envs")
    assert current_env.pop("anchor_obs") is False
    assert original_env.pop("anchor_obs") is False
    assert current_env == original_env
    assert not cfg.policy_trainer.activation_checkpoint
    assert cfg.policy_trainer.batch_size == 4096 and cfg.policy_trainer.horizon == 32
    assert cfg.schedule.updates_per_env_step == 0.4
    assert cfg.schedule.stop_after_iterations is None
    assert cfg.env.future_frames == cfg.policy.history == 5
    assert cfg.env.observation_layout == cfg.policy.observation_layout == "isaac_khan"
    assert cfg.policy.goal_dim == 155
    assert cfg.policy.action_mode == "default"
    assert cfg.env.reset_sampler == "window_value"
    assert cfg.env.return_horizon == 20 and cfg.env.return_memory == 256
    assert cfg.world_model.input_normalization and cfg.world_model.hidden_layer_norm
    assert cfg.world_model.hidden_activation == "gelu"
    assert cfg.world_model.termination_mode == "analytic"
    assert cfg.policy.running_normalization and cfg.policy_trainer.critic_value_bound
    assert "window_value sampler; horizon 20; memory 256; PartyMimic cluster/failure allocation is opt-in" in result.stdout
    assert cfg.policy.reference_residual_beta == 1.0
    assert cfg.policy.reference_frame_offset == 1
    assert cfg.policy.goal_noise_z == 0.01
    assert cfg.policy.goal_noise_joint_pos == 0.05
    assert "future/history 5/5; goal 155; policy 465" in result.stdout
    # Numeric hyperparameters remain owned by TrainConfig; Bash selects the algorithm.
    command_line = next(line for line in result.stdout.splitlines() if line.startswith("[COMMAND]"))
    flags = shlex.split(command_line.removeprefix("[COMMAND]"))[4:]
    assert not any(flag.startswith(("--world-model.", "--wm-trainer.", "--policy.",
                                    "--policy-trainer.", "--critic.", "--schedule."))
                   and flag not in {"--policy.history", "--policy.action-mode",
                                     "--policy.goal-noise-z", "--policy.goal-noise-joint-pos",
                                     "--wm-trainer.optimizer", "--policy-trainer.optimizer",
                                     "--policy-trainer.critic-optimizer"}
                   for flag in flags)
    assert not (root / "logs").exists()


def test_legacy_anchor_flags_rejected_in_isaac_launcher(project):
    root, _ = project
    result = run_launcher(project, "--dry-run", "--no-anchor-obs")
    assert result.returncode != 0
    assert "remove the old anchor flag" in result.stderr
    assert not (root / "logs").exists()


def test_resume_and_short_execution_keep_original_lr_horizon(project):
    root, _ = project
    checkpoint = root / "trained Khan.pt"
    checkpoint.touch()
    result = run_launcher(project, "--dry-run", "--resume", str(checkpoint),
                          "--stop-after-iterations", "50", "--run-name", "resume_run")
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    assert cfg.resume == checkpoint
    assert cfg.schedule.stop_after_iterations == 50
    assert cfg.schedule.total_iterations == 320000
    assert cfg.schedule.lr_decay_fraction == 0.78125
    assert not (root / "logs").exists()


@pytest.mark.parametrize("mode", ["partymimic", "window_value", "legacy"])
def test_reset_sampler_selection_and_zero_cluster_ablation_reach_training_cli(project, mode):
    result = run_launcher(project, "--dry-run", "--reset-sampler", mode,
                          "--reset-diversity-clusters", "0", "--reset-cluster-power", "1",
                          "--reset-failure-share", "0")
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    resolve_training_observations(cfg)
    assert cfg.env.reset_sampler == mode
    assert cfg.env.reset_diversity_clusters == 0
    assert cfg.env.reset_cluster_power == 1. and cfg.env.reset_failure_share == 0.
    assert cfg.env.reset_min_remaining_steps == 32 and cfg.env.tail_bin_merge_fraction == 1.
    assert cfg.env.ankle_action_second_diff_weight == -.02


def test_party_sampler_is_opt_in_and_resolves_its_own_defaults(project):
    result = run_launcher(project, "--dry-run", "--reset-sampler", "partymimic")
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    assert cfg.env.reset_diversity_clusters is None
    assert cfg.env.reset_cluster_power is None and cfg.env.reset_failure_share is None
    resolve_training_observations(cfg)
    assert cfg.env.reset_sampler == "partymimic"
    assert cfg.env.reset_diversity_clusters == 24
    assert cfg.env.reset_cluster_power == 0. and cfg.env.reset_failure_share == .3


def test_reset_parameters_support_fractional_cluster_and_failure_shares(project):
    result = run_launcher(project, "--dry-run", "--reset-sampler", "partymimic",
                          "--reset-diversity-clusters", "12", "--reset-cluster-power", ".5",
                          "--reset-failure-share", "0.2")
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    assert cfg.env.reset_diversity_clusters == 12
    assert cfg.env.reset_cluster_power == .5 and cfg.env.reset_failure_share == .2


def test_omitted_reset_settings_do_not_override_resumed_sampler(project):
    root, _ = project
    checkpoint = root / "saved sampler.pt"
    checkpoint.write_bytes(b"dry-run must not deserialize this checkpoint")
    result = run_launcher(project, "--dry-run", "--resume", str(checkpoint))
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    assert cfg.env.reset_sampler is None
    assert cfg.env.reset_diversity_clusters is None
    assert cfg.env.reset_cluster_power is None and cfg.env.reset_failure_share is None
    command = shlex.split(next(line for line in result.stdout.splitlines()
                              if line.startswith("[COMMAND]")).removeprefix("[COMMAND]"))
    assert not any(flag.startswith(("--env.reset-sampler", "--env.reset-diversity-clusters",
                                    "--env.reset-cluster-power", "--env.reset-failure-share"))
                   for flag in command)
    saved = {"env": {"reset_sampler": "window_value", "reset_diversity_clusters": 7,
                     "reset_cluster_power": .4, "reset_failure_share": .1}}
    resolve_training_observations(cfg, checkpoint_config=saved)
    assert cfg.env.reset_sampler == "window_value"
    assert cfg.env.reset_diversity_clusters == 7
    assert cfg.env.reset_cluster_power == .4 and cfg.env.reset_failure_share == .1
    assert not (root / "logs").exists()


def test_ankle_encoder_bias_override_reaches_training_cli(project):
    result = run_launcher(project, "--dry-run", "--ankle-encoder-bias", "0.01")
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    resolve_training_observations(cfg)
    assert cfg.env.ankle_encoder_bias_half_range == 0.01
    assert cfg.env.action_noise_std == 0.0


def test_ankle_action_second_difference_can_be_disabled(project):
    result = run_launcher(project, "--dry-run", "--no-ankle-action-second-diff")
    assert result.returncode == 0, result.stderr
    assert parse_config(result.stdout).env.ankle_action_second_diff_weight == 0.0


def test_explicit_legacy_wm_reaches_training_cli(project):
    result = run_launcher(project, "--dry-run", "--wm-representation", "legacy")
    assert result.returncode == 0, result.stderr
    assert parse_config(result.stdout).world_model.state_spec.representation == "legacy"


@pytest.mark.parametrize("args,expected", [
    (["--run-name", "../escape"], "one nonempty directory name"),
    (["--num-envs", "0"], "positive integer"),
    (["--num-envs", "-1"], "positive integer"),
    (["--stop-after-iterations", "0"], "positive integer"),
    (["--resume", "missing.pt"], "checkpoint does not exist"),
    (["--policy-trainer.batch-size", "128"], "Unknown option"),
    (["--run-name", "--dry-run"], "requires a value"),
    (["--optimizer", "sgd"], "muon or adam"),
    (["--wm-representation", "unknown"], "partymimic or legacy"),
    (["--ankle-encoder-bias", "nan"], "nonnegative decimal"),
    (["--optimizer", "--dry-run"], "requires a value"),
    (["--reset-sampler", "unknown"], "partymimic, window_value or legacy"),
    (["--reset-sampler", "--dry-run"], "requires a value"),
    (["--reset-diversity-clusters", "-1"], "nonnegative integer"),
    (["--reset-diversity-clusters", "2.5"], "nonnegative integer"),
    (["--reset-diversity-clusters", "--dry-run"], "requires a value"),
    (["--reset-cluster-power", "1.1"], "decimal in [0, 1]"),
    (["--reset-cluster-power", "nan"], "decimal in [0, 1]"),
    (["--reset-failure-share", "-0.1"], "decimal in [0, 1]"),
    (["--reset-failure-share", "inf"], "decimal in [0, 1]"),
])
def test_invalid_inputs_rejected_without_execution(project, args, expected):
    result = run_launcher(project, "--dry-run", *args)
    assert result.returncode != 0
    assert expected in result.stderr


def test_missing_data_and_existing_checkpoint_rejected(project):
    root, _ = project
    empty = root / "empty"
    empty.mkdir()
    result = run_launcher(project, "--dry-run", "--data-dir", str(empty))
    assert result.returncode != 0 and "No converted Khan NPZ" in result.stderr
    run = root / "logs/khan_lafan1_adam_clean_dr_v4_4096"
    run.mkdir(parents=True)
    (run / "ckpt_latest.pt").touch()
    result = run_launcher(project, "--dry-run")
    assert result.returncode != 0 and "Checkpoints already exist" in result.stderr


def test_missing_venv_points_to_portable_setup_command(project):
    root, _ = project
    (root / ".venv/bin/python").unlink()
    result = run_launcher(project, "--dry-run")
    assert result.returncode != 0
    assert "setup_server_env.sh" in result.stderr and "--project-dir" in result.stderr
    assert str(root / ".venv/bin/python") in result.stderr


def test_missing_robot_asset_rejected_before_execution(project):
    root, _ = project
    (root / "assets/robots/khan_mini/robot.xml").unlink()
    result = run_launcher(project, "--dry-run")
    assert result.returncode != 0 and "Missing Khan asset" in result.stderr


@pytest.mark.parametrize("flags,expected", [
    ([], "adam"),
    (["--optimizer", "muon"], "muon"),
    (["--optimizer", "adam"], "adam"),
    (["--optimizer", "muon", "--optimizer", "adam"], "adam"),
    (["--optimizer", "adam", "--optimizer", "muon"], "muon"),
])
def test_optimizer_switch_reaches_all_three_networks_without_changing_budget(project, flags, expected):
    root, _ = project
    result = run_launcher(project, "--dry-run", *flags)
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    assert cfg.wm_trainer.optimizer == cfg.policy_trainer.optimizer == expected
    assert cfg.policy_trainer.critic_optimizer == expected
    assert cfg.wm_trainer.muon_weight_decay == cfg.policy_trainer.muon_weight_decay == .1
    assert cfg.policy_trainer.critic_muon_weight_decay == .1
    assert cfg.wm_trainer.batch_size == 2048 and cfg.wm_trainer.batches_per_update == 10
    assert cfg.policy_trainer.batch_size == 4096 and cfg.policy_trainer.horizon == 32
    assert cfg.policy_trainer.critic_epochs == 5 and cfg.policy_trainer.critic_minibatches == 4
    assert cfg.schedule.total_iterations == 320000 and cfg.schedule.updates_per_env_step == .4
    assert cfg.policy_trainer.cuda_graph and cfg.wm_trainer.cuda_graph
    assert cfg.env.actuator_delay is True and cfg.policy.action_mode == "default"
    label = "optimizer: hybrid Muon" if expected == "muon" else "optimizer: Adam"
    assert label in result.stdout
    assert not (root / "logs").exists()


@pytest.mark.parametrize("flags,enabled", [
    (["--no-actuator-delay"], False), (["--actuator-delay"], True),
    (["--actuator-delay", "--no-actuator-delay"], False),
    (["--no-actuator-delay", "--actuator-delay"], True),
])
def test_delay_switch_keeps_h32_and_full_tail_merge(project, flags, enabled):
    result = run_launcher(project, "--dry-run", *flags)
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    assert cfg.env.actuator_delay is enabled
    resolve_training_observations(cfg)
    assert cfg.env.wm_delay_history is cfg.world_model.delay_history is enabled
    assert cfg.env.delay_reset_first_step_no_delay is True
    assert cfg.env.reset_min_remaining_steps == 32
    assert cfg.env.tail_bin_merge_fraction == 1.0


@pytest.mark.parametrize("flags,action_mode,z_noise,q_noise", [
    ([], "default", 0.01, 0.05),
    (["--reference-residual"], "reference_residual", 0.01, 0.05),
    (["--no-reference-residual"], "default", 0.01, 0.05),
    (["--reference-residual", "--no-reference-residual"], "default", 0.01, 0.05),
    (["--no-goal-noise"], "default", 0.0, 0.0),
    (["--no-reference-residual", "--no-goal-noise"], "default", 0.0, 0.0),
    (["--no-reference-residual", "--reference-residual", "--no-goal-noise", "--goal-noise"],
     "reference_residual", 0.01, 0.05),
])
def test_action_space_and_encoder_noise_switches_are_independent(project, flags, action_mode, z_noise, q_noise):
    result = run_launcher(project, "--dry-run", *flags)
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    resolve_training_observations(cfg)
    assert cfg.policy.action_mode == action_mode
    assert cfg.policy.goal_noise_z == z_noise
    assert cfg.policy.goal_noise_joint_pos == q_noise
    assert cfg.policy_trainer.horizon == 32
    assert cfg.env.actuator_delay is True
    assert "critic/reward stay clean" in result.stdout
    if action_mode == "reference_residual":
        assert "PD target=raw clean q_ref(t+1) + 0.5*decoder_output; beta 1" in result.stdout
    else:
        assert "PD target=q_default + 0.5*actor_output; reference skip OFF" in result.stdout


@pytest.mark.parametrize("flags,enabled", [
    ([], False),
    (["--foot-tracking"], True),
    (["--no-foot-tracking"], False),
    (["--foot-tracking", "--no-foot-tracking"], False),
    (["--no-foot-tracking", "--foot-tracking"], True),
])
def test_foot_rewards_switch_keeps_dynamics_randomization(project, flags, enabled):
    result = run_launcher(project, "--dry-run", *flags)
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    resolve_training_observations(cfg)
    assert cfg.env.foot_tracking is enabled
    assert cfg.env.context_layout == "khan_dr_v4"
    assert cfg.policy.action_mode == "default"
    assert cfg.policy.goal_noise_z == 0.01 and cfg.policy.goal_noise_joint_pos == 0.05
    assert cfg.env.actuator_delay is True
    assert "xi 105; critic 619" in result.stdout
    assert cfg.env.foot_mass_shared
    assert "shared startup payload U(0,0.15) kg" in result.stdout
    assert f"raw reward cap {0.122 if enabled else 0.112}" in result.stdout
    assert f"critic upper bound {12.2 if enabled else 11.2}" in result.stdout
    assert ("--env.foot-tracking" if enabled else "--env.no-foot-tracking") in result.stdout


@pytest.mark.parametrize("flags,layout,dimensions", [
    (["--ankle-frictionloss"], "khan_dr_v4", "xi 105; critic 619"),
    (["--no-ankle-frictionloss"], "khan_dr_v3", "xi 101; critic 615"),
    (["--no-ankle-frictionloss", "--ankle-frictionloss"], "khan_dr_v4", "xi 105; critic 619"),
])
def test_ankle_frictionloss_can_be_switched_without_changing_action_or_rewards(
    project, flags, layout, dimensions,
):
    result = run_launcher(project, "--dry-run", *flags)
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    resolve_training_observations(cfg)
    assert cfg.env.context_layout == cfg.world_model.state_spec.context_layout == layout
    assert cfg.policy.action_mode == "default" and not cfg.env.foot_tracking
    assert cfg.wm_trainer.optimizer == cfg.policy_trainer.optimizer == cfg.policy_trainer.critic_optimizer == "adam"
    assert cfg.env.foot_mass_shared is (layout == "khan_dr_v4")
    payload = ("shared startup payload U(0,0.15) kg" if cfg.env.foot_mass_shared
               else "independent startup payload U(0,0.2) kg per foot")
    assert payload in result.stdout
    assert dimensions in result.stdout


def test_previous_residual_and_foot_reward_modes_can_be_selected_together(project):
    result = run_launcher(project, "--dry-run", "--reference-residual", "--foot-tracking", "--no-ankle-frictionloss")
    assert result.returncode == 0, result.stderr
    cfg = parse_config(result.stdout)
    resolve_training_observations(cfg)
    assert cfg.policy.action_mode == "reference_residual"
    assert cfg.env.foot_tracking is True
    assert cfg.env.context_layout == "khan_dr_v3"
    assert cfg.policy.goal_noise_z == 0.01 and cfg.policy.goal_noise_joint_pos == 0.05
    assert "raw reward cap 0.122" in result.stdout
