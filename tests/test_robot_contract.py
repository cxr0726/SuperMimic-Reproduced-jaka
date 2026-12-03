"""Reject same-width checkpoints whose anchor/reward/physics meanings changed."""

from copy import deepcopy

import pytest

from supermimic.robots.contracts import robot_contract, robot_contract_differences, validate_robot_contract


def test_legacy_g1_stays_compatible_but_legacy_khan_is_not_silently_reinterpreted():
    validate_robot_contract({}, "g1")
    with pytest.raises(ValueError, match="Legacy Khan"):
        validate_robot_contract({}, "khan_mini")


@pytest.mark.parametrize("robot", ["g1", "khan_mini"])
def test_unchanged_contract_is_accepted(robot):
    validate_robot_contract({"robot_contract": robot_contract(robot)}, robot)


def test_legacy_31_dim_khan_context_cannot_resume_as_extended_dynamics():
    contract = deepcopy(robot_contract("khan_mini"))
    assert contract["simulation_schema"]["xi_dim"] == 91
    assert contract["observation_schema"]["critic_input_dim"] == 605
    contract["version"] = 5
    contract["simulation_schema"]["xi_dim"] = 31
    contract["simulation_schema"]["world_model_input_dim"] = 125
    contract["simulation_schema"]["delay_in_xi"] = False
    with pytest.raises(ValueError, match="simulation_schema"):
        validate_robot_contract({"robot_contract": contract}, "khan_mini")


@pytest.mark.parametrize("field,value", [
    ("anchor_body", "waist_yaw_Link"), ("com_body", "base_link"),
    ("tracked_bodies", ["base_link"]), ("model_sha256", "different"),
])
def test_changed_semantics_are_rejected_even_with_equal_policy_dimensions(field, value):
    contract = deepcopy(robot_contract("khan_mini"))
    contract[field] = value
    with pytest.raises(ValueError, match=field):
        validate_robot_contract({"robot_contract": contract}, "khan_mini")


def test_changed_actor_scale_is_rejected_even_when_observation_widths_match():
    contract = deepcopy(robot_contract("khan_mini"))
    contract["observation_schema"]["sensor_scales"] = {"base_ang_vel": 0.25, "joint_vel": 0.05}
    with pytest.raises(ValueError, match="observation_schema"):
        validate_robot_contract({"robot_contract": contract}, "khan_mini")


def test_noisy_reference_goal_contract_is_rejected_even_when_dimensions_match():
    contract = deepcopy(robot_contract("khan_mini"))
    assert contract["version"] == 6
    assert contract["observation_schema"]["actor_goal_noise"] is False
    assert contract["observation_schema"]["noise_half_width_before_scale"]["goal_root_z"] == 0
    assert contract["observation_schema"]["noise_half_width_before_scale"]["goal_joint_pos"] == 0
    contract["observation_schema"]["actor_goal_noise"] = True
    contract["observation_schema"]["noise_half_width_before_scale"]["goal_root_z"] = 0.01
    contract["observation_schema"]["noise_half_width_before_scale"]["goal_joint_pos"] = 0.05
    with pytest.raises(ValueError, match="observation_schema"):
        validate_robot_contract({"robot_contract": contract}, "khan_mini")


def test_saved_nondefault_delay_and_reset_semantics_are_validated():
    settings = {"actuator_delay": False, "actuator_delay_max_ms": 10.0,
                "reset_root_z_offset": 0.0, "domain_randomization": True}
    checkpoint = {"config": {"env": settings},
                  "robot_contract": robot_contract("khan_mini", env_config=settings)}
    validate_robot_contract(checkpoint, "khan_mini")
    checkpoint["config"]["env"]["reset_root_z_offset"] = 0.05
    with pytest.raises(ValueError, match="simulation_schema"):
        validate_robot_contract(checkpoint, "khan_mini")


def test_new_clip_scoring_is_checked_against_saved_physical_contract():
    env = {"score_last_frame_once": True}
    contract = robot_contract("khan_mini", env_config=env)
    assert contract["simulation_schema"]["score_last_frame_once"] is True
    validate_robot_contract({"config": {"env": env}, "robot_contract": contract}, "khan_mini")
    with pytest.raises(ValueError, match="simulation_schema"):
        validate_robot_contract({"config": {"env": {}}, "robot_contract": contract}, "khan_mini")


@pytest.mark.parametrize("field,value", [
    ("actuator_delay", False), ("actuator_delay_max_ms", 10.0),
    ("reset_root_z_offset", 0.0), ("domain_randomization", False),
    ("action_noise_std", 0.1),
    ("ankle_action_second_diff_weight", -0.02),
    ("score_last_frame_once", False),
])
def test_resume_rejects_changed_delay_or_reset_before_loading_weights(tmp_path, field, value):
    from dataclasses import asdict

    import torch

    from supermimic.config import TrainConfig, resolve_training_observations
    from supermimic.robots.registry import get_robot_spec
    from supermimic.training.loop import Trainer

    trainer = Trainer.__new__(Trainer)
    trainer.cfg = TrainConfig(robot="khan_mini", device="cpu")
    resolve_training_observations(trainer.cfg)
    trainer.robot_spec = get_robot_spec("khan_mini")
    trainer.device = "cpu"
    saved = asdict(trainer.cfg)
    saved["env"][field] = value
    checkpoint = {"config": saved,
                  "robot_contract": robot_contract("khan_mini", env_config=saved["env"])}
    path = tmp_path / "different_physics.pt"
    torch.save(checkpoint, path)
    # No networks are constructed: reject incompatible semantics before loading.
    with pytest.raises(ValueError, match="Checkpoint environment semantics differ"):
        trainer.load(path)


def test_fixed_joint_physics_and_neck_noise_are_saved_without_expanding_dr_v3():
    settings = {"context_layout": "khan_dr_v3", "foot_tracking": False,
                "disable_neck_action_noise": True, "action_noise_std": 0.1}
    contract = robot_contract("khan_mini", env_config=settings)
    assert contract["version"] == 12
    physics = contract["nominal_joint_physics"]
    assert physics["training_semantics_version"] == 5
    assert contract["simulation_schema"]["foot_collision"] == "measured_rear_and_forefoot_convex_meshes"
    assert physics["joint_frictionloss_nm"] == dict.fromkeys(contract["joint_names"], 0.1)
    assert physics["joint_frictionloss_randomized"] is False
    assert physics["knee_soft_lower_limit_rad"] == -0.03
    for name in ("Left_knee_joint", "Right_knee_joint"):
        lo, hi = physics["joint_position_limits_rad"][name]
        assert hi == 2.2689
        assert lo + 0.05 * (hi - lo) == pytest.approx(-0.03, abs=1e-12)
    assert contract["simulation_schema"]["xi_dim"] == 101
    assert contract["simulation_schema"]["world_model_input_dim"] == 195
    assert contract["observation_schema"]["critic_input_dim"] == 615
    noise = contract["execution_noise_schema"]
    assert noise["disabled_joint_names"] == ["Neck_yaw_joint", "Neck_pitch_joint"]
    assert noise["other_joint_std_normalized"] == 0.1
    checkpoint = {"config": {"env": settings}, "robot_contract": contract}
    validate_robot_contract(checkpoint, "khan_mini")
    checkpoint["config"]["env"] = {**settings, "disable_neck_action_noise": False}
    with pytest.raises(ValueError, match="execution_noise_schema"):
        validate_robot_contract(checkpoint, "khan_mini")


@pytest.mark.parametrize("foot_tracking", [False, True])
def test_training_only_ankle_penalty_preserves_nominal_reward_contract(foot_tracking):
    settings = {"context_layout": "khan_dr_v4", "wm_delay_history": True, "foot_tracking": foot_tracking}
    legacy = robot_contract("khan_mini", env_config=settings)
    assert legacy["version"] == 16
    assert legacy == robot_contract("khan_mini", env_config={**settings, "ankle_action_second_diff_weight": 0.0})
    env = {**settings, "ankle_action_second_diff_weight": -0.02}
    contract = robot_contract("khan_mini", env_config=env)
    assert contract["version"] == 17
    assert contract["reward_config"] == legacy["reward_config"]
    assert contract["simulation_schema"] == legacy["simulation_schema"]
    assert contract["ankle_action_second_diff_schema"]["weight"] == -0.02
    validate_robot_contract({"config": {"env": env}, "robot_contract": contract}, "khan_mini")


def test_range_format_migration_accepts_only_the_audited_xml_pair():
    current = robot_contract("khan_mini")
    expected = deepcopy(current)
    expected["model_sha256"] = "db6bc5d5192deeaceafb1f5c7ece4bbec7ae6a8ba3e196323077502903320294"
    saved = deepcopy(expected)
    saved["model_sha256"] = "ec825ef0e79e9b68782f2bbbe564aec63a686c129a6664c2109508202e77a1e8"
    assert not robot_contract_differences(saved, expected)
    # Neither historical spelling is equivalent to the heavier nominal feet.
    for historical in (saved, expected):
        assert "model_sha256" in robot_contract_differences(historical, current)
        with pytest.raises(ValueError, match="model_sha256"):
            validate_robot_contract({"robot_contract": historical}, "khan_mini")
    saved = deepcopy(current)
    saved["profile_sha256"] = "different physics"
    with pytest.raises(ValueError, match="profile_sha256"):
        validate_robot_contract({"robot_contract": saved}, "khan_mini")
    saved["profile_sha256"] = current["profile_sha256"]
    saved["model_sha256"] = "unverified XML"
    with pytest.raises(ValueError, match="model_sha256"):
        validate_robot_contract({"robot_contract": saved}, "khan_mini")
