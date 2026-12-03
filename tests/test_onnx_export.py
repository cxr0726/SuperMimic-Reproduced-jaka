"""CPU deployment-export contract and ONNX Runtime parity for the Khan actor.

Small networks exercise the production observation/robot interface without
depending on a private training run or creating a simulation environment.
"""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from supermimic.policy.nets import Policy, PolicyCfg
from supermimic.robots.contracts import robot_contract
from supermimic.robots.khan_mini import load_profile


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(13)
    cfg = PolicyCfg(
        encoder_hidden=(32, 16), decoder_hidden=(32, 16), latent_dim=32,
        history=5, future_frames=5, observation_layout="isaac_khan",
        obs_term_scale=(1.,) * 6, goal_term_scale=(1.,) * 3,
        goal_dim=155, num_joints=27,
    )
    policy = Policy(cfg).eval()
    saved = {
        "iteration": 100000,
        "config": {
            "robot": "khan_mini", "policy": asdict(cfg),
            "env": {"future_frames": 5, "observation_layout": "isaac_khan",
                    "anchor_obs": False},
            "world_model": {"state_spec": {"dt": .02}},
        },
        "policy": policy.state_dict(),
        "robot_contract": robot_contract("khan_mini", "isaac_khan"),
    }
    path = tmp_path / "ckpt_0100000.pt"
    torch.save(saved, path)
    return path, policy, saved


def _metadata(path):
    model = onnx.load(path)
    onnx.checker.check_model(model)
    return model, {item.key: item.value for item in model.metadata_props}


def test_poststep_actor_exports_but_cannot_run_with_source_frame_physics(checkpoint, tmp_path):
    from supermimic.deployment.onnx_export import export_policy
    from supermimic.eval.benchmark import load_policy_from_checkpoint, run_benchmark

    path, _, saved = checkpoint
    saved["config"]["env"]["reference_timing"] = "post_step"
    torch.save(saved, path)
    actor, _ = load_policy_from_checkpoint(path, "cpu")
    export_policy(path, tmp_path / "poststep.onnx", validation_samples=2)
    with pytest.raises(ValueError, match="post_step"):
        run_benchmark(actor, ["unused.npz"], device="cpu", robot="khan_mini")


def test_export_rejects_older_collision_model_even_with_equivalent_range_spelling(checkpoint, tmp_path):
    from supermimic.deployment.onnx_export import export_policy

    ckpt, _, saved = checkpoint
    saved["robot_contract"]["model_sha256"] = (
        "ec825ef0e79e9b68782f2bbbe564aec63a686c129a6664c2109508202e77a1e8"
    )
    torch.save(saved, ckpt)
    with pytest.raises(ValueError, match="model_sha256"):
        export_policy(ckpt, tmp_path / "historical_collision.onnx", validation_samples=2)


@pytest.mark.parametrize("layout", ["packed", "split"])
def test_exported_actor_matches_pytorch_for_dynamic_batches(checkpoint, tmp_path, layout):
    from supermimic.deployment.onnx_export import export_policy

    ckpt, policy, _ = checkpoint
    output = tmp_path / f"actor_{layout}.onnx"
    report = export_policy(ckpt, output, input_layout=layout, validation_samples=8)
    assert output.is_file()
    assert isinstance(report, dict)
    model, _ = _metadata(output)
    assert len(model.graph.output) == 1
    assert model.graph.output[0].name == "actions"
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    assert [value.name for value in session.get_inputs()] == (
        ["obs"] if layout == "packed" else ["policy_obs", "goal"]
    )
    generator = torch.Generator().manual_seed(19)
    for batch in (1, 3):
        policy_obs = torch.randn(batch, 465, generator=generator)
        goal = torch.randn(batch, 155, generator=generator)
        feeds = ({"obs": torch.cat([goal, policy_obs], -1).numpy()} if layout == "packed"
                 else {"policy_obs": policy_obs.numpy(), "goal": goal.numpy()})
        actual = session.run(["actions"], feeds)[0]
        with torch.no_grad():
            expected = policy(policy_obs, goal).numpy()
        assert actual.shape == (batch, 27)
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    # A deployment graph contains exactly the actor, independent of train-only
    # modules (the fixture deliberately has no WM/critic checkpoint entries).
    for value in model.graph.initializer:
        assert "critic" not in value.name.lower()
        assert "world_model" not in value.name.lower()
        assert value.data_location != onnx.TensorProto.EXTERNAL


@pytest.mark.parametrize("context_layout", ["khan_dr_v1", "khan_dr_v4"])
def test_export_metadata_preserves_current_robot_and_observation_semantics(
    checkpoint, tmp_path, context_layout,
):
    from supermimic.deployment.onnx_export import export_policy

    ckpt, _, saved = checkpoint
    env_config = saved["config"]["env"]
    env_config.update(context_layout=context_layout, action_noise_std=0.0)
    saved["robot_contract"] = robot_contract("khan_mini", "isaac_khan", env_config=env_config)
    torch.save(saved, ckpt)
    output = tmp_path / "actor.onnx"
    export_policy(ckpt, output, validation_samples=4)
    model, metadata = _metadata(output)
    profile = load_profile()
    names = profile["joint_names"]
    assert metadata["joint_names"].split(",") == names
    for key, profile_key in (
        ("joint_stiffness", "stiffness"),
        ("joint_damping", "damping"),
        ("default_joint_pos", "default_joint_pos"),
        ("action_scale", "action_scale"),
        ("joint_frictionloss", "joint_frictionloss"),
    ):
        actual = np.fromstring(metadata[key], sep=",")
        expected = [profile[profile_key][name] for name in names]
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-7)
    assert json.loads(metadata["joint_frictionloss_randomized_in_training"]) is (
        context_layout == "khan_dr_v4"
    )
    lower = np.fromstring(metadata["joint_pos_lower"], sep=",")
    upper = np.fromstring(metadata["joint_pos_upper"], sep=",")
    factor = float(metadata["soft_joint_pos_limit_factor"])
    for name in ("Left_knee_joint", "Right_knee_joint"):
        index = names.index(name)
        soft_lower = lower[index] + (1 - factor) * (upper[index] - lower[index]) / 2
        assert soft_lower == pytest.approx(-0.03, abs=1e-12)
    assert metadata["anchor_body_name"] == "base_link"
    assert metadata["body_names"].split(",") == profile["tracked_bodies"]
    assert metadata["observation_names"].split(",") == [
        "command", "motion_anchor_ori_b", "projected_gravity", "base_ang_vel",
        "joint_pos", "joint_vel", "actions",
    ]
    assert metadata["command_names"] == "motion"
    assert json.loads(metadata["robot_contract"]) == saved["robot_contract"]
    schema = json.loads(metadata["onnx_deployment_schema"])
    assert schema["dimensions"] == {"obs": 620, "goal": 155, "policy_obs": 465, "actions": 27}
    assert schema["packed_order"] == ["goal", "policy_obs"]
    assert schema["history_layout"] == "oldest_to_newest_per_term"
    assert schema["future_offsets"] == [0, 1, 2, 3, 4]
    assert not schema["reference_motion_embedded"]
    assert not schema["running_normalization"]
    assert not schema["actor_stateful"]
    assert schema["action"]["clip"] is None
    assert not schema["action"]["tanh"]
    expected_policy_terms = [
        ("motion_anchor_ori_b", 0, 30, 1.),
        ("projected_gravity", 30, 45, 1.),
        ("base_ang_vel", 45, 60, .5),
        ("joint_pos", 60, 195, 1.),
        ("joint_vel", 195, 330, .2),
        ("actions", 330, 465, 1.),
    ]
    assert [(term["name"], term["start"], term["stop"], term["caller_scale"])
            for term in schema["policy_terms"]] == expected_policy_terms
    assert [(term["packed_start"], term["packed_stop"])
            for term in schema["policy_terms"]] == [
                (155 + start, 155 + stop) for _, start, stop, _ in expected_policy_terms
            ]
    # Current checkpoint scale buffers are identity because the actual sensor
    # values are already scaled: exporting may not apply omega/qd scaling twice.
    assert saved["policy"]["decoder.scale"].shape == (465,)
    assert torch.equal(saved["policy"]["decoder.scale"], torch.ones(465))
    assert model.graph.input[0].type.tensor_type.shape.dim[1].dim_value == 620
    assert model.graph.output[0].type.tensor_type.shape.dim[1].dim_value == 27


def test_packed_actor_splits_command_before_policy_history(checkpoint):
    from supermimic.deployment.onnx_export import PackedActor

    _, policy, _ = checkpoint
    obs = torch.randn(2, 620)
    with torch.no_grad():
        actual = PackedActor(policy)(obs)
        expected = policy(obs[:, 155:], obs[:, :155])
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_export_rejects_stale_contract_without_writing_model(checkpoint, tmp_path):
    from supermimic.deployment.onnx_export import export_policy

    ckpt, _, saved = checkpoint
    saved["robot_contract"]["version"] = 3
    torch.save(saved, ckpt)
    output = tmp_path / "must_not_exist.onnx"
    with pytest.raises(ValueError, match="robot_contract"):
        export_policy(ckpt, output, validation_samples=2)
    assert not output.exists()


def test_export_keeps_unclipped_normalized_action_semantics(checkpoint, tmp_path):
    from supermimic.deployment.onnx_export import export_policy

    ckpt, policy, saved = checkpoint
    # Saturation or incorporating q_target=q0+scale*a into the graph would
    # silently change the action stored in the next proprioceptive history.
    linear = [layer for layer in policy.decoder.mlp.net if isinstance(layer, torch.nn.Linear)]
    with torch.no_grad():
        linear[-1].weight.zero_()
        linear[-1].bias.copy_(torch.linspace(-3., 3., 27))
    saved["policy"] = policy.state_dict()
    env = saved["config"]["env"]
    env["sdk_target_limits"] = True
    saved["robot_contract"] = robot_contract("khan_mini", "isaac_khan", env_config=env)
    torch.save(saved, ckpt)
    output = tmp_path / "raw_actions.onnx"
    export_policy(ckpt, output, validation_samples=2)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    action = session.run(["actions"], {"obs": np.zeros((1, 620), dtype=np.float32)})[0]
    np.testing.assert_allclose(action[0], np.linspace(-3., 3., 27), atol=1e-6)
    assert action.min() < -1 and action.max() > 1
    _, metadata = _metadata(output)
    action_contract = json.loads(metadata["onnx_deployment_schema"])["action"]
    bounds = action_contract["caller_pd_target_limits"]
    assert action_contract["clip"] is None
    assert bounds == saved["robot_contract"]["simulation_schema"]["pd_target_limits"]
    assert bounds["joint_names"] == metadata["joint_names"].split(",")
    for i, name in enumerate(bounds["joint_names"]):
        if "ankle" in name:
            assert (bounds["lower"][i], bounds["upper"][i]) == (-2., 2.)


def test_export_rejects_nonfinite_actor_weights(checkpoint, tmp_path):
    from supermimic.deployment.onnx_export import export_policy

    ckpt, _, saved = checkpoint
    weight = next(value for name, value in saved["policy"].items() if "weight" in name)
    weight.flatten()[0] = float("nan")
    torch.save(saved, ckpt)
    output = tmp_path / "must_not_exist.onnx"
    with pytest.raises(ValueError, match="(?i)(finite|nan)"):
        export_policy(ckpt, output, validation_samples=2)
    assert not output.exists()


def test_export_rejects_checkpoint_with_extra_sensor_scaling(checkpoint, tmp_path):
    from supermimic.deployment.onnx_export import export_policy

    ckpt, _, saved = checkpoint
    saved["policy"]["decoder.scale"][45:60] = .5
    torch.save(saved, ckpt)
    output = tmp_path / "must_not_exist.onnx"
    with pytest.raises(ValueError, match="scale buffers must be identity"):
        export_policy(ckpt, output, validation_samples=2)
    assert not output.exists()


def test_failed_parity_validation_leaves_existing_export_and_report_intact(
    checkpoint, tmp_path, monkeypatch,
):
    from supermimic.deployment import onnx_export

    ckpt, _, _ = checkpoint
    output, report = tmp_path / "existing.onnx", tmp_path / "existing.json"
    output.write_bytes(b"previous valid model")
    report.write_bytes(b"previous parity report")

    def fail_validation(*args, **kwargs):
        raise ValueError("synthetic parity validation failure")

    monkeypatch.setattr(onnx_export, "_validate", fail_validation)
    with pytest.raises(ValueError, match="parity validation failure"):
        onnx_export.export_policy(ckpt, output, validation_samples=2, overwrite=True)
    assert output.read_bytes() == b"previous valid model"
    assert report.read_bytes() == b"previous parity report"
    assert not list(tmp_path.glob(".onnx_export_*"))


def test_export_preserves_existing_output_unless_overwrite_requested(checkpoint, tmp_path):
    from supermimic.deployment.onnx_export import export_policy

    ckpt, _, _ = checkpoint
    output = tmp_path / "existing.onnx"
    original = b"a pre-existing export must not be destroyed"
    output.write_bytes(original)
    with pytest.raises(FileExistsError):
        export_policy(ckpt, output, validation_samples=2)
    assert output.read_bytes() == original
    export_policy(ckpt, output, validation_samples=2, overwrite=True)
    assert output.read_bytes() != original
    _metadata(output)


def test_export_rejects_unknown_layout_and_zero_validation(checkpoint, tmp_path):
    from supermimic.deployment.onnx_export import export_policy

    ckpt, _, _ = checkpoint
    with pytest.raises(ValueError):
        export_policy(ckpt, tmp_path / "bad_layout.onnx", input_layout="legacy")
    with pytest.raises(ValueError):
        export_policy(ckpt, tmp_path / "no_validation.onnx", validation_samples=0)


def _reference_residual_checkpoint(checkpoint, *, zero_decoder=False):
    """Use the real robot's ordered baseline, without constructing a simulator."""
    path, _, saved = checkpoint
    cfg = PolicyCfg(**saved["config"]["policy"])
    cfg.action_mode = "reference_residual"
    cfg.reference_residual_beta = 1.0
    cfg.reference_frame_offset = 1
    cfg.goal_noise_z = .01
    cfg.goal_noise_joint_pos = .05
    profile = load_profile()
    names = profile["joint_names"]
    q0 = torch.tensor([profile["default_joint_pos"][name] for name in names])
    alpha = torch.tensor([profile["action_scale"][name] for name in names])
    policy = Policy(cfg, default_joint_pos=q0, action_scale=alpha).eval()
    if zero_decoder:
        with torch.no_grad():
            for parameter in policy.decoder.parameters():
                parameter.zero_()
    saved["config"]["policy"] = asdict(cfg)
    saved["policy"] = policy.state_dict()
    torch.save(saved, path)
    return path, policy, saved, q0, alpha


@pytest.mark.parametrize("layout", ["packed", "split"])
@pytest.mark.parametrize("zero_decoder", [False, True])
def test_reference_residual_export_composes_next_reference_without_noise(
    checkpoint, tmp_path, layout, zero_decoder,
):
    from supermimic.deployment.onnx_export import export_policy

    ckpt, policy, _, q0, alpha = _reference_residual_checkpoint(
        checkpoint, zero_decoder=zero_decoder,
    )
    output = tmp_path / f"residual_{layout}_{zero_decoder}.onnx"
    report = export_policy(ckpt, output, input_layout=layout, validation_samples=2)
    model, metadata = _metadata(output)
    assert not any(node.op_type.startswith(("Random", "Bernoulli", "Dropout"))
                   for node in model.graph.node)
    schema = json.loads(metadata["onnx_deployment_schema"])
    assert report["schema"] == schema
    action_schema = schema["action"]
    assert action_schema["parameterization"] == "reference_residual"
    assert action_schema["reference_residual_beta"] == 1.0
    assert action_schema["reference_frame_offset"] == 1
    assert action_schema["reference_skip_embedded"]
    assert action_schema["pd_target"] == "default_joint_pos + action_scale * actions"
    assert action_schema["clip"] is None
    assert not schema["observation_noise"]
    assert schema["training_goal_noise"]["root_z_half_width_m"] == .01
    assert schema["training_goal_noise"]["joint_pos_half_width_rad"] == .05
    assert not schema["training_goal_noise"]["enabled_in_export"]
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    for batch in (1, 3):
        obs = torch.randn(batch, 465)
        goal = torch.randn(batch, 155)
        # Each of the five q frames differs; selecting current instead of next
        # reference must fail even for a zero-residual network.
        goal[:, 20:] = torch.arange(5 * 27).reshape(1, -1) * .01
        feeds = ({"obs": torch.cat([goal, obs], -1).numpy()} if layout == "packed"
                 else {"policy_obs": obs.numpy(), "goal": goal.numpy()})
        output_a = session.run(["actions"], feeds)[0]
        with torch.no_grad():
            expected_a = policy(obs, goal).numpy()
        np.testing.assert_allclose(output_a, expected_a, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(output_a, session.run(["actions"], feeds)[0])
        if zero_decoder:
            target = q0.numpy() + alpha.numpy() * output_a
            np.testing.assert_allclose(target, goal[:, 47:74].numpy(), rtol=0, atol=1e-6)


@pytest.mark.parametrize("buffer_name", ["reference_q_default", "reference_action_scale"])
@pytest.mark.parametrize("corruption", ["changed", "missing", "wrong_dtype"])
def test_residual_checkpoint_rejects_inconsistent_physical_baseline(
    checkpoint, buffer_name, corruption,
):
    from supermimic.eval.benchmark import load_policy_from_checkpoint

    path, _, saved, _, _ = _reference_residual_checkpoint(checkpoint)
    if corruption == "missing":
        del saved["policy"][buffer_name]
    elif corruption == "wrong_dtype":
        saved["policy"][buffer_name] = saved["policy"][buffer_name].double()
    else:
        saved["policy"][buffer_name][0] += .01
    torch.save(saved, path)
    with pytest.raises(ValueError, match=buffer_name):
        load_policy_from_checkpoint(path, "cpu")


def test_checkpoint_without_action_configuration_remains_exactly_legacy(checkpoint):
    from supermimic.eval.benchmark import load_policy_from_checkpoint

    path, original, saved = checkpoint
    for field in ("action_mode", "reference_residual_beta", "reference_frame_offset",
                  "goal_noise_z", "goal_noise_joint_pos"):
        saved["config"]["policy"].pop(field)
    torch.save(saved, path)
    loaded, _ = load_policy_from_checkpoint(path, "cpu")
    assert loaded.cfg.action_mode == "default"
    assert loaded.cfg.goal_noise_z == loaded.cfg.goal_noise_joint_pos == 0.0
    assert set(loaded.state_dict()) == set(original.state_dict())
    obs, goal = torch.randn(3, 465), torch.randn(3, 155)
    torch.testing.assert_close(loaded(obs, goal), original(obs, goal), rtol=0, atol=0)
