"""Physical reset timing, eligibility and resume of the PartyMimic curriculum."""

from types import SimpleNamespace

import pytest
import torch

from supermimic.envs.mdp.commands import MultiClipMotionCommand, MultiClipMotionCommandCfg
from supermimic.envs.mdp.party_reset_sampling import PartyResetSampler, PartyResetSamplerCfg
from supermimic.envs.mdp.reset_sampling import ResetEpisodeDiagnostics


def command(n=2):
    cmd = MultiClipMotionCommand.__new__(MultiClipMotionCommand)
    cmd.cfg = MultiClipMotionCommandCfg(
        npz_files=[], anchor_body_name="pelvis", body_names=("pelvis",),
        reset_sampler="partymimic", reset_diversity_clusters=0,
        reset_min_remaining_steps=32, merge_short_tail_bins=True, tail_bin_merge_fraction=1.,
    )
    cmd._env = SimpleNamespace(
        num_envs=n, device="cpu", common_step_counter=0, reward_buf=torch.full((n,), .08),
        termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool)),
        scene=SimpleNamespace(env_origins=torch.zeros(n, 3)),
    )
    lib = SimpleNamespace(
        num_bins=5, num_clips=3, num_frames=232, device=torch.device("cpu"),
        clip_start=torch.tensor([0, 101, 212]), clip_last=torch.tensor([100, 211, 231]),
        frame_clip=torch.repeat_interleave(torch.arange(3), torch.tensor([101, 111, 20])),
        bin_start=torch.tensor([0, 50, 101, 151, 212]),
        bin_end=torch.tensor([50, 101, 151, 212, 232]),
        bin_clip=torch.tensor([0, 0, 1, 1, 2]),
        clips=[SimpleNamespace(name=name, length=length) for name, length in zip(
            ("balance", "kick", "too_short"), (101, 111, 20), strict=True)],
    )
    lib.bin_of_frame = lambda frames: torch.searchsorted(lib.bin_start, frames.contiguous(), right=True) - 1
    lib.last_frame_of = lambda frames: lib.clip_last[lib.frame_clip[frames]]

    def reference(frames):
        size = frames.numel()
        q = torch.zeros(size, 4)
        q[:, 0] = 1
        return SimpleNamespace(
            root_pos_w=torch.zeros(size, 3), root_quat_w=q,
            root_lin_vel_w=torch.zeros(size, 3), root_ang_vel_w=torch.zeros(size, 3),
            joint_pos=torch.zeros(size, 2), joint_vel=torch.zeros(size, 2),
        )

    lib.ref = reference
    cmd.library = lib
    cmd._configure_reset_sampling()
    labels = torch.where(cmd.sampleable_bins, 0, -1)
    cmd.party_sampler = PartyResetSampler(
        PartyResetSamplerCfg(clusters=0), bin_clip=lib.bin_clip,
        sampleable_bins=cmd.sampleable_bins, cluster_labels=labels, g_max=cmd.cfg.g_max,
    )
    cmd.window_sampler = None
    cmd.bin_return, cmd.bin_memory = cmd.party_sampler.value, cmd.party_sampler.memory
    cmd.frame = torch.zeros(n, dtype=torch.long)
    cmd.clip_end = torch.zeros(n, dtype=torch.bool)
    cmd.forced_frame = torch.full((n,), -1, dtype=torch.long)
    cmd.ep_len = torch.zeros(n, dtype=torch.long)
    cmd.ep_reward_sum = torch.zeros(n, dtype=torch.float64)
    cmd.ep_discounted_return = torch.zeros(n, dtype=torch.float64)
    cmd.episode_start_bin = torch.zeros(n, dtype=torch.long)
    cmd.last_logged_step = torch.zeros(n, dtype=torch.long)
    cmd.reset_diagnostics = ResetEpisodeDiagnostics(n, "cpu", cmd.cfg.gamma)
    cmd.metrics = {"sampling_entropy": torch.zeros(n), "episode_return_to_go": torch.zeros(n)}
    cmd._write_reference_state_to_sim = lambda *args, **kwargs: None
    return cmd


def test_finalize_uses_episode_start_and_pre_reset_end_bins_once(monkeypatch):
    cmd = command()
    cmd.frame[:] = torch.tensor([68, 170])
    cmd.episode_start_bin[:] = torch.tensor([0, 2])
    cmd.ep_len[:] = torch.tensor([3, 1])
    cmd.ep_reward_sum[:] = torch.tensor([.24, .08], dtype=torch.float64)
    cmd.ep_discounted_return[:] = torch.tensor([.237608, .08], dtype=torch.float64)
    cmd._env.termination_manager.terminated[:] = torch.tensor([True, False])
    # A timeout does not suppress a simultaneous physical failure in this
    # episode-based algorithm; the official window sampler retains its own rule.
    cmd._env.termination_manager.time_outs = torch.tensor([True, True])
    observed = []
    original = cmd.party_sampler.update_episodes

    def capture(start_bins, end_bins, targets, terminated):
        observed.append(tuple(x.clone() for x in (start_bins, end_bins, targets, terminated)))
        original(start_bins, end_bins, targets, terminated)

    monkeypatch.setattr(cmd.party_sampler, "update_episodes", capture)
    monkeypatch.setattr("supermimic.envs.mdp.commands.update_bin_returns",
                        lambda *args: pytest.fail("PartyMimic must not also update the legacy sampler"))
    cmd.forced_frame[:] = torch.tensor([101, 0])
    cmd._resample_command(torch.tensor([0, 1]))
    assert len(observed) == 1
    starts, ends, targets, failed = observed[0]
    assert starts.tolist() == [0, 2]
    assert ends.tolist() == [1, 3]
    assert failed.tolist() == [True, False]
    torch.testing.assert_close(targets, torch.tensor([.237608, 8.], dtype=torch.float64))
    assert cmd.frame.tolist() == [101, 0]
    assert cmd.ep_len.tolist() == [0, 0]


def test_initial_reset_never_creates_a_failure_or_return_sample(monkeypatch):
    cmd = command()
    monkeypatch.setattr(cmd.party_sampler, "update_episodes",
                        lambda *args: pytest.fail("Initial reset has no completed physical episode"))
    cmd._resample_command(torch.tensor([0, 1]))
    assert cmd.ep_len.tolist() == [0, 0]
    assert torch.count_nonzero(cmd.party_sampler.failure) == 0


def test_reset_exposure_records_forced_final_starts_and_rejects_invalid():
    cmd = command()
    cmd.forced_frame[:] = torch.tensor([101, 50])
    cmd._resample_command(torch.tensor([0, 1]))
    assert cmd.party_sampler.reset_count.tolist() == [0, 1, 1, 0, 0]
    before = cmd.party_sampler.reset_count.clone()
    cmd.forced_frame[0] = 69
    with pytest.raises(RuntimeError, match="at least 32"):
        cmd._resample_command(torch.tensor([0]))
    torch.testing.assert_close(cmd.party_sampler.reset_count, before, rtol=0, atol=0)


def test_random_starts_respect_horizon_clip_edges_and_unusable_clip():
    cmd = command()
    torch.manual_seed(19)
    frames = cmd._sample_frames(20_000)
    assert cmd._valid_reset_frames(frames).all()
    assert (frames < 212).all()
    assert (frames < 69).any() and (frames >= 101).any()
    assert cmd.party_sampler.probabilities[-1] == 0
    assert torch.isfinite(cmd.metrics["sampling_entropy"]).all()
    cmd.forced_frame[0] = 69  # Only 31 subsequent steps, one short of H32.
    with pytest.raises(RuntimeError, match="at least 32"):
        cmd._resample_command(torch.tensor([0]))


def test_ongoing_terminal_reward_is_recorded_before_party_finalize(monkeypatch):
    cmd = command(1)
    cmd.frame[:] = 67
    cmd.episode_start_bin[:] = 0
    cmd.ep_len[:] = 2
    cmd.ep_reward_sum[:] = .16
    cmd.ep_discounted_return[:] = .1592
    cmd._env.common_step_counter = 1
    cmd._env.reward_buf[:] = .08
    cmd._env.termination_manager.terminated[:] = True
    seen = []
    monkeypatch.setattr(cmd.party_sampler, "update_episodes", lambda a, b, targets, d: seen.append(targets.clone()))
    cmd._resample_command(torch.tensor([0]))
    assert len(seen) == 1
    assert seen[0].item() == pytest.approx(.237608)
    # Repeating the reset at the same physical step must not double count it.
    cmd._resample_command(torch.tensor([0]))
    assert len(seen) == 1


def test_party_state_roundtrip_preserves_aliases_and_sampling_contract(monkeypatch):
    monkeypatch.setattr("supermimic.envs.mdp.commands.motion_reference_digest",
                        lambda lib: "reference-content-digest")
    cmd, restored = command(), command()
    cmd.party_sampler.update_episodes(torch.tensor([0, 2]), torch.tensor([1, 3]),
                                     torch.tensor([1., 5.]), torch.tensor([True, False]))
    cmd._sample_frames(3)
    state = cmd.party_sampler_state_dict()
    aliases = (restored.bin_return.data_ptr(), restored.bin_memory.data_ptr())
    restored.load_party_sampler_state_dict(state)
    torch.testing.assert_close(restored.bin_return, cmd.bin_return, rtol=0, atol=0)
    torch.testing.assert_close(restored.bin_memory, cmd.bin_memory, rtol=0, atol=0)
    assert aliases == (restored.bin_return.data_ptr(), restored.bin_memory.data_ptr())
    contract = cmd._make_sampler_contract()
    assert contract["version"] == 7
    assert contract["algorithm"] == "partymimic_cluster_failure"
    assert contract["reset_min_remaining_steps"] == 32
    assert contract["failure_timeout_precedence"] == "failure"
    assert contract["party_sampler"] == cmd.party_sampler.contract()
    assert contract["motion_reference_sha256"] == "reference-content-digest"
    restored.reset_sampler_statistics()
    assert not torch.count_nonzero(restored.party_sampler.failure)


def test_party_finalizing_is_distinct_from_window_transition_updates():
    cmd = command(1)
    # The window-only trainer hook remains a no-op for the episode sampler.
    before = cmd.party_sampler_state_dict()
    assert cmd.record_window_transition(
        torch.tensor([10]), torch.tensor([.1]), torch.tensor([True]),
        torch.tensor([False]), torch.tensor([False]),
    ) is None
    after = cmd.party_sampler_state_dict()
    for name, value in before.items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(after[name], value, rtol=0, atol=0)


def test_cached_resume_topology_never_refits_clusters(monkeypatch):
    cmd = command()
    labels = torch.tensor([0, 0, 1, 1, -1])
    features = torch.arange(25, dtype=torch.float32).reshape(5, 5)
    cmd.cfg.reset_diversity_clusters = 2
    cmd.cfg.party_cluster_state = {"cluster_labels": labels, "features": features}
    monkeypatch.setattr("supermimic.envs.mdp.commands.build_motion_clusters",
                        lambda *args, **kwargs: pytest.fail("Resume must reuse saved cluster topology"))
    cmd._configure_party_sampler()
    torch.testing.assert_close(cmd.party_sampler.cluster_labels, labels, rtol=0, atol=0)
    expected = PartyResetSampler(
        PartyResetSamplerCfg(clusters=2), bin_clip=cmd.library.bin_clip,
        sampleable_bins=cmd.sampleable_bins, cluster_labels=labels,
        g_max=cmd.cfg.g_max, features=features,
    )
    assert cmd.party_sampler.contract() == expected.contract()
    assert cmd.bin_return.data_ptr() == cmd.party_sampler.value.data_ptr()
    assert cmd.bin_memory.data_ptr() == cmd.party_sampler.memory.data_ptr()


@pytest.mark.parametrize("state,match", [
    ([], "checkpoint dictionary"),
    ({"features": None}, "cluster_labels"),
    ({"cluster_labels": torch.zeros(5), "features": None}, "cluster_labels"),
    ({"cluster_labels": torch.tensor([0, 0, 1, 1, -1]), "features": None}, "requires saved features"),
    ({"cluster_labels": torch.tensor([0, 0, 1, 1, -1]), "features": []}, "floating-point"),
])
def test_malformed_cached_topology_is_rejected(state, match):
    cmd = command()
    cmd.cfg.reset_diversity_clusters = 2
    cmd.cfg.party_cluster_state = state
    with pytest.raises(ValueError, match=match):
        cmd._configure_party_sampler()
