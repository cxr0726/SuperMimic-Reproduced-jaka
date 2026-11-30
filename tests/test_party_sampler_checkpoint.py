"""A new curriculum must not reinterpret historical checkpoints on resume."""
import copy
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

from supermimic.config import TrainConfig, resolve_training_observations
from supermimic.envs.mdp.party_reset_sampling import PartyResetSampler, PartyResetSamplerCfg
from supermimic.training.loop import Trainer, load_sampler_state


def test_fresh_training_keeps_window_sampler_unless_party_explicitly_selected():
    for robot, expected in (("khan_mini", "window_value"), ("g1", "window_value")):
        cfg = TrainConfig(robot=robot)
        resolve_training_observations(cfg)
        assert cfg.env.reset_sampler == expected
        assert (cfg.env.reset_diversity_clusters, cfg.env.reset_cluster_power, cfg.env.reset_failure_share) == (24, 0., .3)
    cfg = TrainConfig(robot="khan_mini")
    cfg.env.reset_sampler = "partymimic"
    resolve_training_observations(cfg)
    assert cfg.env.reset_sampler == "partymimic"


@pytest.mark.parametrize("algorithm", ["legacy", "window_value", "partymimic"])
def test_resume_inherits_saved_algorithm_and_cluster_parameters(algorithm):
    original = TrainConfig(robot="khan_mini")
    original.env.reset_sampler = algorithm
    original.env.reset_diversity_clusters = 9
    original.env.reset_cluster_power = .5
    original.env.reset_failure_share = .2
    resolve_training_observations(original)
    resume = TrainConfig(robot="khan_mini")
    resolve_training_observations(resume, checkpoint_config=asdict(original))
    assert resume.env.reset_sampler == algorithm
    assert (resume.env.reset_diversity_clusters, resume.env.reset_cluster_power, resume.env.reset_failure_share) == (9, .5, .2)


def test_old_checkpoint_without_sampler_field_means_legacy():
    original = TrainConfig(robot="khan_mini")
    resolve_training_observations(original)
    saved = asdict(original)
    for field in ("reset_sampler", "reset_diversity_clusters", "reset_cluster_power", "reset_failure_share"):
        saved["env"].pop(field)
    cfg = TrainConfig(robot="khan_mini")
    resolve_training_observations(cfg, checkpoint_config=saved)
    assert cfg.env.reset_sampler == "legacy"


@pytest.mark.parametrize(("saved", "requested"), [
    ("partymimic", "legacy"), ("window_value", "partymimic"), ("partymimic", "window_value"),
])
def test_direct_load_rejects_sampler_switch_without_touching_models(saved, requested):
    trainer = Trainer.__new__(Trainer)
    trainer.cfg = TrainConfig(robot="khan_mini", device="cpu")
    trainer.cfg.env.reset_sampler = requested
    trainer.device = "cpu"
    # This object has no networks/optimizers. Algorithm validation must precede
    # any access to those mutable objects, as robot validation already does.
    checkpoint = {"config": {"robot": "khan_mini", "env": {"reset_sampler": saved}}}
    with pytest.raises(ValueError, match="reset sampler requires a fresh run"):
        trainer.load(None, checkpoint=checkpoint)


def _command():
    sampler = PartyResetSampler(PartyResetSamplerCfg(clusters=2),
        bin_clip=torch.tensor([0, 0, 1, 1]), sampleable_bins=torch.ones(4, dtype=torch.bool),
        cluster_labels=torch.tensor([0, 0, 1, 1]), g_max=11.2,
        features=torch.arange(20, dtype=torch.float32).reshape(4, 5))
    command = SimpleNamespace(party_sampler=sampler, sampler_contract={
        "version": 7, "motion_reference_sha256": "reference-content-a", "party_sampler": sampler.contract()})
    command.load_party_sampler_state_dict = sampler.load_state_dict
    return command


def test_training_loader_restores_all_curriculum_statistics():
    original, restored = _command(), _command()
    party = original.party_sampler
    party.update_episodes(torch.tensor([0, 1]), torch.tensor([1, 1]), torch.tensor([7., 3.]), torch.tensor([False, True]))
    party.record_resets(torch.tensor([0, 0, 3]))
    party.reset_probabilities()
    checkpoint = {"sampler_contract": original.sampler_contract, "party_sampler": party.state_dict()}
    assert load_sampler_state(restored, checkpoint)
    for name in ("value", "memory", "failure", "probabilities", "reset_count", "episode_count"):
        torch.testing.assert_close(getattr(party, name), getattr(restored.party_sampler, name), rtol=0, atol=0)
    assert party.num_samples == restored.party_sampler.num_samples
    assert party.num_updates == restored.party_sampler.num_updates


@pytest.mark.parametrize("corruption", ["contract", "missing", "bad_failure", "changed_labels", "changed_features"])
def test_incompatible_party_resume_is_rejected_before_statistics_change(corruption):
    command = _command()
    before = command.party_sampler.state_dict()
    saved = {"sampler_contract": copy.deepcopy(command.sampler_contract), "party_sampler": copy.deepcopy(before)}
    if corruption == "contract":
        saved["sampler_contract"]["motion_reference_sha256"] = "same-names-and-lengths-different-content"
    elif corruption == "missing":
        saved.pop("party_sampler")
    elif corruption == "bad_failure":
        saved["party_sampler"]["failure"][2] = float("nan")
    elif corruption == "changed_labels":
        saved["party_sampler"]["cluster_labels"][0] = 1
    else:
        saved["party_sampler"]["features"][0, 0] += 1
    with pytest.raises(ValueError, match="Party|party"):
        load_sampler_state(command, saved)
    for name in ("value", "memory", "failure", "probabilities", "reset_count", "episode_count"):
        torch.testing.assert_close(getattr(command.party_sampler, name), before[name], rtol=0, atol=0)
