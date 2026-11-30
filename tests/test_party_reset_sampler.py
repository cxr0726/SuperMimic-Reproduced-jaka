"""PartyMimic reset-mixture invariants and Khan's H32 boundary adaptation."""

import copy
import math

import pytest
import torch

from supermimic.envs.mdp.party_reset_sampling import PartyResetSampler, PartyResetSamplerCfg


def _sampler(*, clips=None, eligible=None, labels=None, **kwargs):
    clips = [0, 0, 0, 1, 1, 2, 2] if clips is None else clips
    eligible = [True, True, True, True, False, True, True] if eligible is None else eligible
    labels = [0, 0, 0, 1, -1, 1, 2] if labels is None else labels
    return PartyResetSampler(
        PartyResetSamplerCfg(clusters=3, **kwargs),
        bin_clip=torch.tensor(clips, dtype=torch.long),
        sampleable_bins=torch.tensor(eligible, dtype=torch.bool),
        cluster_labels=torch.tensor(labels, dtype=torch.long),
        g_max=10.,
    )


def _assert_state_equal(actual, expected):
    assert actual.keys() == expected.keys()
    for key in actual:
        if isinstance(actual[key], torch.Tensor):
            assert torch.equal(actual[key], expected[key]), key
        else:
            assert actual[key] == expected[key], key


def test_mixture_matches_independent_scalar_reference():
    sampler = _sampler()
    sampler.value.copy_(torch.tensor([0., 2., 4., 6., -100., 8., 10.]))
    sampler.memory.copy_(torch.tensor([.05, .1, .2, .15, 0., .2, .3]))
    sampler.failure.copy_(torch.tensor([0., .2, 0., 0., .4, 0., .6]))

    # Independent scalar oracle: three clusters have 3, 2 and 1 eligible bins.
    cluster = [1 / 9, 1 / 9, 1 / 9, 1 / 6, 0., 1 / 6, 1 / 3]
    unnormalized = [1., math.exp(-5), math.exp(-10), math.exp(-15), 0., math.exp(-20), math.exp(-25)]
    hard = [x / sum(unnormalized) for x in unnormalized]
    old_memory = [.05, .1, .2, .15, 0., .2, .3]
    memory = [.999 * old + .001 * q for old, q in zip(old_memory, hard, strict=True)]
    # End-bin masses .2/.4/.6 move to reset bins 0/3/5, respectively.
    failure = [1 / 6, 0., 0., 1 / 3, 0., 1 / 2, 0.]
    expected = [
        .35 * c + .28 * q + .07 * m + .3 * f
        for c, q, m, f in zip(cluster, hard, memory, failure, strict=True)
    ]

    actual = sampler.reset_probabilities()
    torch.testing.assert_close(sampler.cluster_probabilities, torch.tensor(cluster), atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(sampler.memory, torch.tensor(memory), atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(actual, torch.tensor(expected), atol=1e-7, rtol=1e-6)
    assert actual[4].item() == 0.
    assert abs(actual.sum().item() - 1.) < 1e-6


@pytest.mark.parametrize(
    ("power", "expected"),
    [(0., [1 / 9, 1 / 9, 1 / 9, 1 / 6, 0., 1 / 6, 1 / 3]),
     (1., [1 / 6, 1 / 6, 1 / 6, 1 / 6, 0., 1 / 6, 1 / 6])],
)
def test_cluster_power_interpolates_balance_and_uniform_bins(power, expected):
    sampler = _sampler(cluster_power=power)
    torch.testing.assert_close(sampler.cluster_probabilities, torch.tensor(expected))


def test_empty_clusters_receive_no_mass_and_do_not_create_nan():
    sampler = _sampler(clips=[0, 0, 1], eligible=[True] * 3, labels=[0, 2, 2])
    torch.testing.assert_close(sampler.cluster_probabilities, torch.tensor([.5, .25, .25]))
    assert torch.isfinite(sampler.reset_probabilities()).all()


def test_no_failures_preserve_the_full_base_mixture():
    with_share = _sampler(failure_share=.3)
    no_share = _sampler(failure_share=0.)
    values = torch.tensor([0., 2., 4., 6., -100., 8., 10.])
    with_share.value.copy_(values)
    no_share.value.copy_(values)
    torch.testing.assert_close(with_share.reset_probabilities(), no_share.reset_probabilities())
    assert with_share.failure_distribution().sum().item() == 0.


def test_tiny_failure_mass_preserves_party_multinomial_epsilon_semantics():
    sampler = _sampler()
    sampler.failure[1] = 1e-8
    base = .5 * sampler.cluster_probabilities + .5 * sampler.uniform
    # Party divides by max(sum, 1e-6) then lets multinomial normalize the
    # mixture. A tiny old failure history thus gradually loses its influence.
    expected = .7 * base
    expected[0] += .3 * .01
    expected /= expected.sum()
    torch.testing.assert_close(sampler.reset_probabilities(), expected)


def test_nonfinite_physical_target_is_rejected_before_statistics_change():
    sampler = _sampler()
    before = sampler.state_dict()
    with pytest.raises(RuntimeError, match="targets must be finite"):
        sampler.update_episodes(torch.tensor([0]), torch.tensor([1]), torch.tensor([float("nan")]), torch.tensor([True]))
    _assert_state_equal(sampler.state_dict(), before)


def test_failure_predecessor_stays_in_clip_and_projects_ineligible_tail():
    sampler = _sampler(
        clips=[0, 0, 1, 1, 1, 1, 2, 2],
        eligible=[True, True, True, False, False, False, True, True],
        labels=[0, 0, 1, -1, -1, -1, 2, 2],
    )
    # First bin of clip 1 must reset to itself, never the previous clip's bin 1.
    # Failure in excluded tail bin 5 must retreat to legal bin 2, not bin 4.
    sampler.failure[2], sampler.failure[5], sampler.failure[6] = .5, .25, .25
    expected = torch.tensor([0., 0., .75, 0., 0., 0., .25, 0.])
    torch.testing.assert_close(sampler.failure_distribution(), expected)
    sampler.reset_probabilities()
    assert torch.equal(sampler.probabilities[[3, 4, 5]], torch.zeros(3))


def test_failure_in_clip_without_eligible_reset_is_discarded():
    sampler = _sampler(
        clips=[0, 0, 1, 1, 2], eligible=[True, True, False, False, True],
        labels=[0, 0, -1, -1, 2],
    )
    sampler.failure[2:4] = 1.
    assert sampler.failure_distribution().sum().item() == 0.
    expected = _sampler(
        clips=[0, 0, 1, 1, 2], eligible=[True, True, False, False, True],
        labels=[0, 0, -1, -1, 2], failure_share=0.,
    )
    torch.testing.assert_close(sampler.reset_probabilities(), expected.reset_probabilities())


def test_duplicate_episodes_are_averaged_before_one_ema_and_are_order_invariant():
    samplers = [_sampler(clips=[0] * 4, eligible=[True] * 4, labels=[0, 0, 1, 2]) for _ in range(2)]
    for sampler in samplers:
        sampler.value.fill_(8.)
        sampler.failure.fill_(.4)
    starts = torch.tensor([0, 0, 1, 1])
    ends = torch.tensor([2, 2, 3, 3])
    targets = torch.tensor([2., 6., 5., 7.])
    terminated = torch.tensor([True, False, True, True])
    samplers[0].update_episodes(starts, ends, targets, terminated)
    samplers[1].update_episodes(starts.flip(0), ends.flip(0), targets.flip(0), terminated.flip(0))
    # Start-bin means 4/6, EMA .2; end-bin failure rates .5/1 after .999 decay.
    expected_value = torch.tensor([7.2, 7.6, 8., 8.])
    expected_failure = torch.tensor([.3996, .3996, .40964, .45964])
    for sampler in samplers:
        torch.testing.assert_close(sampler.value, expected_value)
        torch.testing.assert_close(sampler.failure, expected_failure)
        torch.testing.assert_close(sampler.memory, torch.full((4,), .25))
    _assert_state_equal(samplers[0].state_dict(), samplers[1].state_dict())


def test_empty_episode_batch_and_probability_reads_do_not_advance_statistics():
    sampler = _sampler()
    sampler.failure[1] = .8
    before = sampler.state_dict()
    sampler.update_episodes(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long),
                            torch.empty(0), torch.empty(0, dtype=torch.bool))
    _ = sampler.probabilities
    _ = sampler.failure_distribution()
    _assert_state_equal(sampler.state_dict(), before)


def test_checkpoint_roundtrip_resumes_the_next_probability_update():
    sampler = _sampler()
    sampler.update_episodes(torch.tensor([0, 0, 5]), torch.tensor([2, 3, 6]),
                            torch.tensor([2., 4., 8.]), torch.tensor([True, False, True]))
    sampler.reset_probabilities()
    saved = sampler.state_dict()
    restored = _sampler()
    restored.validate_state_dict(saved)
    restored.load_state_dict(saved)
    _assert_state_equal(restored.state_dict(), saved)
    torch.testing.assert_close(sampler.reset_probabilities(), restored.reset_probabilities(), rtol=0, atol=0)
    sampler.value.add_(1.)
    assert not torch.equal(saved["value"], sampler.value), "snapshot aliased live statistics"


@pytest.mark.parametrize("bad_kind", ["nan", "negative_memory", "ineligible_probability", "failure_above_one", "contract"])
def test_invalid_checkpoint_is_rejected_before_any_buffer_changes(bad_kind):
    sampler = _sampler()
    before = sampler.state_dict()
    bad = copy.deepcopy(before)
    bad["value"].fill_(123.)  # A partial load would be observable.
    if bad_kind == "nan":
        bad["probabilities"][0] = float("nan")
    elif bad_kind == "negative_memory":
        bad["memory"][0] = -.1
    elif bad_kind == "ineligible_probability":
        bad["probabilities"][4] = .1
        bad["probabilities"][0] -= .1
    elif bad_kind == "failure_above_one":
        bad["failure"][1] = 1.01
    else:
        bad["contract"]["g_max"] = 20.
    with pytest.raises(ValueError):
        sampler.load_state_dict(bad)
    _assert_state_equal(sampler.state_dict(), before)


def test_checkpoint_rejects_changed_cluster_or_clip_boundary_geometry():
    saved = _sampler().state_dict()
    for changed in (_sampler(labels=[1, 0, 0, 1, -1, 1, 2]),
                    _sampler(clips=[0, 0, 1, 1, 1, 2, 2])):
        with pytest.raises(ValueError, match="contract"):
            changed.load_state_dict(saved)


def test_reset_discards_adaptive_statistics_and_restores_initial_distribution():
    sampler = _sampler()
    initial = sampler.state_dict()
    sampler.update_episodes(torch.tensor([0]), torch.tensor([6]), torch.tensor([4.]), torch.tensor([True]))
    sampler.reset_probabilities()
    sampler.reset()
    _assert_state_equal(sampler.state_dict(), initial)
