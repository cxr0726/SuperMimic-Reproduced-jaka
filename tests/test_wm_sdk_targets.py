"""Physical angle saturation is shared by WM training, imagination and command history."""

from types import SimpleNamespace

import pytest
import torch

from supermimic.robots.khan_target_limits import sdk_target_bounds
from supermimic.robots.registry import get_robot_spec
from supermimic.world_model.state_spec import StateSpecCfg
from supermimic.world_model.world_model import WorldModel, WorldModelCfg


@pytest.mark.parametrize("normalized", [True, False])
@pytest.mark.parametrize("bounded", [True, False])
def test_pd_targets_in_wm_statistics_and_delay_selection(normalized, bounded):
    names = get_robot_spec("khan_mini").joint_names
    lower, upper = (torch.tensor(bound) for bound in sdk_target_bounds(names))
    # Nonuniform scale and nonzero offset exercise angle-space rather than raw clipping.
    scale = torch.linspace(.2, .8, len(names))
    offset = (lower + upper) / 2
    model = WorldModel(
        WorldModelCfg(hidden=(8,), sdk_target_limits=bounded, delay_history=True,
                      input_normalization=normalized, state_spec=StateSpecCfg(context_layout="khan_dr_v4")),
        SimpleNamespace(num_joints=len(names)), "cpu", action_scale=scale, action_offset=offset,
    )
    shape = (4, len(names))
    cmd = torch.full(shape, 50.0)
    past = torch.full(shape, -50.0)
    # One unsaturated joint must retain its gradient.
    cmd[:, 0] = 0.0
    cmd.requires_grad_()
    past.requires_grad_()
    st = torch.zeros(4, model.spec.state_dim)
    st[:, 3] = 1.0
    ctx = model.spec.xi_offset.repeat(4, 1)
    ctx[:, model.delay_xi_index] = torch.tensor([0., 2., 4., 4.])
    fresh = torch.tensor([False, False, False, True])
    current_target = cmd.detach() * scale + offset
    old_target = past.detach() * scale + offset
    if bounded:
        current_target = current_target.clamp(lower, upper)
        old_target = old_target.clamp(lower, upper)

    if normalized:
        model.update_normalization(st, cmd.detach())
        torch.testing.assert_close(model.action_normalizer._mean, current_target[0])
        as_features = model.action_normalizer
    else:
        def as_features(x):
            return (x - offset) / scale

    received = []
    hook = model.dynamics.register_forward_pre_hook(lambda _, args: received.append(args[1]))
    model.step(st, cmd, ctx, past, fresh)
    hook.remove()
    current, previous = as_features(current_target), as_features(old_target)
    expected_first = torch.stack((current[0], previous[1], previous[2], current[3]))
    expected_last = torch.stack((current[0], current[1], previous[2], current[3]))
    torch.testing.assert_close(received[0], torch.cat((expected_first, expected_last), dim=1))
    grad, prev_grad = torch.autograd.grad(received[0].sum(), (cmd, past))
    assert (grad[:, 0] > 0).tolist() == [True, True, False, True]
    if bounded:
        assert not grad[:, 1:].count_nonzero() and not prev_grad.count_nonzero()
    else:
        assert (grad > 0).all(1).tolist() == [True, True, False, True]
        assert (prev_grad > 0).all(1).tolist() == [False, True, True, False]
