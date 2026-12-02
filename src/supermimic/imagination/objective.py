"""Policy objective (Eq. 2) and critic GAE targets (Eq. 3)."""

from __future__ import annotations

import torch

from supermimic.imagination.rollout import ImagRollout


def policy_objective(ro: ImagRollout, terminal_values: torch.Tensor | None, gamma: float) -> torch.Tensor:
    """J = mean_n [ sum_t gamma^t c_t r_{t+1} + gamma^H c_H V_H ] (SHAC-style; V_H keeps the gradient w.r.t. s_H).

    terminal_values: (n,) critic estimate at s_H, or None for the critic-free variant.
    A true clip end has zero remaining return. Its arrival reward uses c_{H-1}.
    """
    H = ro.rewards.shape[0]
    disc = gamma ** torch.arange(H, device=ro.rewards.device, dtype=ro.rewards.dtype)
    J = (disc[:, None] * ro.survival[:-1] * ro.rewards).sum(0)
    if terminal_values is not None:
        clip_end = getattr(ro, "clip_end", None)
        if clip_end is not None:
            terminal_values = terminal_values.masked_fill(clip_end, 0.0)
        J = J + (gamma**H) * ro.survival[-1] * terminal_values
    return J.mean()


@torch.no_grad()
def gae_targets(rewards: torch.Tensor, dhat_next: torch.Tensor, values: torch.Tensor,
                gamma: float, lam: float, clip_end: torch.Tensor | None = None) -> torch.Tensor:
    """R_t = r_{t+1} + gamma (1 - d_{t+1}) [ (1-lam) V_{t+1} + lam R_{t+1} ].

    rewards (H, n), dhat_next (H, n) = d_{t+1}, values (H+1, n) = V_0..V_H. Returns (H, n) targets.
    At a finite clip end use R_H = V_H = 0; other windows bootstrap at V_H.
    """
    H = rewards.shape[0]
    next_value = values[H] if clip_end is None else values[H].masked_fill(clip_end, 0.0)
    R = next_value
    out = torch.empty_like(rewards)
    for t in range(H - 1, -1, -1):
        R = rewards[t] + gamma * (1.0 - dhat_next[t]) * ((1.0 - lam) * next_value + lam * R)
        out[t] = R
        next_value = values[t]
    return out
