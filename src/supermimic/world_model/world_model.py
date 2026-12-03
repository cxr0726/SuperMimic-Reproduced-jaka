"""Learned dynamics, configurable termination, and analytic observation/reward heads."""

from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass, field
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from supermimic.normalization import RunningNormalizer
from supermimic.robots.khan_target_limits import sdk_target_bounds
from supermimic.robots.registry import get_robot_spec
from supermimic.sim_context import CONTROL_SUBSTEPS, PHYSICS_STEP_MS
from supermimic.world_model.dynamics import MLP, DynamicsMLP
from supermimic.world_model.heads import AnalyticHeads, ReferenceFrame
from supermimic.world_model.state_spec import StateSpec, StateSpecCfg

LEGACY_WM_HIDDEN = (2048, 2048, 2048)


@dataclass
class WorldModelCfg:
    hidden: tuple[int, ...] | None = LEGACY_WM_HIDDEN
    term_hidden: tuple[int, ...] = (64, 64)
    state_spec: StateSpecCfg = field(default_factory=StateSpecCfg)
    term_loss_weight: float = 1.0
    height_threshold: float = 0.25
    tilt_threshold: float = 0.8
    # Legacy standalone/checkpoint defaults; TrainConfig enables the official bundle.
    input_normalization: bool = False
    hidden_layer_norm: bool = False
    hidden_activation: Literal["silu", "gelu"] = "silu"
    termination_mode: Literal["learned", "analytic"] = "learned"
    termination_softness: float = 0.05
    delay_history: bool = False  # Derived from the training environment for Khan.
    sdk_target_limits: bool = False  # Older models consumed unbounded commands.

    @property
    def uses_action_mapping(self) -> bool:
        return self.input_normalization or self.sdk_target_limits


class TerminationHead(nn.Module):
    """P(terminal | state, reference). Input: analytic termination features and their magnitudes."""

    def __init__(self, hidden=(64, 64), height_thr: float = 0.25, tilt_thr: float = 0.8):
        super().__init__()
        self.mlp = MLP(4, tuple(hidden), 1)
        self.register_buffer("scale", torch.tensor([1.0 / height_thr, 1.0 / tilt_thr]))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats (…, 2) = [height error, tilt error] -> logits (…,)"""
        x = feats * self.scale
        return self.mlp(torch.cat([x, x.abs()], dim=-1)).squeeze(-1)


class WorldModel(nn.Module):
    def __init__(self, cfg: WorldModelCfg, heads: AnalyticHeads, device, *,
                 action_scale: torch.Tensor | None = None, action_offset: torch.Tensor | None = None):
        super().__init__()
        self.cfg = cfg
        if cfg.hidden is None:
            raise ValueError("Resolve the training WM hidden layers before constructing the world model")
        if cfg.termination_mode not in ("learned", "analytic"):
            raise ValueError("termination_mode must be learned or analytic")
        if any(not math.isfinite(x) or x <= 0 for x in
               (cfg.height_threshold, cfg.tilt_threshold, cfg.termination_softness)):
            raise ValueError("Termination thresholds and softness must be finite and positive")
        self.spec = StateSpec(cfg.state_spec, device, num_joints=heads.num_joints)
        self.delay_xi_index = None
        if cfg.delay_history:
            delay_slice = self.spec.context.slices.get("delay_steps")
            if delay_slice is None or not math.isclose(self.spec.dt, CONTROL_SUBSTEPS * PHYSICS_STEP_MS / 1000):
                raise ValueError("WM command history requires a Khan delay field and a 20 ms control step")
            self.delay_xi_index = delay_slice.start
        self.dynamics = DynamicsMLP(feat_dim=self.spec.feat_dim,
                                    act_dim=self.spec.num_joints * (2 if cfg.delay_history else 1),
                                    xi_dim=self.spec.xi_dim, hidden=cfg.hidden,
                                    out_dim=self.spec.delta_dim, layer_norm=cfg.hidden_layer_norm,
                                    activation=cfg.hidden_activation)
        self.term_head = (TerminationHead(cfg.term_hidden, cfg.height_threshold, cfg.tilt_threshold)
                          if cfg.termination_mode == "learned" else None)
        if cfg.uses_action_mapping:
            if action_scale is None:
                raise ValueError("WM PD target features require the simulator's action_scale")
            action_scale = torch.as_tensor(action_scale, dtype=torch.float32, device=device)
            action_offset = torch.as_tensor(
                heads.default_joint_pos if action_offset is None else action_offset,
                dtype=torch.float32, device=device)
            if action_scale.shape != (self.spec.num_joints,) or action_offset.shape != action_scale.shape:
                raise ValueError("WM action affine mapping must match the robot's joint order")
            if not torch.isfinite(action_scale).all() or not torch.isfinite(action_offset).all():
                raise ValueError("WM action affine mapping must be finite")
            self.register_buffer("action_scale", action_scale.clone())
            self.register_buffer("action_offset", action_offset.clone())
        if cfg.sdk_target_limits:
            joint_names = get_robot_spec("khan_mini").joint_names
            if len(joint_names) != self.spec.num_joints:
                raise ValueError("SDK target limits require the Khan joint layout")
            if (self.action_scale == 0).any():
                raise ValueError("SDK target limits require nonzero simulator action scales")
            lower, upper = sdk_target_bounds(joint_names)
            self.register_buffer("target_lower", action_scale.new_tensor(lower), persistent=False)
            self.register_buffer("target_upper", action_scale.new_tensor(upper), persistent=False)
        if cfg.input_normalization:
            self.state_normalizer = RunningNormalizer(self.spec.feat_dim)
            self.action_normalizer = RunningNormalizer(self.spec.num_joints)
        # Heads own no parameters. Share the FK and limits, but bind each WM
        # to its own state convention even when a caller reuses a heads object.
        self.heads = copy(heads)
        self.heads.representation = cfg.state_spec.representation
        self.to(device)

    # ------------------------------------------------------------------ one step

    def step(self, s: torch.Tensor, action: torch.Tensor, xi: torch.Tensor,
             prev_exec: torch.Tensor | None = None, first_step: torch.Tensor | None = None) -> torch.Tensor:
        """Predict one step from the commands that actually reach the plant."""
        feat = self.spec.canonical(s)
        if self.cfg.input_normalization:
            # Empirical moments operate on physical values in the WM feature frames.
            feat = self.state_normalizer(feat * self.spec.in_scale)
        action = self._action_features(action)
        index = self.delay_xi_index
        if index is not None:
            if prev_exec is None or first_step is None:
                raise ValueError("Delayed WM steps require the previous executed command and reset flag")
            prev_exec = self._action_features(prev_exec)
            lag = xi[..., index:index + 1]
            lag = torch.where(first_step.unsqueeze(-1), 0.0, lag)
            first = torch.where(lag > 0, prev_exec, action)
            last = torch.where(lag >= CONTROL_SUBSTEPS, first, action)
            action = torch.cat((first, last), dim=-1)
            # A constant command has no within-step switch. Do not expose a
            # reset or full-period lag as a physical difference to the network.
            split = torch.where(lag >= CONTROL_SUBSTEPS, 0.0, lag)
            xi = torch.cat((xi[..., :index], split, xi[..., index + 1:]), dim=-1)
        delta = self.dynamics(feat, action, self.spec.normalize_xi(xi))
        return self.spec.integrate(s, delta)

    def proc_action(self, action: torch.Tensor) -> torch.Tensor:
        """Requested PD angle in radians, before encoder bias/actuator delay."""
        target = action * self.action_scale + self.action_offset
        if self.cfg.sdk_target_limits:
            target = torch.clamp(target, self.target_lower, self.target_upper)
        return target

    def _action_features(self, action: torch.Tensor) -> torch.Tensor:
        if self.cfg.input_normalization:
            return self.action_normalizer(self.proc_action(action))
        if self.cfg.sdk_target_limits:
            # The non-normalized WM takes actor units; map the bounded angle back.
            return (self.proc_action(action) - self.action_offset) / self.action_scale
        return action

    @torch.no_grad()
    def update_normalization(self, states: torch.Tensor, actions: torch.Tensor) -> None:
        """One update from fresh physical transitions, never from replay/imagination."""
        if not self.cfg.input_normalization:
            return
        features = self.spec.canonical(states) * self.spec.in_scale
        for normalizer, values in ((self.state_normalizer, features),
                                   (self.action_normalizer, self.proc_action(actions))):
            normalizer.train()
            normalizer.update(values.reshape(-1, values.shape[-1]))
            normalizer.eval()

    def _termination_from_features(self, feats: torch.Tensor) -> torch.Tensor:
        if self.cfg.termination_mode == "analytic":
            error = torch.maximum(feats[..., 0].abs() / self.cfg.height_threshold,
                                  feats[..., 1].abs() / self.cfg.tilt_threshold)
            return (error - 1.0) / self.cfg.termination_softness
        return self.term_head(feats)

    def termination_logits(self, s_next: torch.Tensor, ref: ReferenceFrame) -> torch.Tensor:
        # The pelvis is the free-joint body, so its pose is the state's root pose: no FK needed.
        feats = self.heads.termination_features(s_next[..., 0:3], s_next[..., 3:7], ref)
        return self._termination_from_features(feats)

    # ------------------------------------------------------------------ Eq. 1

    def _loss_step(self, s, a, xi, s_true, done, ref_root_pos, ref_root_quat,
                   prev_exec=None, first_step=None):
        """One autoregressive step of Eq. 1: returns (s_next, sq_err (n,70), term_bce (n,), logits (n,))."""
        s_next = self.step(s, a, xi, prev_exec, first_step)
        e = self.spec.error_vector(s_next, s_true)
        feats = self.heads.termination_features(s_next[..., 0:3], s_next[..., 3:7], ReferenceFrame(None, None, None, None, ref_root_pos, ref_root_quat))
        logits = self._termination_from_features(feats)
        # Analytic termination is a known rule, not another supervised loss on
        # the dynamics. Its gradients still flow through actor imagination.
        bce = (F.binary_cross_entropy_with_logits(logits, done, reduction="none")
               if self.cfg.termination_mode == "learned" else torch.zeros_like(done))
        return s_next, e * e, bce, logits

    def enable_compile(self, mode: str | None = "default") -> None:
        self._loss_step_fn = torch.compile(self._loss_step, mode=None if mode == "default" else mode, dynamic=False) if mode else self._loss_step

    def _window_rollout(self, initial_state: torch.Tensor, actions: torch.Tensor, xi: torch.Tensor,
                        prev_exec: torch.Tensor | None = None,
                        first_step: torch.Tensor | None = None) -> torch.Tensor:
        """Predict every transition in a replay window without teacher forcing.

        Keeping this complete recurrence in one tensor-only function lets
        Inductor optimize its forward and backward together. The replay schema
        contains k+1 states and k actions: all k transitions are retained.
        """
        state = initial_state
        predictions = []
        continuing = torch.zeros_like(first_step) if first_step is not None else None
        for action in actions.unbind(0):
            state = self.step(state, action, xi, prev_exec, first_step)
            predictions.append(state)
            prev_exec, first_step = action, continuing
        return torch.stack(predictions)

    def _window_losses(self, predictions: torch.Tensor, targets: torch.Tensor,
                       done: torch.Tensor, ref_root_pos: torch.Tensor,
                       ref_root_quat: torch.Tensor):
        """Batch analytic errors/termination over time, preserving Eq. 1.

        Leading dimensions are (k, batch). Only the dynamics recurrence is
        sequential; target errors and termination features have no dependence
        between time indices and can be evaluated in one batch.
        """
        error = self.spec.error_vector(predictions, targets)
        squared_error = error.square()
        reference = ReferenceFrame(None, None, None, None, ref_root_pos, ref_root_quat)
        features = self.heads.termination_features(
            predictions[..., :3], predictions[..., 3:7], reference,
        )
        logits = self._termination_from_features(features)
        term_bce = (F.binary_cross_entropy_with_logits(logits, done, reduction="none")
                    if self.cfg.termination_mode == "learned" else torch.zeros_like(done))
        # Equal weighting of every transition and sample, exactly as in the
        # stepwise sum of per-step batch means (up to FP reduction order).
        state_loss = squared_error.sum(-1).mean()
        term_loss = term_bce.mean()
        loss = state_loss + self.cfg.term_loss_weight * term_loss
        with torch.no_grad():
            metrics = {
                "state_loss": state_loss.detach(),
                "term_bce": term_loss.detach(),
                "nse_1step": squared_error[0].mean(),
                "nse_kstep": squared_error[-1].mean(),
                "term_acc": ((logits > 0).float() == done).float().mean(),
            }
        return loss, metrics

    def window_loss_full(self, states: torch.Tensor, a_exec: torch.Tensor,
                         xi: torch.Tensor, done: torch.Tensor,
                         ref_root_pos: torch.Tensor, ref_root_quat: torch.Tensor,
                         prev_exec: torch.Tensor | None = None, first_step: torch.Tensor | None = None):
        """Tensor-only complete rollout plus batched loss, eager or compiled.

        Execution wrappers are installed by WorldModelTrainer and do not add
        parameters/buffers or update normalization statistics.
        """
        rollout = getattr(self, "_window_rollout_fn", None) or self._window_rollout
        losses = getattr(self, "_window_losses_fn", None) or self._window_losses
        predictions = rollout(states[0], a_exec, xi, prev_exec, first_step)
        return losses(predictions, states[1:], done, ref_root_pos, ref_root_quat)

    def window_loss(self, states: torch.Tensor, a_exec: torch.Tensor, xi: torch.Tensor,
                    done: torch.Tensor, refs: list[ReferenceFrame], prev_exec: torch.Tensor | None = None,
                    first_step: torch.Tensor | None = None):
        """k-step autoregressive loss.

        states: (k+1, n, 71) logged states; a_exec: (k, n, 29); xi: (n, 33);
        done: (k, n) termination label of states 1..k; refs[j]: reference of transition j (for the
        termination features of state j+1).
        """
        k = a_exec.shape[0]
        s = states[0]
        total_state = 0.0
        total_term = 0.0
        metrics = {}
        err_first = None
        err_last = None
        acc_num = 0.0
        step_fn = getattr(self, "_loss_step_fn", None) or self._loss_step
        continuing = torch.zeros_like(first_step) if first_step is not None else None
        for j in range(k):
            action = a_exec[j]
            s, sq, bce, logits = step_fn(
                s, action, xi, states[j + 1], done[j], refs[j].root_pos_w, refs[j].root_quat_w,
                prev_exec, first_step,
            )
            prev_exec, first_step = action, continuing
            total_state = total_state + sq.sum(-1).mean()
            total_term = total_term + bce.mean()
            with torch.no_grad():
                nse = sq.mean(-1).mean()
                if j == 0:
                    err_first = nse
                err_last = nse
                acc_num += ((logits > 0).float() == done[j]).float().mean()
        loss = total_state / k + self.cfg.term_loss_weight * total_term / k
        # Metrics stay on-device (detached tensors): a float() here would stall the CPU on the
        # forward pass every minibatch, which in data-parallel runs turns into lockstep waiting.
        metrics.update(
            state_loss=(total_state / k).detach(),
            term_bce=(total_term / k).detach(),
            nse_1step=err_first.detach(),
            nse_kstep=err_last.detach(),
            term_acc=(acc_num / k).detach(),
        )
        return loss, metrics

    # ------------------------------------------------------------------ diagnostics

    @torch.no_grad()
    def rollout_error(self, states: torch.Tensor, a_exec: torch.Tensor, xi: torch.Tensor,
                      prev_exec: torch.Tensor | None = None,
                      first_step: torch.Tensor | None = None) -> torch.Tensor:
        """Open-loop k-step normalised squared error per step (k,), averaged over the batch."""
        predictions = self._window_rollout(states[0], a_exec, xi, prev_exec, first_step)
        return self.spec.normalized_sq_error(predictions, states[1:]).mean(dim=1)
