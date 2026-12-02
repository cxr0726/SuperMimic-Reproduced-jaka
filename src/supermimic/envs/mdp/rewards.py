"""Analytic BeyondMimic tracking reward in torch (plan D4/D7).

One differentiable implementation shared by the simulator side (tests / logging)
and the imagination side (world-model reward head). Mirrors mjlab's
``tasks/tracking/mdp/rewards.py`` term by term, including the re-anchoring of the
reference bodies to the robot anchor in xy + yaw only
(``MotionCommand.update_relative_body_poses``).

Inputs are world-frame link quantities of the *tracked* bodies (same ordering as
``TRACKED_BODIES``), the anchor being one of them (``anchor_index``).
Rewards are returned already weighted and multiplied by ``dt`` like mjlab's reward
manager (``scale_rewards_by_dt=True``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import quat_apply, quat_box_minus, quat_inv, quat_mul, yaw_quat

from supermimic.sim_context import KHAN_ANKLE_JOINTS, KHAN_FOOT_BODIES

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.scene_entity_config import SceneEntityCfg

NECK_JOINT_NAMES = ("Neck_yaw_joint", "Neck_pitch_joint")
KHAN_FOOT_BODY_NAMES = KHAN_FOOT_BODIES


def _select_scalars(values: torch.Tensor, ids: Sequence[int]) -> torch.Tensor:
    # Static selects avoid implicit pageable CPU->CUDA copies of list indices
    # when an entire (uncompiled as well as compiled) update is captured.
    return torch.stack([values[..., index] for index in ids], dim=-1)


def _selected_bodies(values: torch.Tensor, ids: Sequence[int]) -> torch.Tensor:
    return torch.stack([values[..., index, :] for index in ids], dim=-2)


@dataclass
class TrackingRewardCfg:
    std_body_pos: float = 0.3
    std_body_ori: float = 0.4
    std_body_lin_vel: float = 1.0
    std_body_ang_vel: float = 3.14
    std_root_pos: float = 0.3
    std_root_ori: float = 0.4
    w_body_pos: float = 1.0
    w_body_ori: float = 1.0
    w_body_lin_vel: float = 1.0
    w_body_ang_vel: float = 1.0
    w_root_pos: float = 0.5
    w_root_ori: float = 0.5
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    std_neck_pos: float = 0.3
    std_neck_vel: float = 1.0
    w_neck_pos: float = 0.0
    w_neck_vel: float = 0.0
    std_foot_pos: float = 0.1
    std_foot_ori: float = 0.25
    w_foot_pos: float = 0.0
    w_foot_ori: float = 0.0
    dt: float = 0.02
    w_ankle_action_second_diff: float = 0.0

    @classmethod
    def for_joint_names(
        cls, joint_names: Sequence[str], *, foot_tracking: bool = False,
        ankle_action_second_diff_weight: float = 0.0,
    ) -> TrackingRewardCfg:
        """Enable optional robot-specific rewards from training configuration."""
        if not isfinite(ankle_action_second_diff_weight) or ankle_action_second_diff_weight > 0:
            raise ValueError("Ankle action second-difference weight must be finite and nonpositive")
        if ankle_action_second_diff_weight and not set(KHAN_ANKLE_JOINTS).issubset(joint_names):
            raise ValueError("Ankle action second-difference penalty requires the four Khan ankle axes")
        cfg = cls(w_foot_pos=0.25, w_foot_ori=0.25) if foot_tracking else cls()
        if set(NECK_JOINT_NAMES).issubset(joint_names):
            cfg.w_neck_pos, cfg.w_neck_vel = 0.5, 0.1
        cfg.w_ankle_action_second_diff = ankle_action_second_diff_weight
        return cfg

    @property
    def max_step_reward(self) -> float:
        return self.dt * (self.w_body_pos + self.w_body_ori + self.w_body_lin_vel + self.w_body_ang_vel + self.w_root_pos + self.w_root_ori + self.w_neck_pos + self.w_neck_vel + self.w_foot_pos + self.w_foot_ori)


def action_second_diff_l2(
    action: torch.Tensor, prev_action: torch.Tensor, prev_prev_action: torch.Tensor,
    joint_ids: Sequence[int], valid: torch.Tensor,
) -> torch.Tensor:
    """Squared second difference of normalized commands with two real predecessors."""
    previous = _select_scalars(prev_action, joint_ids)
    latest_delta = _select_scalars(action, joint_ids) - previous
    previous_delta = previous - _select_scalars(prev_prev_action, joint_ids)
    return torch.where(valid, (latest_delta - previous_delta).square().sum(-1), 0.0)


def ankle_action_second_diff_l2(env: ManagerBasedRlEnv, joint_ids: tuple[int, ...]) -> torch.Tensor:
    actions = env.action_manager
    # The episode counter already includes the command applied on this step.
    return action_second_diff_l2(
        actions.action, actions.prev_action, actions.prev_prev_action, joint_ids,
        env.episode_length_buf >= 3,
    )


def joint_tracking_error_exp(
    actual: torch.Tensor, reference: torch.Tensor, std: float,
) -> torch.Tensor:
    """Unweighted tracking reward, averaging squared error over selected joints."""
    if std <= 0 or actual.shape[-1] == 0:
        raise ValueError("Joint tracking requires positive std and at least one joint")
    return torch.exp(-(actual - reference).square().mean(-1) / std**2)


def motion_neck_position_error_exp(
    env: ManagerBasedRlEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg,
    post_step: bool = False,
) -> torch.Tensor:
    """Track reference neck angles using the resolved entity joint selection."""
    command = env.command_manager.get_term(command_name)
    robot = env.scene[asset_cfg.name]
    return joint_tracking_error_exp(
        robot.data.joint_pos[:, asset_cfg.joint_ids],
        (command.post_step_ref() if post_step else command).joint_pos[:, asset_cfg.joint_ids], std,
    )


def motion_neck_velocity_error_exp(
    env: ManagerBasedRlEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg,
    post_step: bool = False,
) -> torch.Tensor:
    """Track reference neck velocities using the same core as imagined rewards."""
    command = env.command_manager.get_term(command_name)
    robot = env.scene[asset_cfg.name]
    return joint_tracking_error_exp(
        robot.data.joint_vel[:, asset_cfg.joint_ids],
        (command.post_step_ref() if post_step else command).joint_vel[:, asset_cfg.joint_ids], std,
    )


def _mean_foot_kernels(errors: torch.Tensor, std: float) -> torch.Tensor:
    if std <= 0 or errors.shape[-1] != 2:
        raise ValueError("Foot tracking requires two feet and a positive std")
    return torch.exp(-errors / std**2).mean(-1)


def foot_position_tracking_exp(
    actual: torch.Tensor, reference: torch.Tensor, std: float,
) -> torch.Tensor:
    """Two independent foot kernels, averaged after exponentiation.

    Both inputs are world-frame positions after the usual reference xy/yaw
    re-anchoring. Reference height is retained, rather than subtracting each
    pose's own root height. These are clean physical/FK quantities, not actor
    observations or noisy goal tensors.
    """
    if std <= 0 or actual.shape[-2:] != (2, 3) or reference.shape != actual.shape:
        raise ValueError("Foot position tracking requires two matching foot poses and a positive std")
    return _mean_foot_kernels((reference - actual).square().sum(-1), std)


def foot_orientation_tracking_exp(
    actual: torch.Tensor, reference: torch.Tensor, std: float,
) -> torch.Tensor:
    """Mean of the two foot orientation kernels (geodesic angles in radians)."""
    if std <= 0 or actual.shape[-2:] != (2, 4) or reference.shape != actual.shape:
        raise ValueError("Foot orientation tracking requires two matching foot poses and a positive std")
    return _mean_foot_kernels(_sq_quat_err(reference, actual), std)


def foot_body_indices(
    tracked_body_names: Sequence[str], body_names: Sequence[str] = KHAN_FOOT_BODY_NAMES,
) -> tuple[int, int]:
    """Resolve the ordered feet in the tracked-body tensors, not entity body IDs."""
    if len(body_names) != 2 or len(set(body_names)) != 2:
        raise ValueError("Foot tracking requires two distinct foot body names")
    try:
        return tuple(tracked_body_names.index(name) for name in body_names)
    except ValueError as exc:
        raise ValueError("Foot tracking requires both feet in the tracked bodies") from exc


def motion_foot_position_error_exp(
    env: ManagerBasedRlEnv, command_name: str, std: float,
    body_names: Sequence[str] = KHAN_FOOT_BODY_NAMES,
) -> torch.Tensor:
    """Simulator foot position reward with the same re-anchoring as body tracking."""
    command = env.command_manager.get_term(command_name)
    ids = foot_body_indices(command.cfg.body_names, body_names)
    return foot_position_tracking_exp(
        _selected_bodies(command.robot_body_pos_w, ids), _selected_bodies(command.body_pos_relative_w, ids), std,
    )


def motion_foot_orientation_error_exp(
    env: ManagerBasedRlEnv, command_name: str, std: float,
    body_names: Sequence[str] = KHAN_FOOT_BODY_NAMES,
) -> torch.Tensor:
    """Simulator foot orientation reward, independently averaged across the feet."""
    command = env.command_manager.get_term(command_name)
    ids = foot_body_indices(command.cfg.body_names, body_names)
    return foot_orientation_tracking_exp(
        _selected_bodies(command.robot_body_quat_w, ids), _selected_bodies(command.body_quat_relative_w, ids), std,
    )


def reanchor_reference(
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
    ref_anchor_pos_w: torch.Tensor,
    ref_anchor_quat_w: torch.Tensor,
    robot_anchor_pos_w: torch.Tensor,
    robot_anchor_quat_w: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Express the reference bodies in a frame that shares the robot anchor's xy position and yaw.

    Exactly mjlab's ``update_relative_body_poses``: z, roll and pitch stay those of the reference.
    Shapes: bodies (N, B, ·), anchors (N, ·).
    """
    nb = ref_body_pos_w.shape[-2]
    delta_pos = torch.cat([robot_anchor_pos_w[..., :2], ref_anchor_pos_w[..., 2:3]], dim=-1)  # (N,3)
    delta_ori = yaw_quat(quat_mul(robot_anchor_quat_w, quat_inv(ref_anchor_quat_w)))  # (N,4)
    delta_ori_b = delta_ori[..., None, :].expand(*delta_ori.shape[:-1], nb, 4)
    rel_quat = quat_mul(delta_ori_b, ref_body_quat_w)
    rel_pos = delta_pos[..., None, :] + quat_apply(delta_ori_b, ref_body_pos_w - ref_anchor_pos_w[..., None, :])
    return rel_pos, rel_quat


def _sq_quat_err(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Squared geodesic angle between quaternions, smooth at zero (== quat_error_magnitude**2)."""
    v = quat_box_minus(q1, q2)
    return (v * v).sum(-1)


def body_tracking_errors(
    robot_body_pos_w: torch.Tensor, robot_body_quat_w: torch.Tensor,
    robot_body_lin_vel_w: torch.Tensor, robot_body_ang_vel_w: torch.Tensor,
    ref_body_pos_w: torch.Tensor, ref_body_quat_w: torch.Tensor,
    ref_body_lin_vel_w: torch.Tensor, ref_body_ang_vel_w: torch.Tensor, anchor_index: int,
) -> dict[str, torch.Tensor]:
    """Squared tracking errors, retaining each body so foot kernels can be averaged separately."""
    ra_pos = robot_body_pos_w[..., anchor_index, :]
    ra_quat = robot_body_quat_w[..., anchor_index, :]
    ma_pos = ref_body_pos_w[..., anchor_index, :]
    ma_quat = ref_body_quat_w[..., anchor_index, :]
    rel_pos, rel_quat = reanchor_reference(ref_body_pos_w, ref_body_quat_w, ma_pos, ma_quat, ra_pos, ra_quat)

    return {
        "root_pos": (ma_pos - ra_pos).square().sum(-1),
        "root_ori": _sq_quat_err(ma_quat, ra_quat),
        "body_pos": (rel_pos - robot_body_pos_w).square().sum(-1),
        "body_ori": _sq_quat_err(rel_quat, robot_body_quat_w),
        "body_lin": (ref_body_lin_vel_w - robot_body_lin_vel_w).square().sum(-1),
        "body_ang": (ref_body_ang_vel_w - robot_body_ang_vel_w).square().sum(-1),
    }


def post_step_body_tracking_exp(
    env: ManagerBasedRlEnv, command_name: str, std: float, quantity: str,
    body_names: Sequence[str] | None = None, individual_kernels: bool = False,
) -> torch.Tensor:
    cmd = env.command_manager.get_term(command_name)
    errors = cmd.post_step_tracking_errors()[quantity]
    if individual_kernels:
        ids = foot_body_indices(cmd.cfg.body_names, KHAN_FOOT_BODY_NAMES if body_names is None else body_names)
        return _mean_foot_kernels(_select_scalars(errors, ids), std)
    if body_names is not None:
        ids = tuple(cmd.cfg.body_names.index(name) for name in body_names)
        errors = _select_scalars(errors, ids)
    if errors.ndim == 2:
        errors = errors.mean(-1)
    return torch.exp(-errors / std**2)


def tracking_reward_terms(
    *,
    robot_body_pos_w: torch.Tensor,
    robot_body_quat_w: torch.Tensor,
    robot_body_lin_vel_w: torch.Tensor,
    robot_body_ang_vel_w: torch.Tensor,
    ref_body_pos_w: torch.Tensor,
    ref_body_quat_w: torch.Tensor,
    ref_body_lin_vel_w: torch.Tensor,
    ref_body_ang_vel_w: torch.Tensor,
    anchor_index: int,
    action: torch.Tensor,
    prev_action: torch.Tensor,
    joint_pos: torch.Tensor,
    soft_limits: torch.Tensor,  # (29, 2) or (N, 29, 2)
    cfg: TrackingRewardCfg,
    joint_vel: torch.Tensor | None = None,
    ref_joint_pos: torch.Tensor | None = None,
    ref_joint_vel: torch.Tensor | None = None,
    neck_joint_ids: Sequence[int] = (),
    foot_body_ids: Sequence[int] = (),
    ankle_joint_ids: Sequence[int] = (),
    prev_prev_action: torch.Tensor | None = None,
    second_diff_valid: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Per-term weighted, dt-scaled rewards (N,) plus 'total'."""
    errors = body_tracking_errors(
        robot_body_pos_w, robot_body_quat_w, robot_body_lin_vel_w, robot_body_ang_vel_w,
        ref_body_pos_w, ref_body_quat_w, ref_body_lin_vel_w, ref_body_ang_vel_w, anchor_index,
    )

    lo = soft_limits[..., 0]
    hi = soft_limits[..., 1]
    out = (-(joint_pos - lo)).clamp(min=0.0) + (joint_pos - hi).clamp(min=0.0)
    joint_limit = out.sum(-1)
    action_rate = ((action - prev_action) ** 2).sum(-1)

    dt = cfg.dt
    terms = {
        "motion_global_root_pos": dt * cfg.w_root_pos * torch.exp(-errors["root_pos"] / cfg.std_root_pos**2),
        "motion_global_root_ori": dt * cfg.w_root_ori * torch.exp(-errors["root_ori"] / cfg.std_root_ori**2),
        "motion_body_pos": dt * cfg.w_body_pos * torch.exp(-errors["body_pos"].mean(-1) / cfg.std_body_pos**2),
        "motion_body_ori": dt * cfg.w_body_ori * torch.exp(-errors["body_ori"].mean(-1) / cfg.std_body_ori**2),
        "motion_body_lin_vel": dt * cfg.w_body_lin_vel * torch.exp(-errors["body_lin"].mean(-1) / cfg.std_body_lin_vel**2),
        "motion_body_ang_vel": dt * cfg.w_body_ang_vel * torch.exp(-errors["body_ang"].mean(-1) / cfg.std_body_ang_vel**2),
        "action_rate_l2": dt * cfg.w_action_rate * action_rate,
        "joint_limit": dt * cfg.w_joint_limit * joint_limit,
    }
    if cfg.w_neck_pos:
        if not neck_joint_ids or ref_joint_pos is None:
            raise ValueError("Neck position reward requires neck joint IDs and reference positions")
        terms["motion_neck_pos"] = dt * cfg.w_neck_pos * joint_tracking_error_exp(
            _select_scalars(joint_pos, neck_joint_ids), _select_scalars(ref_joint_pos, neck_joint_ids), cfg.std_neck_pos,
        )
    if cfg.w_neck_vel:
        if not neck_joint_ids or joint_vel is None or ref_joint_vel is None:
            raise ValueError("Neck velocity reward requires joint velocities and reference velocities")
        terms["motion_neck_vel"] = dt * cfg.w_neck_vel * joint_tracking_error_exp(
            _select_scalars(joint_vel, neck_joint_ids), _select_scalars(ref_joint_vel, neck_joint_ids), cfg.std_neck_vel,
        )
    if cfg.w_foot_pos or cfg.w_foot_ori:
        if len(foot_body_ids) != 2 or len(set(foot_body_ids)) != 2:
            raise ValueError("Foot tracking rewards require the two tracked foot body IDs")
        if cfg.w_foot_pos:
            foot_errors = _select_scalars(errors["body_pos"], foot_body_ids)
            terms["motion_foot_pos"] = dt * cfg.w_foot_pos * _mean_foot_kernels(foot_errors, cfg.std_foot_pos)
        if cfg.w_foot_ori:
            foot_errors = _select_scalars(errors["body_ori"], foot_body_ids)
            terms["motion_foot_ori"] = dt * cfg.w_foot_ori * _mean_foot_kernels(foot_errors, cfg.std_foot_ori)
    if cfg.w_ankle_action_second_diff:
        if len(ankle_joint_ids) != len(KHAN_ANKLE_JOINTS) or prev_prev_action is None or second_diff_valid is None:
            raise ValueError("Ankle action second-difference penalty requires four ankle IDs and valid action history")
        terms["ankle_action_second_diff_l2"] = dt * cfg.w_ankle_action_second_diff * action_second_diff_l2(
            action, prev_action, prev_prev_action, ankle_joint_ids, second_diff_valid,
        )
    total = terms["motion_global_root_pos"]
    for k, v in terms.items():
        if k != "motion_global_root_pos":
            total = total + v
    terms["total"] = total
    return terms
