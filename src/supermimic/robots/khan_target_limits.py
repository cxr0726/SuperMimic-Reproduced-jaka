"""Khan SuperZmq absolute PD target bounds, in joint radians.

The SDK reads joint_names/down_limit/up_limit from real/config/KpiConfig.yaml
and replaces the four ankle slots with pitch_roll_*_limit for angle_map=0.
This training profile widens those four virtual PR targets to ±2 radians.
The SDK's deployment order differs from the actor's joint order.
"""

from collections.abc import Sequence

_BILATERAL_LIMITS = {
    "hip_pitch_joint": (-1.92, 1.22),
    "hip_roll_joint": (-0.52, 2.35),
    "hip_yaw_joint": (-2.00, 3.57),
    "knee_joint": (-0.35, 2.26),
    "ankle_pitch_joint": (-2.0, 2.0),
    "ankle_roll_joint": (-2.0, 2.0),
    "shoulder_pitch_joint": (-1.57, 1.57),
    "shoulder_roll_joint": (-1.91, 1.91),
    "shoulder_yaw_joint": (-1.57, 1.57),
    "elbow_joint": (-0.87, 2.26),
    "wrist_roll_joint": (-1.57, 1.57),
    "wrist_yaw_joint": (0.00, 1.57),
}
_LIMITS = {
    f"{side}_{name}": bounds
    for side in ("Left", "Right")
    for name, bounds in _BILATERAL_LIMITS.items()
}
_LIMITS.update({
    "waist_yaw_joint": (-2.00, 3.57),
    "Neck_yaw_joint": (-1.57, 1.57),
    "Neck_pitch_joint": (-0.61, 0.61),
})


def sdk_target_bounds(joint_names: Sequence[str]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Return the lower and upper bounds in the caller's 27-joint order."""
    if len(joint_names) != len(_LIMITS) or set(joint_names) != _LIMITS.keys():
        raise ValueError("SDK target bounds require all 27 named Khan joints exactly once")
    return tuple(_LIMITS[n][0] for n in joint_names), tuple(_LIMITS[n][1] for n in joint_names)
