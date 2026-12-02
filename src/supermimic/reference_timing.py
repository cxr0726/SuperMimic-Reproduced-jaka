"""Reference-frame convention shared by collection, learning and evaluation."""

from typing import Literal

from supermimic.robots.registry import RobotName

ReferenceTiming = Literal["legacy", "post_step"]


def resolve_reference_timing(robot: RobotName, requested: ReferenceTiming | None = None) -> ReferenceTiming:
    if requested is None:
        return "post_step" if robot == "khan_mini" else "legacy"
    if requested not in ("legacy", "post_step"):
        raise ValueError(f"Unknown reference timing {requested!r}")
    return requested


def checkpoint_reference_timing(config: dict) -> ReferenceTiming:
    """Checkpoints predating this field score against the source frame."""
    saved = config.get("env", {}).get("reference_timing")
    return resolve_reference_timing(config.get("robot", "g1"), "legacy" if saved is None else saved)
