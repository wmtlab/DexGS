"""Reverse-trajectory dexterous grasping with a ShadowHand.

The forward task is "reach the object and grasp it".  This package trains the
*reverse* motion: episodes start from a recorded DexGraspNet grasp on the object
and the policy learns to retract the hand away from it.  Executing that policy
backwards gives an approach-and-grasp trajectory.

Typical use::

    import gymnasium as gym
    import src.tasks  # registers "ReverseGrasp-v1"

    env = gym.make("ReverseGrasp-v1", robot_uids="shadowhand",
                   control_mode="pd_joint_delta_root_vel", obs_mode="state_dict")

The public names are resolved lazily (PEP 562) so that importing the package does
not pull in ``torch`` / ``mani_skill``; see ``scripts/train.py`` for why
that matters.
"""

__version__ = "0.1.0"

__all__ = ["ReverseGraspEnv", "__version__"]


def __getattr__(name: str):
    """Resolve public names on first access (PEP 562)."""
    if name == "ReverseGraspEnv":
        from .tasks.reverse_grasp import ReverseGraspEnv

        return ReverseGraspEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
