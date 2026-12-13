"""Velocity controller for the floating root of the ShadowHand.

The robot is loaded with ``fix_root_link = False`` so the palm is a free body.
``PDRootVelController`` turns the last six entries of the action vector into a
root linear and angular velocity to drive the hand away from the object.
"""

from dataclasses import dataclass
from typing import Sequence, Union

import numpy as np
import torch
from gymnasium import spaces

from mani_skill.agents.controllers.base_controller import BaseController, ControllerConfig
from mani_skill.utils.structs.types import Array, DriveMode


class PDRootVelController(BaseController):
    """Write root linear/angular velocity straight into the articulation.

    Unlike the joint controllers this one sets no drive targets; it calls
    ``set_root_linear_velocity`` / ``set_root_angular_velocity`` and lets the
    solver integrate them. ``sets_target_qpos`` and ``sets_target_qvel`` stay
    ``False`` so ``BaseAgent`` does not try to treat it as a joint controller.
    """

    joints = ["root_linear_x", "root_linear_y", "root_linear_z", "root_angular_x", "root_angular_y", "root_angular_z"]
    """Pseudo joint names; the root is not an actuated joint, so these are only labels."""

    config: "PDRootVelControllerConfig"

    sets_target_qpos = False
    """The controller does not write joint position targets."""
    sets_target_qvel = False
    """The controller does not write joint velocity targets."""

    _target_root_linear_vel = None
    _target_root_angular_vel = None

    def _get_root_limits(self):
        """Return the ``(6, 2)`` lower/upper velocity bounds, in action order."""
        root_linear_vel_limit = np.zeros((3, 2))
        root_linear_vel_limit[:, 0] = -1.0
        root_linear_vel_limit[:, 1] = 1.0
        root_angular_vel_limit = root_linear_vel_limit.copy()

        if self.config.root_linear_vel_lower is not None:
            root_linear_vel_limit[:, 0] = self.config.root_linear_vel_lower
        if self.config.root_linear_vel_upper is not None:
            root_linear_vel_limit[:, 1] = self.config.root_linear_vel_upper
        if self.config.root_angular_vel_lower is not None:
            root_angular_vel_limit[:, 0] = self.config.root_angular_vel_lower
        if self.config.root_angular_vel_upper is not None:
            root_angular_vel_limit[:, 1] = self.config.root_angular_vel_upper

        return np.concatenate([root_linear_vel_limit, root_angular_vel_limit], axis=0)

    def _initialize_joints(self):
        """Control the six trailing (free-root) joints of the articulation."""
        self.active_joint_indices = torch.tensor([-6, -5, -4, -3, -2, -1]).to(self.device)

    def _initialize_action_space(self):
        root_limits = self._get_root_limits()
        low, high = root_limits[:, 0], root_limits[:, 1]
        self.single_action_space = spaces.Box(low, high, dtype=np.float32)

    def set_drive_property(self):
        """No PD drive to configure; the velocity is set directly."""
        pass

    def reset(self):
        """Seed the cached target velocity from the current state of each env."""
        super().reset()
        self._step = 0

        if self._target_root_linear_vel is None:
            self._target_root_linear_vel = self.root_linear_vel.clone()
        else:
            self._target_root_linear_vel[self.scene._reset_mask] = self.root_linear_vel[self.scene._reset_mask].clone()
        if self._target_root_angular_vel is None:
            self._target_root_angular_vel = self.root_angular_vel.clone()
        else:
            self._target_root_angular_vel[self.scene._reset_mask] = self.root_angular_vel[self.scene._reset_mask].clone()

    def set_drive_targets(self, target_root_linear_vel, target_root_angular_vel):
        """Push the target velocity into PhysX and apply it immediately.

        ``_reset_mask`` is forced to all-``True`` because SAPIEN only uploads the
        root state of the bodies flagged for reset; without this the write is
        dropped outside of a reset step.
        """
        pre_reset_mask = self.scene._reset_mask.clone()
        self.scene._reset_mask[:] = True
        self.articulation.set_root_linear_velocity(target_root_linear_vel)
        self.articulation.set_root_angular_velocity(target_root_angular_vel)
        if self.scene.gpu_sim_enabled:
            self.scene.px.gpu_apply_articulation_root_velocity()
            self.scene.px.gpu_apply_articulation_root_pose()
        self.scene._reset_mask = pre_reset_mask

    def set_action(self, action: Array):
        """Interpret ``action[:, :3]`` as linear and ``action[:, 3:6]`` as angular velocity."""
        action = self._preprocess_action(action)
        root_linear_vel = action[:, :3]
        root_angular_vel = action[:, 3:6]
        self._step = 0
        start_root_linear_vel = self.root_linear_vel
        start_root_angular_vel = self.root_angular_vel
        if self.config.use_delta:
            if self.config.use_target:
                self._target_root_linear_vel = self._target_root_linear_vel + root_linear_vel
                self._target_root_angular_vel = self._target_root_angular_vel + root_angular_vel
            else:
                self._target_root_linear_vel = start_root_linear_vel + root_linear_vel
                self._target_root_angular_vel = start_root_angular_vel + root_angular_vel
        else:
            # Clone so that the in-place updates in ``reset`` stay valid.
            self._target_root_linear_vel = torch.broadcast_to(root_linear_vel, start_root_linear_vel.shape).clone()
            self._target_root_angular_vel = torch.broadcast_to(root_angular_vel, start_root_angular_vel.shape).clone()

        self.set_drive_targets(self._target_root_linear_vel, self._target_root_angular_vel)

    def before_simulation_step(self):
        self._step += 1

    def get_state(self) -> dict:
        if self.config.use_target:
            return {"target_root_linear_vel": self._target_root_linear_vel, "target_root_angular_vel": self._target_root_angular_vel}
        return {}

    def set_state(self, state: dict):
        if self.config.use_target:
            self._target_root_linear_vel = state["target_root_linear_vel"]
            self._target_root_angular_vel = state["target_root_angular_vel"]

    @property
    def root_linear_vel(self):
        return self.articulation.get_root_linear_velocity()

    @property
    def root_angular_vel(self):
        return self.articulation.get_root_angular_velocity()


@dataclass
class PDRootVelControllerConfig(ControllerConfig):
    """Bounds for the six root velocity channels, plus the usual action flags."""

    root_linear_vel_lower: Union[None, float, Sequence[float]]
    """Lower bound of the root linear velocity, per axis or broadcast."""
    root_linear_vel_upper: Union[None, float, Sequence[float]]
    """Upper bound of the root linear velocity, per axis or broadcast."""
    root_angular_vel_lower: Union[None, float, Sequence[float]]
    """Lower bound of the root angular velocity, per axis or broadcast."""
    root_angular_vel_upper: Union[None, float, Sequence[float]]
    """Upper bound of the root angular velocity, per axis or broadcast."""
    use_delta: bool = False
    """Treat the action as an increment on the current velocity."""
    use_target: bool = False
    """Accumulate the increment on the cached target instead of the current velocity."""
    interpolate: bool = False
    """Unused; kept so the config mirrors the joint controllers."""
    normalize_action: bool = True
    """Scale the action from ``[-1, 1]`` onto the configured bounds."""
    drive_mode: Union[Sequence[DriveMode], DriveMode] = "force"
    """Unused; the root is velocity-driven."""
    controller_cls = PDRootVelController
