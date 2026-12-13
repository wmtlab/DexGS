"""The 24-DoF ShadowHand with a free-floating palm.

Two things make this robot different from the stock ManiSkill ShadowHand:

* ``fix_root_link = False``, so the palm is a free body that the environment can
  translate and rotate.  ``pd_joint_root_vel`` pairs the finger position drive
  with :class:`~src.robots.pd_root_vel.PDRootVelController`.
* Contact forces are queried per link pair and per object, because the reward
  penalises self-collision and pushing on the object separately.
"""

import math
from functools import cached_property
from itertools import combinations
from pathlib import Path
import os
from typing import Dict, List, NotRequired, Tuple, TypedDict

import numpy as np
import sapien
import torch
import transforms3d as t3d
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import PDJointPosControllerConfig, deepcopy_dict
from mani_skill.agents.registration import register_agent
from mani_skill.utils import sapien_utils
from mani_skill.utils.structs import Articulation
from mani_skill.utils.structs.actor import Actor

from ..utils.transform import transform_points, transform_vectors
from .config import hand_config, hand_groups, hand_joints_name, robot_dof_params, useful_hand_link_names
from .pd_root_vel import PDRootVelControllerConfig

_assets_dir = Path(os.environ.get("SHADOWHAND_ASSETS_DIR", Path(__file__).resolve().parents[3] / "assets" / "shadowhand"))

hand_disable_collision_groups = {k: v + useful_hand_link_names["no_vol"] for k, v in hand_groups.items()}
"""Self-collision groups, each extended with the links that carry no collision volume."""


def _find_max_collision_bit_idx(robot: Articulation) -> int:
    """Return one past the highest collision-group bit index currently in use."""
    bit_indices = []
    for link in robot.links:
        if len(link._bodies) == 0:
            continue
        collision_shapes = link._bodies[0].collision_shapes
        if len(collision_shapes) == 0:
            continue
        bit_indices.append(collision_shapes[0].collision_groups[2])
    max_n = max(bit_indices)
    return 0 if max_n == 0 else math.floor(math.log2(max_n)) + 1


class PointsDict(TypedDict):
    """Predefined surface points on the hand, in world coordinates."""

    positions: NotRequired[torch.Tensor]
    normals: NotRequired[torch.Tensor]


class PredefinedPoints:
    """A fixed set of surface points per hand link, re-posed every step.

    ``finger_data_1.pth`` stores, in each link's local frame, one point and one
    normal per link (17 links).  Because the point count is tiny the reward can
    afford to re-transform them on every step instead of sampling the meshes.

    Args:
        agent: the owning :class:`ShadowHand`.
        data_path: path to ``finger_data_1.pth``.
    """

    def __init__(self, agent: "ShadowHand", data_path: str):
        self.agent = agent
        self.data_path = data_path
        self.init_points_dict: Dict[str, Dict[str, torch.Tensor]] = torch.load(self.data_path, weights_only=True)
        init_positions = torch.stack(list(self.init_points_dict["positions"].values()), dim=0).to(agent.device, torch.float32)
        init_normals = torch.stack(list(self.init_points_dict["normals"].values()), dim=0).to(agent.device, torch.float32)
        self.init_positions = init_positions.expand(agent.scene.num_envs, *init_positions.shape)
        self.init_normals = init_normals.expand(agent.scene.num_envs, *init_normals.shape)

        # Not every robot link has predefined points; keep the ordering for lookups.
        self.needed_links_name = list(self.init_points_dict["positions"].keys())
        self.needed_links = sapien_utils.get_objs_by_names(agent.robot.get_links(), self.needed_links_name)

    def get_updated_status(self, positions: bool = True, normals: bool = True) -> PointsDict:
        """Return the points and normals transformed into the world frame."""
        transform_matrix = self.get_transform_matrix()
        res = PointsDict()
        if positions:
            res["positions"] = transform_points(transform_matrix, self.init_positions)
        if normals:
            res["normals"] = transform_vectors(transform_matrix[..., :3, :3], self.init_normals)
        return res

    def get_transform_matrix(self) -> torch.Tensor:
        """Per-link ``(num_envs, num_links, 4, 4)`` link-to-world transform."""
        matrix = [link.pose.to_transformation_matrix() for link in self.needed_links]
        return torch.stack(matrix, dim=1)

    @cached_property
    def palm_idx(self) -> int:
        """Index of ``rh_palm`` inside :attr:`needed_links_name`."""
        return self.needed_links_name.index("rh_palm")


@register_agent()
class ShadowHand(BaseAgent):
    """24-DoF ShadowHand whose palm is free to move.

    Supports absolute (``pd_joint_root_vel``) and delta
    (``pd_joint_delta_root_vel``, default) finger targets paired with a
    six-channel floating palm velocity controller.
    """

    uid = "shadowhand"
    """Agent UID registered with ManiSkill."""

    fix_root_link = False
    """Keep the palm free so the root controllers have something to drive."""

    normalize_qpos = True
    """Report ``qpos`` normalised to ``[0, 1]`` against the joint limits."""

    disable_self_collisions = False
    """Self-collision stays on; specific link pairs are masked out by group instead."""

    set_armature = True
    """Write the per-joint rotor inertia into the physics articulation."""

    set_max_velocity = True
    """Write the per-joint maximum velocity into the physics articulation."""

    urdf_path = str(_assets_dir / "shadowhand.urdf")
    """URDF of the hand, with auto-generated inertials."""

    predefpoints_path = str(_assets_dir / "finger_data_1.pth")
    """Surface points used by the reward function."""

    urdf_config = hand_config
    """Contact materials and patch radii."""

    keyframes = dict(
        open=Keyframe(qpos=np.array([0.0] * 24), pose=sapien.Pose()),
        float=Keyframe(qpos=np.array([0.0] * 24), pose=sapien.Pose(p=[0, 0, 0.2], q=t3d.euler.euler2quat(np.pi / 2, 0, 0))),
    )
    """Named poses: fully open, and open while floating."""

    active_joints_name = hand_joints_name
    """Names of the 24 actuated joints."""

    root_linear_vel_limit = 0.25
    """Maximum root linear velocity per axis (m/s)."""

    root_angular_vel_limit = 0.5
    """Maximum root angular velocity per axis (rad/s)."""

    joint_delta_pos_limit = 0.1
    """Maximum per-step joint position delta (rad) in ``pd_joint_delta_root_vel``."""

    def _after_loading_articulation(self):
        """Apply armature/velocity limits and set up the self-collision mask."""
        for joint in self.robot.active_joints:
            j_name = joint.name
            armature = robot_dof_params[j_name]["armature"]
            max_velocity = robot_dof_params[j_name]["velocity"]
            for j_o in joint._objs:
                if self.set_armature:
                    j_o.set_armature([armature])
                if self.set_max_velocity:
                    j_o.set_max_velocity(max_velocity)

        if not self.disable_self_collisions:
            # Clear every collision-group bit, then give each disabled group its
            # own bit. SAPIEN keeps at most 32 bits per shape.
            for link in self.robot.links_map.values():
                for body in link._bodies:
                    for cs in body.get_collision_shapes():
                        cs.set_collision_groups([1, 1, 0, 0])
            cur_max_bit_idx = _find_max_collision_bit_idx(self.robot)
            for i, key in enumerate(hand_disable_collision_groups.keys()):
                bit_idx = cur_max_bit_idx + 1 + i
                assert bit_idx < 32, "Collision group bit index exceeds 32."
                for link_name in hand_disable_collision_groups[key]:
                    self.robot.links_map[link_name].set_collision_group_bit(group=2, bit_idx=bit_idx, bit=1)

    def _after_init(self):
        """Cache joint limits, link handles and the predefined surface points."""
        joint_limits = self.robot.get_qlimits()[0]
        self.joint_limits_low = joint_limits[..., 0]
        self.joint_limits_high = joint_limits[..., 1]
        self.palm_link = sapien_utils.get_obj_by_name(self.robot.get_links(), "rh_palm")
        self.contact_force_queries: Dict[Actor, object] = dict()
        self.predefpoints = PredefinedPoints(self, self.predefpoints_path)
        self.input_action = torch.zeros(self.action_space.shape, device=self.device)
        if self.input_action.ndim == 1:
            self.input_action = self.input_action.unsqueeze(0)

    @property
    def _controller_configs(self):
        """Finger position (absolute or delta) drive paired with root velocity."""
        def get_property(name):
            return [robot_dof_params[joint_name][name] for joint_name in self.active_joints_name]

        self.stiffness = np.array(get_property("stiffness"))
        self.damping = np.array(get_property("damping"))
        self.force_limit = np.array(get_property("effort"))
        self.friction = np.array(get_property("friction"))

        pd_joint_pos = PDJointPosControllerConfig(
            self.active_joints_name,
            lower=None,
            upper=None,
            stiffness=self.stiffness,
            damping=self.damping,
            friction=self.friction,
            force_limit=self.force_limit,
            normalize_action=True,
        )

        pd_joint_delta_pos = PDJointPosControllerConfig(
            self.active_joints_name,
            lower=-self.joint_delta_pos_limit,
            upper=self.joint_delta_pos_limit,
            stiffness=self.stiffness,
            damping=self.damping,
            friction=self.friction,
            force_limit=self.force_limit,
            use_delta=True,
            normalize_action=True,
        )

        # Root linear velocity in [-0.25, 0.25] m/s, angular in [-0.5, 0.5] rad/s.
        root_vel = PDRootVelControllerConfig(
            [None],
            -self.root_linear_vel_limit,
            self.root_linear_vel_limit,
            -self.root_angular_vel_limit,
            self.root_angular_vel_limit,
            use_delta=False,
            normalize_action=True,
        )

        return deepcopy_dict(
            dict(
                pd_joint_delta_root_vel=dict(root_vel=root_vel, joint=pd_joint_delta_pos),
                pd_joint_root_vel=dict(root_vel=root_vel, joint=pd_joint_pos),
            )
        )

    @cached_property
    def controller_joint_indices(self):
        """Map robot joint order onto controller joint order.

        The controller sorts joints by its own list, so ``action`` arrives in that
        order while the simulator expects robot order.  ``robot.joints[indices]``
        is the controller ordering.
        """
        indices_length = len(self.controller.active_joint_indices)
        return [i.item() if i >= 0 else i.item() + indices_length for i in self.controller.active_joint_indices]

    @property
    def controller_joints(self):
        """Names of the joints the active controller drives."""
        return self.controller.joints

    @cached_property
    def pair_links_name(self):
        """All link pairs whose contact is *not* masked out."""
        disable_pair_links_name = set()
        for group in hand_disable_collision_groups.values():
            group_add_no_vol = group + useful_hand_link_names["no_vol"]
            [disable_pair_links_name.add(frozenset([link1, link2])) for link1, link2 in combinations(group_add_no_vol, 2)]
        all_pairs = {frozenset([link1, link2]) for link1, link2 in combinations(self.robot_link_names, 2)} - disable_pair_links_name
        return [tuple(pair) for pair in all_pairs]

    @cached_property
    def need_force_links_name(self):
        """Links that carry a collision volume, in robot order."""
        return [link for link in self.robot_link_names if link not in useful_hand_link_names["no_vol"]]

    def set_action(self, action: torch.Tensor, use_controller_indices: bool = True) -> None:
        """Set the action, converting from robot joint order to controller order."""
        if use_controller_indices:
            action = action[..., self.controller_joint_indices]
        self.input_action = action.clone()
        super().set_action(action)

    def get_proprioception(self):
        """``qpos``/``qvel``/``qf`` plus the last action, rescaled as the policy saw them."""
        obs = super().get_proprioception()
        obs["qvel"] *= 0.2
        obs["qf"] = self.robot.get_qf() * 10.0
        obs["input_action"] = self.input_action
        if self.normalize_qpos:
            obs["qpos"] = (obs["qpos"] - self.joint_limits_low) / (self.joint_limits_high - self.joint_limits_low)
        return obs

    @property
    def predefiend_points(self) -> PointsDict:
        """Surface points and normals of the hand, in world coordinates.

        Returns:
            ``positions`` and ``normals``, both ``(num_envs, num_links, 1, 3)``.
        """
        return self.predefpoints.get_updated_status(positions=True, normals=True)

    def compute_contact_force_link_pairs(self) -> torch.Tensor:
        """Contact force between every non-masked link pair.

        Returns:
            ``(num_envs, num_pairs, 3)`` forces.
        """
        if self.scene.gpu_sim_enabled:
            return self._compute_contact_force_link_pairs_gpu()
        return self._compute_contact_force_link_pairs_cpu()

    def compute_contact_force_by_query(self, query: Actor) -> torch.Tensor:
        """Contact force each hand link exerts on ``query``.

        Args:
            query: the actor to measure against, normally the grasped object.

        Returns:
            ``(num_envs, num_links, 3)`` forces, directed from ``query`` to link.
        """
        if self.scene.gpu_sim_enabled:
            return self._compute_contact_force_by_query_gpu(query)
        return self._compute_contact_force_by_query_cpu(query)

    def _build_pair_body_index(self) -> Dict[Tuple, int]:
        """Enumerate the ``(body_a, body_b)`` pairs the pair query expects."""
        links_map = self.robot.links_map
        cal_first_links, cal_second_links = [], []
        for link_pair in self.pair_links_name:
            cal_first_links.extend(links_map[link_pair[0]]._bodies)
            cal_second_links.extend(links_map[link_pair[1]]._bodies)
        return {pair: i for i, pair in enumerate(zip(cal_first_links, cal_second_links, strict=True))}

    def _compute_contact_force_link_pairs_cpu(self) -> torch.Tensor:
        if getattr(self, "query_link_pairs", None) is None:
            self.query_link_pairs = self._build_pair_body_index()

        system_contacts = self.scene.get_contacts()
        contact_impulses = np.zeros((len(self.query_link_pairs), 3), dtype=np.float32)
        for contact in system_contacts:
            contact_body_pair = tuple(contact.bodies)
            if contact_body_pair in self.query_link_pairs:
                contact_impulses[self.query_link_pairs[contact_body_pair]] = np.sum([point.impulse for point in contact.points], axis=0)

        contact_force = torch.from_numpy(contact_impulses) / self.scene.px.timestep
        return contact_force.unsqueeze(0)

    def _compute_contact_force_link_pairs_gpu(self) -> torch.Tensor:
        if getattr(self, "query_link_pairs", None) is None:
            self.query_link_pairs = self.scene.px.gpu_create_contact_pair_impulse_query(list(self._build_pair_body_index()))

        self.scene.px.gpu_query_contact_pair_impulses(self.query_link_pairs)
        contact_impulses = self.query_link_pairs.cuda_impulses.torch().clone().reshape(len(self.pair_links_name), -1, 3)
        contact_force = contact_impulses / self.scene.px.timestep
        return contact_force.permute(1, 0, 2).contiguous()

    def _force_link_bodies(self) -> List:
        """Flatten the per-link body lists in :attr:`need_force_links_name` order."""
        links_map = self.robot.links_map
        bodies = []
        for name in self.need_force_links_name:
            bodies.extend(links_map[name]._bodies)
        return bodies

    def _compute_contact_force_by_query_cpu(self, query: Actor) -> torch.Tensor:
        query_body = query._bodies[0]

        if query not in self.contact_force_queries:
            self.contact_force_queries[query] = {body: i for i, body in enumerate(self._force_link_bodies())}

        query_links = self.contact_force_queries[query]
        system_contacts = self.scene.get_contacts()
        contact_impulses = np.zeros((len(query_links), 3), dtype=np.float32)
        for contact in system_contacts:
            c_body_first, c_body_second = contact.bodies
            # Same sign convention as the GPU query: the force the second body
            # applies to the first.
            if (query_body == c_body_second) and (c_body_first in query_links):
                contact_impulses[query_links[c_body_first]] = np.sum([point.impulse for point in contact.points], axis=0)
            elif (query_body == c_body_first) and (c_body_second in query_links):
                contact_impulses[query_links[c_body_second]] = -np.sum([point.impulse for point in contact.points], axis=0)

        contact_force = torch.from_numpy(contact_impulses) / self.scene.px.timestep
        return contact_force.unsqueeze(0)

    def _compute_contact_force_by_query_gpu(self, query: Actor) -> torch.Tensor:
        if query not in self.contact_force_queries:
            query_pairs = [(body, query._bodies[0]) for body in self._force_link_bodies()]
            self.contact_force_queries[query] = self.scene.px.gpu_create_contact_pair_impulse_query(query_pairs)

        impulse_query = self.contact_force_queries[query]
        self.scene.px.gpu_query_contact_pair_impulses(impulse_query)
        contact_impulses = impulse_query.cuda_impulses.torch().clone().reshape(len(self.need_force_links_name), -1, 3)
        contact_forces = contact_impulses / self.scene.px.timestep
        return contact_forces.permute(1, 0, 2).contiguous()

    def is_static(self, vel_threshold: float = 0.5, qvel_threshold: float = 0.2) -> torch.Tensor:
        """Whether the hand is holding still, per env.

        Both the root velocity and every joint velocity must be under their
        threshold.
        """
        linear_vel = self.robot.get_root_linear_velocity()
        angular_vel = self.robot.get_root_angular_velocity()
        vel = torch.cat([linear_vel, angular_vel], dim=-1)
        qvel = self.robot.get_qvel()
        return (torch.max(torch.abs(vel), 1).values <= vel_threshold) & (torch.max(torch.abs(qvel), 1).values <= qvel_threshold)
