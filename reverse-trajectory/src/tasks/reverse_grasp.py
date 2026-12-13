"""Reverse-trajectory dexterous grasping with a ShadowHand.

The forward task is "reach the object and grasp it".  This environment trains the
*reverse* of that motion: every episode **starts from a DexGraspNet grasp pose on
the object** and the policy is rewarded for retracting the hand away from it,
opening the fingers and coming to rest.  Running a learned policy backwards then
yields an approach-and-grasp trajectory.

Reward terms (all weighted, see :meth:`ReverseGraspEnv.compute_dense_reward`):

===============  ==========================================================
``exceed``       penalty for driving a joint outside its limits
``away``         mean distance from the hand surface to the object, capped
``direction``    alignment of the palm normal with the palm-to-object vector
``goal``         distance to a goal point sampled on a sphere around the object
``open``         reward for opening the fingers
``force``        penalty for pressing on the object
``collision``    penalty for self-collision
``action``       penalty for large joint velocities
``static``       reward for holding still once the goal is reached
===============  ==========================================================

An episode ends on success (goal reached and held for 10 steps), on failure
(excess force, self-collision or runaway joint velocity) or at the time limit.
"""

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import sapien
import torch
import torch.nn.functional as F
import trimesh
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.geometry import trimesh_utils
from mani_skill.utils.geometry.rotation_conversions import matrix_to_quaternion
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import DefaultMaterialsConfig, GPUMemoryConfig, SceneConfig, SimConfig

from ..robots import ShadowHand
from ..utils.transform import chamfer_direction_distance, compute_angles, transform_points

_PKG_ROOT = Path(__file__).parent.parent
_DATA_ROOT = _PKG_ROOT.parent / "demo"
DEFAULT_DATA_PATH = _DATA_ROOT / "dexgraspnet_shadow_demo.pt"
DEFAULT_OBJ_DIR = _DATA_ROOT / "meshdata"

TRANS_IDX = [0, 1, 2, 6, 10, 14, 19, 3, 7, 11, 15, 20, 4, 8, 12, 16, 21, 5, 9, 13, 17, 22, 18, 23]
"""Permutation from DexGraspNet joint order to the ShadowHand URDF joint order."""

NUM_SURFACE_POINTS = 10_000
"""Surface points sampled per object mesh when the scene is built."""

NUM_REWARD_POINTS = 256
"""Subset of surface points used by the reward each episode."""


def rotation_6d_to_matrix(poses: torch.Tensor) -> torch.Tensor:
    """Convert a 6D rotation representation to a ``3x3`` matrix.

    Args:
        poses: ``(..., 6)`` holding two unnormalised basis vectors.

    Returns:
        ``(..., 3, 3)`` rotation matrices.
    """
    x_raw = poses[..., 0:3]
    y_raw = poses[..., 3:6]

    x = F.normalize(x_raw, dim=-1)
    y = F.normalize(y_raw, dim=-1)
    middle = F.normalize(x + y, dim=-1)
    orthmid = F.normalize(x - y, dim=-1)
    x = F.normalize(middle + orthmid, dim=-1)
    y = F.normalize(middle - orthmid, dim=-1)
    z = F.normalize(torch.linalg.cross(x, y), dim=-1)
    return torch.stack((x, y, z), dim=-1)


def qpos_to_metadata(qpos: torch.Tensor):
    """Split a DexGraspNet grasp vector into translation, quaternion and joint angles.

    Args:
        qpos: ``(..., 33)`` — 3 translation, 6 rotation, 24 joint angles.

    Returns:
        ``(transl, quat, joint_angles)`` with shapes ``(..., 3)``, ``(..., 4)``
        and ``(..., 24)``; the quaternion has the real part first.
    """
    transl = qpos[..., :3]
    root_rot_6d = qpos[..., 3:9]
    joint_angles = qpos[..., 9:][..., TRANS_IDX]
    root_rot_mat = rotation_6d_to_matrix(root_rot_6d)
    quat = matrix_to_quaternion(root_rot_mat)
    return transl, quat, joint_angles


@register_env("ReverseGrasp-v1", max_episode_steps=200)
class ReverseGraspEnv(BaseEnv):
    """Train a policy that moves the hand *away* from a grasp it starts in.

    Args:
        data_path: ``.pt`` file mapping object code to ``{"qpos", "scale"}``.
        obj_dir: directory holding ``<object_code>/coacd/decomposed.obj``.
        num_envs: number of parallel environments.
    """

    SUPPORTED_ROBOTS = ["shadowhand"]
    agent: Union[ShadowHand]

    def __init__(
        self,
        *args,
        robot_uids="shadowhand",
        data_path: Optional[str] = None,
        obj_dir: Optional[str] = None,
        grasp_data: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
        **kwargs,
    ):
        self.obj_dir = Path(obj_dir) if obj_dir is not None else DEFAULT_OBJ_DIR
        if not self.obj_dir.exists():
            raise FileNotFoundError(f"Object mesh directory not found: {self.obj_dir}. Pass `obj_dir=<path>` to gym.make().")

        if grasp_data is not None:
            self.grasp_data = grasp_data
        else:
            data_path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
            if not data_path.exists():
                raise FileNotFoundError(f"Grasp data not found: {data_path}. Pass `data_path=<path to .pt>` to gym.make().")
            self.grasp_data: Dict[str, Dict[str, torch.Tensor]] = torch.load(data_path, weights_only=False)
        self.obj_codes = list(self.grasp_data.keys())

        super().__init__(*args, robot_uids=robot_uids, **kwargs)

        if self.obs_mode == "state_dict":
            self._init_raw_obs_dict = deepcopy(self._init_raw_obs)
            self.update_obs_space(common.flatten_state_dict(self._init_raw_obs, use_torch=True, device="cpu"))

    def get_obs(self, info, unflattened: bool = False) -> Dict[str, torch.Tensor]:
        """Flatten ``{group: {key: tensor}}`` into ``{"group/key": tensor}``."""
        obs = super().get_obs(info, unflattened)
        if self.obs_mode != "state_dict":
            return obs
        obs_merged = dict()
        for group_key, sub_dict in obs.items():
            for key, tensor in sub_dict.items():
                obs_merged[f"{group_key}/{key}"] = tensor.clone()
        return obs_merged

    @property
    def max_episode_steps(self):
        # ``self.spec`` is None during __init__ and populated afterwards.
        return self.spec.max_episode_steps if self.spec else 1

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[0.3, 0, 0.6], target=[-0.1, 0, 0.1])
        return [CameraConfig("base_camera", pose, 128, 128, np.pi / 2, 0.01, 100)]

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[0, 0, 0]))

    def _select_env_grasps(self) -> List[tuple[str, float, torch.Tensor]]:
        """Choose ``(object_code, scale, grasp_qpos)`` for every parallel env.

        Subclasses (e.g. deterministic rollout collection) can override only
        this hook instead of duplicating ``_load_scene``.
        """
        selected_codes = np.random.choice(self.obj_codes, size=(self.num_envs,)).tolist()
        selected: List[tuple[str, float, torch.Tensor]] = []
        for code in selected_codes:
            grasp_data = self.grasp_data[code]
            grasp_scale = grasp_data["scale"]
            unique_scales = torch.unique(grasp_scale)
            scale = float(np.random.choice(unique_scales))
            grasp_qpos = grasp_data["qpos"][grasp_scale == scale]
            selected.append((code, scale, grasp_qpos))
        return selected

    def _load_scene(self, options: dict):
        """Pick one object per env, build it and sample its surface points."""
        selections = self._select_env_grasps()
        self.select_codes = []
        self.select_robot_poses = []
        self.select_grasp_qpos = []
        self.grasp_count = []
        _objs: List[Actor] = []
        self.obj_surface_points = torch.empty((self.num_envs, NUM_SURFACE_POINTS, 3), device="cpu")
        unit_surface_cache: Dict[str, torch.Tensor] = {}

        for i, (code, scale, grasp_qpos) in enumerate(selections):
            transl, quat, joint_angles = qpos_to_metadata(grasp_qpos)
            self.select_codes.append(code)
            self.select_robot_poses.append(torch.cat([transl, quat], dim=-1))
            self.select_grasp_qpos.append(joint_angles)
            self.grasp_count.append(grasp_qpos.shape[0])

            code_file = str(self.obj_dir / code / "coacd" / "decomposed.obj")
            builder = self.scene.create_actor_builder()
            if self.scene.can_render():
                builder.add_visual_from_file(code_file, scale=[scale, scale, scale])
            builder.add_multiple_convex_collisions_from_file(code_file, scale=[scale, scale, scale])
            builder.initial_pose = sapien.Pose(p=[0, 0, 0], q=[1, 0, 0, 0])
            builder.set_scene_idxs([i])
            _objs.append(builder.build_kinematic(name=f"dgn-{code}-{i}"))
            self.remove_from_state_dict_registry(_objs[-1])

            unit_pts = unit_surface_cache.get(code)
            if unit_pts is None:
                if self.scene.can_render():
                    obj_tm = trimesh_utils.get_actor_visual_mesh(_objs[-1]._objs[0])
                    unit_pts = common.to_tensor(obj_tm.sample(NUM_SURFACE_POINTS), device="cpu") / float(scale)
                else:
                    obj_tm = trimesh.load(code_file, force="mesh")
                    unit_pts = common.to_tensor(obj_tm.sample(NUM_SURFACE_POINTS), device="cpu")
                unit_surface_cache[code] = unit_pts
            self.obj_surface_points[i] = unit_pts * float(scale)

        self.obj = Actor.merge(_objs, name="dgn_object")
        self.add_to_state_dict_registry(self.obj)

        self.keep_count = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)
        self.target_robot_poses = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.target_robot_poses_first = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
        self.move_to_first_goal = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        # Fix the reward-point subset for the whole run so the reward is stable
        # across resets; the episode RNG reseeds it on every reset.
        surface_points_indices = self._batched_episode_rng.randint(0, NUM_SURFACE_POINTS, size=(NUM_REWARD_POINTS,))
        surface_points_indices = torch.from_numpy(surface_points_indices).long()
        self.init_obj_surface_points = self.obj_surface_points.gather(1, surface_points_indices.unsqueeze(-1).expand((-1, -1, 3)))
        self.init_obj_surface_points = self.init_obj_surface_points.to(self.device)

        self.goal_site = actors.build_sphere(self.scene, radius=0.02, color=[0, 1, 0, 1], name="goal_site", body_type="kinematic", add_collision=False, initial_pose=sapien.Pose())
        self.goal_site_first = actors.build_sphere(
            self.scene,
            radius=0.02,
            color=[1, 0, 0, 1],
            name="goal_site_first",
            body_type="kinematic",
            add_collision=False,
            initial_pose=sapien.Pose(),
        )
        self._hidden_objects.append(self.goal_site)
        self._hidden_objects.append(self.goal_site_first)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        """Start every env exactly on a recorded grasp, then sample two goals."""
        with torch.device(self.device):
            b = len(env_idx)
            env_idx_list = env_idx.tolist()
            env_idx_select_idx = [torch.randint(0, self.grasp_count[i], (1,)).item() for i in env_idx_list]
            env_init_qpos = [self.select_grasp_qpos[idx][env_idx_select_idx[i]] for i, idx in enumerate(env_idx_list)]
            env_init_qpos = torch.stack(env_init_qpos).to(self.device)
            self.agent.reset(env_init_qpos)

            env_init_robot_pose = [self.select_robot_poses[idx][env_idx_select_idx[i]] for i, idx in enumerate(env_idx_list)]
            env_init_robot_pose = torch.stack(env_init_robot_pose).to(self.device)
            self.agent.robot.set_root_pose(Pose.create(env_init_robot_pose))

            def add_polar_noise(direction: torch.Tensor, max_angle=0.2, input_normed=True) -> torch.Tensor:
                """Perturb a unit direction by up to ``max_angle`` in both spherical angles."""
                if not input_normed:
                    direction = F.normalize(direction, p=2, dim=-1)
                x, y, z = direction[:, 0], direction[:, 1], direction[:, 2]
                theta = torch.acos(torch.clamp(z, -1, 1))
                phi = torch.atan2(y, x)

                theta_noise = (torch.rand(b) * 2 - 1) * max_angle
                phi_noise = (torch.rand(b) * 2 - 1) * max_angle

                new_theta = torch.clamp(theta + theta_noise, 0, torch.pi)
                new_phi = phi + phi_noise

                new_x = torch.sin(new_theta) * torch.cos(new_phi)
                new_y = torch.sin(new_theta) * torch.sin(new_phi)
                new_z = torch.cos(new_theta)
                return torch.stack([new_x, new_y, new_z], dim=-1)

            direction = env_init_robot_pose[:, :3] - self.obj.pose.p[env_idx]
            direction = F.normalize(direction, p=2, dim=-1)
            direction = add_polar_noise(direction, max_angle=np.deg2rad(45), input_normed=True)
            self.target_robot_poses_first[env_idx] = env_init_robot_pose[:, :3] + (0.3 * torch.rand(b, 1) + 0.1) * direction.clone()

            def sample_on_sphere(b, radius=0.5):
                """Uniformly sample ``b`` points on a sphere of the given radius."""
                theta = 2 * np.pi * torch.rand(b, 1)
                phi = torch.acos(2 * torch.rand(b, 1) - 1)
                x = torch.sin(phi) * torch.cos(theta)
                y = torch.sin(phi) * torch.sin(theta)
                z = torch.cos(phi)
                return torch.cat([x, y, z], dim=-1) * radius

            sphere_points = sample_on_sphere(b, radius=1.0)
            self.target_robot_poses[env_idx] = self.obj.pose.p[env_idx] + sphere_points.to(self.device)
            self.goal_site.set_pose(Pose.create_from_pq(p=self.target_robot_poses[env_idx]))
            self.goal_site_first.set_pose(Pose.create_from_pq(p=self.target_robot_poses_first[env_idx]))
            self.keep_count[env_idx] = 0
            self.move_to_first_goal[env_idx] = False

        surface_points_indices = self._batched_episode_rng[env_idx].randint(0, NUM_SURFACE_POINTS, size=(NUM_REWARD_POINTS,))
        surface_points_indices = torch.from_numpy(surface_points_indices).long()
        init_obj_surface_points = self.obj_surface_points[env_idx.cpu()].gather(1, surface_points_indices.unsqueeze(-1).expand((-1, -1, 3)))
        self.init_obj_surface_points[env_idx] = init_obj_surface_points.to(self.device)

    def evaluate(self):
        """Compute success/failure and every quantity the reward and the policy need."""
        obj_pose = self.obj.pose
        obj_pos = obj_pose.p
        obj_quat = obj_pose.q

        hand_points = self.agent.predefiend_points
        positions = hand_points["positions"].reshape(self.num_envs, -1, 3)
        palm_position = positions[:, self.agent.predefpoints.palm_idx, :].unsqueeze(1)
        obj_surface_points = transform_points(obj_pose.to_transformation_matrix(), self.init_obj_surface_points)
        points_h2o_direction, points_h2o_dis = chamfer_direction_distance(positions, obj_surface_points)
        is_away_obj = points_h2o_dis.min(dim=-1).values > 0.1

        points_h2o_direction = F.normalize(points_h2o_direction, p=2, dim=-1)
        points_h2o_dis = points_h2o_dis.clamp(max=1.0)

        palm2o_direction, _ = chamfer_direction_distance(palm_position, obj_surface_points)
        palm2o_direction = F.normalize(palm2o_direction, p=2, dim=-1)
        palm_direction = hand_points["normals"].reshape(self.num_envs, -1, 3)[:, self.agent.predefpoints.palm_idx, :].unsqueeze(1)
        palm_dir_normal_angle = compute_angles(palm_direction, palm2o_direction).squeeze(-1)
        # Angles below 45 degrees are "already aligned" and earn no extra credit.
        palm_dir_normal_angle[palm_dir_normal_angle < torch.pi / 4] = 0.0

        agent_pose = self.agent.robot.get_root_pose()
        agent2first_goal_pos = self.target_robot_poses_first - agent_pose.p
        agent2first_goal_pos_norm = agent2first_goal_pos.norm(p=2, dim=-1)

        self.move_to_first_goal = self.move_to_first_goal | (agent2first_goal_pos_norm < 0.1)
        agent2goal_pos = self.target_robot_poses - agent_pose.p
        # Until the first waypoint is reached the policy is steered to it instead.
        agent2goal_pos[~self.move_to_first_goal] = agent2first_goal_pos[~self.move_to_first_goal]
        agent2goal_pos_norm = agent2goal_pos.norm(p=2, dim=-1)

        move_to_target = self.move_to_first_goal & (agent2goal_pos_norm < 0.02) & (self.agent.robot.get_qpos().abs().mean(dim=-1) < 0.1)

        agent_linear_vel = self.agent.robot.get_root_linear_velocity()
        agent_angular_vel = self.agent.robot.get_root_angular_velocity()
        static_flag = self.agent.is_static(vel_threshold=0.1, qvel_threshold=0.1)

        # Success needs the goal to be held still for 10 consecutive steps.
        self.keep_count[move_to_target & static_flag] += 1
        self.keep_count[~(move_to_target & static_flag)] = 0
        success = self.keep_count >= 10

        link_forces_on_obj = -self.agent.compute_contact_force_by_query(self.obj)
        link_forces_on_obj_norm = link_forces_on_obj.norm(p=2, dim=-1)
        unstable_mask = link_forces_on_obj_norm > 1000
        link_forces_on_obj[unstable_mask] = torch.zeros_like(link_forces_on_obj[unstable_mask])
        link_forces_on_obj_norm[unstable_mask] = 0.0

        link_forces_collision = self.agent.compute_contact_force_link_pairs()
        link_forces_collision_norm = link_forces_collision.norm(p=2, dim=-1)
        unstable_mask = link_forces_collision_norm > 1000
        link_forces_collision[unstable_mask] = torch.zeros_like(link_forces_collision[unstable_mask])
        link_forces_collision_norm[unstable_mask] = 0.0

        qvel = self.agent.robot.get_qvel()
        fail = (link_forces_on_obj_norm > 10.0).any(dim=-1) | (link_forces_collision_norm > 10.0).any(dim=-1) | (qvel.abs() > 10.0).any(dim=-1)
        link_forces_on_obj_norm = link_forces_on_obj_norm.clamp(max=10.0)

        return {
            "success": success,
            "move_to_target": move_to_target,
            "is_away_obj": is_away_obj,
            "fail": fail,
            "obj_pos": obj_pos,
            "obj_quat": obj_quat,
            "agent_pos": agent_pose.p,
            "agent_quat": agent_pose.q,
            "agent_linear_vel": agent_linear_vel,
            "agent_angular_vel": agent_angular_vel,
            "agent2goal_pos": agent2goal_pos,
            "agent2goal_pos_norm": agent2goal_pos_norm,
            "link_forces_on_obj": link_forces_on_obj,
            "link_forces_on_obj_norm": link_forces_on_obj_norm,
            "link_forces_collision": link_forces_collision,
            "link_forces_collision_norm": link_forces_collision_norm,
            "points_h2o_direction": points_h2o_direction,
            "points_h2o_dis": points_h2o_dis,
            "palm_direction": palm_direction,
            "palm2o_direction": palm2o_direction,
            "palm_dir_normal_angle": palm_dir_normal_angle,
            "qvel": qvel,
        }

    def _get_obs_extra(self, info: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """The task-specific observation block; keys match the trained checkpoint."""
        obs: Dict[str, torch.Tensor] = dict()
        if "state" in self.obs_mode:
            obs.update(
                obj_and_agent_pos=torch.cat([info["obj_pos"], info["agent_pos"] - info["obj_pos"]], dim=-1),
                robot_pose=torch.cat([info["agent_pos"], info["agent_quat"]], dim=-1),
                agent_and_goal_pos=torch.cat([self.target_robot_poses, info["agent2goal_pos"]], dim=-1),
                agent_linear_vel=info["agent_linear_vel"],
                agent_angular_vel=info["agent_angular_vel"],
                link_forces_on_obj_norm=info["link_forces_on_obj_norm"] / 10.0,
                link_forces_collision_norm=info["link_forces_collision_norm"] / 10.0,
                points_h2o_direction=info["points_h2o_direction"].reshape(self.num_envs, -1),
                points_h2o_dis=info["points_h2o_dis"].reshape(self.num_envs, -1),
                palm2o_direction=info["palm2o_direction"].reshape(self.num_envs, -1),
                palm_direction=info["palm_direction"].reshape(self.num_envs, -1),
                palm_dir_normal_angle=info["palm_dir_normal_angle"].reshape(self.num_envs, -1),
            )
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Sum of the nine weighted shaping terms; failure yields ``-self.w``."""
        qpos = self.agent.robot.get_qpos()
        qlimit = self.agent.robot.get_qlimits()
        qpos_exceed = (qpos < qlimit[..., 0]) | (qpos > qlimit[..., 1])
        qpos_exceed = qpos_exceed.any(dim=-1)
        exceed_reward = -qpos_exceed.float()

        force_reward = -torch.tanh(3 * info["link_forces_on_obj_norm"].sum(dim=-1)) * 10
        collision_reward = -torch.tanh(3 * info["link_forces_collision_norm"].sum(dim=-1)) * 10

        # While the hand touches anything, the "get away" terms are switched off.
        has_link_force = (info["link_forces_on_obj_norm"] > 0).any(dim=-1) | (info["link_forces_collision_norm"] > 0).any(dim=-1)
        not_has_link_force = (~has_link_force).float()

        is_away_obj = info["is_away_obj"]
        points_h2o_dis = info["points_h2o_dis"]
        away_reward = points_h2o_dis.mean(dim=-1).clamp(max=0.5) / 0.5
        away_reward = not_has_link_force * away_reward

        agent2goal_pos_norm = info["agent2goal_pos_norm"]
        goal_reward = 2 - agent2goal_pos_norm.clamp(max=2.0) + 2 * self.move_to_first_goal.float()
        goal_reward = is_away_obj.float() * goal_reward
        goal_reward = not_has_link_force * goal_reward

        open_reward = 1 - torch.tanh(5 * self.agent.robot.get_qpos().abs().mean(dim=-1))
        open_reward = not_has_link_force * open_reward

        direction_reward = 1 - torch.tanh(5 * info["palm_dir_normal_angle"] / torch.pi)
        direction_reward = is_away_obj.float() * direction_reward + (~is_away_obj).float() * direction_reward * 0.5
        direction_reward = not_has_link_force * direction_reward

        move_to_target = info["move_to_target"]
        action_reward = 1 - torch.tanh(info["qvel"].abs().mean(dim=-1) / 3.0)

        vel = torch.cat([info["agent_linear_vel"], info["agent_angular_vel"], info["qvel"]], dim=-1)
        static_reward = move_to_target * (1 - torch.tanh(vel.abs().mean(dim=-1) / 2.0))

        w_exceed, w_away, w_direction, w_goal, w_open = 5.0, 1.0, 0.5, 1.0, 1.0
        w_force, w_collision, w_action, w_static = 3.0, 3.0, 0.2, 1
        self.w = w_exceed + w_away + w_direction + w_goal + w_open + w_force + w_collision + w_action + w_static
        reward = (
            w_exceed * exceed_reward
            + w_away * away_reward
            + w_direction * direction_reward
            + w_goal * goal_reward
            + w_open * open_reward
            + w_force * force_reward
            + w_collision * collision_reward
            + w_action * action_reward
            + w_static * static_reward
        )
        reward[info["fail"]] = -self.w

        self.rewards_verbose = dict(
            exceed_reward=exceed_reward,
            goal_reward=goal_reward,
            away_reward=away_reward,
            direction_reward=direction_reward,
            open_reward=open_reward,
            force_reward=force_reward,
            collision_reward=collision_reward,
            action_reward=action_reward,
            static_reward=static_reward,
            move_to_first_goal=self.move_to_first_goal.float(),
        )
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict) -> torch.Tensor:
        return self.compute_dense_reward(obs=obs, action=action, info=info) / self.w

    @property
    def _default_sim_config(self):
        return SimConfig(
            spacing=1,
            sim_freq=100,
            control_freq=20,
            gpu_memory_config=GPUMemoryConfig(
                found_lost_pairs_capacity=2 ** (25),
                max_rigid_patch_count=2 ** (21),
                max_rigid_contact_count=2 ** (23),
            ),
            default_materials_config=DefaultMaterialsConfig(
                static_friction=1.0,
                dynamic_friction=1.0,
                restitution=0.0,
            ),
            scene_config=SceneConfig(
                rest_offset=-0.001,
                solver_velocity_iterations=1,
            ),
        )

    @property
    def _default_human_render_camera_configs(self):
        """Camera used by ``render_mode="human"``; overridden by ``human_render_camera_configs``."""
        pose = sapien.Pose([-1.02086, -0.149709, 0.71697], [0.987305, -0.00831282, 0.14871, 0.0551907])
        return CameraConfig(uid="render_camera", pose=pose, width=800, height=800, fov=np.pi / 2, near=0.1, far=1e03)
