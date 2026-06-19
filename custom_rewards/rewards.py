# Copyright (c) 2026. Project: Robot Arm Grasping with RL (Isaac Lab). E7 custom reward.
# SPDX-License-Identifier: BSD-3-Clause
"""Custom reward terms for E7 (hold bonus).

Lives entirely in RL_isaac/ — IsaacLab source is NOT modified. Signature matches the stock
mdp reward functions (see lift/mdp/rewards.py:object_goal_distance): func(env, **params) -> Tensor[num_envs].
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_goal_hold(
    env: ManagerBasedRLEnv,
    r_hold: float,
    minimal_height: float,
    command_name: str,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """E7 hold bonus: +1 per step while the cube is lifted AND within ``r_hold`` of the goal.

    Distinct from the existing ``object_goal_distance`` terms, which use a smooth tanh kernel that
    always pulls toward the exact goal center (and so keeps chasing/overshooting, causing the
    end-of-episode drift seen in M1). This term is a FLAT 0/1 indicator over a tight zone: once the
    cube is inside ``r_hold`` the reward is constant, so the episode return is proportional to the
    number of dwell-steps spent in the success region — i.e. it rewards *staying* rather than
    *re-centering*. r_hold (0.05) is kept tighter than the success threshold (§5.1, 0.08) so that an
    improvement in success@0.08 is not tautological with the reward.
    """
    robot: RigidObject = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    command = env.command_manager.get_command(command_name)
    # goal position (robot-root frame) -> world frame
    des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, command[:, :3])
    distance = torch.norm(des_pos_w - obj.data.root_pos_w, dim=1)
    lifted = obj.data.root_pos_w[:, 2] > minimal_height
    in_zone = lifted & (distance < r_hold)
    return in_zone.float()
