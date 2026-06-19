# Copyright (c) 2026. Project: Robot Arm Grasping with RL (Isaac Lab). E7 env cfg.
# SPDX-License-Identifier: BSD-3-Clause
"""E7 environment cfg: baseline FrankaCubeLiftEnvCfg + exactly ONE extra reward term.

Source untouched: we subclass the stock RewardsCfg / env cfg here in RL_isaac/. RewardManager
registers every RewardTermCfg attribute it finds on the rewards config (reward_manager.py:221),
so adding one field to a RewardsCfg subclass is all that's needed.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from isaaclab_tasks.manager_based.manipulation.lift.config.franka.joint_pos_env_cfg import (
    FrankaCubeLiftEnvCfg,
)
from isaaclab_tasks.manager_based.manipulation.lift.lift_env_cfg import RewardsCfg

from . import rewards as custom_rewards


@configclass
class HoldRewardsCfg(RewardsCfg):
    """Baseline 6 reward terms (inherited, UNCHANGED) + 1 new hold bonus (E7 only addition)."""

    object_goal_hold = RewTerm(
        func=custom_rewards.object_goal_hold,
        params={"r_hold": 0.05, "minimal_height": 0.04, "command_name": "object_pose"},
        weight=5.0,  # default; probe via CLI: env.rewards.object_goal_hold.weight=<W>
    )


@configclass
class FrankaCubeLiftHoldEnvCfg(FrankaCubeLiftEnvCfg):
    """Identical to baseline except the rewards group gains ``object_goal_hold``.

    Everything else (robot, actions, object, observations, terminations, curriculum, the 6 base
    reward terms and their weights) is inherited unchanged — the only delta is the added term.
    """

    rewards: HoldRewardsCfg = HoldRewardsCfg()
