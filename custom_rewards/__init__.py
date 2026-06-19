# Copyright (c) 2026. Project: Robot Arm Grasping with RL (Isaac Lab). E7 task registration.
# SPDX-License-Identifier: BSD-3-Clause
"""custom_rewards: registers the E7 'hold bonus' Lift task. IsaacLab source untouched.

Importing this package (done by scripts/train_e7.py) runs gym.register below, making
``Isaac-Lift-Cube-Franka-Hold-v0`` available to the stock training pipeline.

The agent cfg reuses the stock LiftCubePPORunnerCfg (experiment_name 'franka_lift'), so E7 runs
land under logs/rsl_rl/franka_lift/<timestamp>/ (tracked via manifest, like E3/E5). Evaluation
reuses the stock '-Play-v0' task + scripts/eval_success.py unchanged: the hold term does not change
the obs/action spaces, so checkpoints are compatible and eval measures object->goal directly.
"""

import gymnasium as gym

from . import hold_env_cfg  # noqa: F401

gym.register(
    id="Isaac-Lift-Cube-Franka-Hold-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": f"{__name__}.hold_env_cfg:FrankaCubeLiftHoldEnvCfg",
        "rsl_rl_cfg_entry_point": (
            "isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents."
            "rsl_rl_ppo_cfg:LiftCubePPORunnerCfg"
        ),
    },
    disable_env_checker=True,
)
