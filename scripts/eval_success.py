# Copyright (c) 2026. Project: Robot Arm Grasping with RL (Isaac Lab).
# SPDX-License-Identifier: BSD-3-Clause
"""Headless success-rate evaluation for Isaac-Lift-Cube-Franka.

The Lift task has NO success termination (only time_out / object_dropping), so success
must be defined and measured by us (SPEC §5.1). This script loads a trained rsl_rl
checkpoint, runs the Play env under a FIXED eval seed/num_envs/step-budget, and computes
per-episode statistics for the OBJECT->GOAL relation (not EE->goal, which is what the
built-in Metrics/object_pose/position_error tracks).

Success (SPEC §5.1):
    instantaneous = (object_z > lift_height) AND (||object - goal|| < dist_thresh)
    episode_success = instantaneous held for >= hold_steps consecutive steps in the episode.

It also records per-episode calibration data (min object-goal distance while lifted, final
distance/lifted) and dumps everything to JSON so the dist_thresh can be re-swept OFFLINE
without re-running the sim — the workflow is "look at the distance distribution first, then
fix the threshold so the baseline lands at a sensible success rate" (SPEC §3.1, §5.1).

Run (from IsaacLab workspace root):
    TERM=xterm ./isaaclab.sh -p /home/user/RL_isaac/scripts/eval_success.py \
        --task Isaac-Lift-Cube-Franka-Play-v0 --load_run <timestamp> \
        --num_envs 64 --eval_seed 1000 --num_episodes 8 --headless
"""

import argparse
import sys

from isaaclab.app import AppLauncher

# ---- CLI (parsed before AppLauncher import of heavy modules) -----------------------------
parser = argparse.ArgumentParser(description="Headless success-rate eval for Lift-Cube-Franka.")
parser.add_argument("--task", type=str, default="Isaac-Lift-Cube-Franka-Play-v0", help="Task id (use the -Play-v0 variant).")
parser.add_argument("--num_envs", type=int, default=64, help="Parallel envs for eval (fixed across all models).")
parser.add_argument("--eval_seed", type=int, default=1000, help="Eval-only seed, SEPARATE from training seeds (SPEC §7).")
parser.add_argument("--num_episodes", type=int, default=8, help="Full episodes to collect PER ENV before stopping.")
parser.add_argument("--lift_height", type=float, default=0.04, help="Object z threshold for 'lifted' (matches reward).")
parser.add_argument("--dist_thresh", type=float, default=0.05, help="Headline object-goal distance threshold (calibrate in M1).")
parser.add_argument(
    "--dist_thresh_sweep", type=str, default="0.03,0.04,0.05,0.06,0.08,0.10",
    help="Comma-list of dist thresholds to evaluate sustained-success at IN ONE PASS (ruler calibration).",
)
parser.add_argument("--hold_steps", type=int, default=10, help="Consecutive in-success steps required (anti-flicker, SPEC §5.1).")
parser.add_argument("--load_run", type=str, default=None, help="Training run timestamp dir under logs/rsl_rl/franka_lift/.")
parser.add_argument("--checkpoint", type=str, default=None, help="Explicit checkpoint path (overrides --load_run).")
parser.add_argument("--out", type=str, default=None, help="Output JSON path. Default: <run_dir>/eval_success.json")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="RL agent configuration entry point."
)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()

# clear sys.argv for Hydra (matches play.py convention)
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---- heavy imports (after sim app is up) -------------------------------------------------
import json
import os

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.math import combine_frame_transforms

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    # --- fixed eval config (deterministic, separate from training) ---
    env_cfg.scene.num_envs = args_cli.num_envs
    env_cfg.seed = args_cli.eval_seed
    agent_cfg.seed = args_cli.eval_seed
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device

    # --- resolve checkpoint ---
    log_root_path = os.path.abspath(os.path.join("logs", "rsl_rl", agent_cfg.experiment_name))
    if args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, args_cli.load_run, agent_cfg.load_checkpoint)
    run_dir = os.path.dirname(resume_path)
    print(f"[eval] task={args_cli.task} seed={args_cli.eval_seed} num_envs={args_cli.num_envs}")
    print(f"[eval] checkpoint={resume_path}")

    # --- build env + load policy (mirrors play.py) ---
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode=None)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    env_u = env.unwrapped
    scene = env_u.scene
    obj = scene["object"]
    robot = scene["robot"]
    device = env_u.device
    N = args_cli.num_envs

    def object_goal_state():
        """Return (object_z, object_goal_distance) in world frame for all envs."""
        cmd = env_u.command_manager.get_command("object_pose")  # (N,7) pose in robot root frame
        des_pos_w, _ = combine_frame_transforms(robot.data.root_pos_w, robot.data.root_quat_w, cmd[:, :3])
        obj_pos_w = obj.data.root_pos_w[:, :3]
        dist = torch.norm(des_pos_w - obj_pos_w, dim=1)
        return obj_pos_w[:, 2], dist

    # --- per-env accumulators for the CURRENT (in-progress) episode ---
    # thresholds to sweep in one pass (K,). streak/best_hold become per-threshold (K, N).
    sweep = sorted({round(float(x), 4) for x in args_cli.dist_thresh_sweep.split(",")})
    T = torch.tensor(sweep, device=device).view(-1, 1)  # (K,1)
    K = T.shape[0]
    streak = torch.zeros(K, N, device=device)         # consecutive in-success steps per thresh
    best_hold = torch.zeros(K, N, device=device)      # max streak reached this episode per thresh
    min_dist_lifted = torch.full((N,), float("inf"), device=device)  # closest while lifted (thresh-free)
    cur_z = torch.zeros(N, device=device)             # last seen object z / dist (pre-step)
    cur_dist = torch.zeros(N, device=device)

    # --- collected per-episode records ---
    rec_min_dist_lifted, rec_final_dist, rec_final_lifted = [], [], []
    rec_best_hold = []  # each entry: list of K best-hold counts (one per sweep thresh)

    obs, _ = env.get_observations()
    target_total = args_cli.num_episodes * N
    while len(rec_final_dist) < target_total and simulation_app.is_running():
        # success bookkeeping OUTSIDE inference_mode so the accumulators stay normal tensors
        # (in-place reset on done envs below would fail on inference tensors). Scene reads are
        # read-only; .clone() detaches from the physics inference buffers.
        z, dist = object_goal_state()
        z, dist = z.clone(), dist.clone()
        cur_z, cur_dist = z, dist
        lifted = z > args_cli.lift_height
        inst = lifted.unsqueeze(0) & (dist.unsqueeze(0) < T)  # (K, N)
        streak = torch.where(inst, streak + 1.0, torch.zeros_like(streak))
        best_hold = torch.maximum(best_hold, streak)
        md = torch.where(lifted, dist, torch.full_like(dist, float("inf")))
        min_dist_lifted = torch.minimum(min_dist_lifted, md)

        # only the policy + sim step need inference_mode
        with torch.inference_mode():
            actions = policy(obs)
            obs, _, dones, _ = env.step(actions)

        done_idx = torch.nonzero(dones, as_tuple=False).flatten()
        for e in done_idx.tolist():
            rec_min_dist_lifted.append(float(min_dist_lifted[e].cpu()))
            rec_final_dist.append(float(cur_dist[e].cpu()))
            rec_final_lifted.append(bool((cur_z[e] > args_cli.lift_height).cpu()))
            rec_best_hold.append([float(best_hold[k, e].cpu()) for k in range(K)])
        # reset accumulators for envs that just started a new episode
        if done_idx.numel() > 0:
            streak[:, done_idx] = 0.0
            best_hold[:, done_idx] = 0.0
            min_dist_lifted[done_idx] = float("inf")

    env.close()

    # --- aggregate (trim to exactly target_total for a clean fixed sample) ---
    md_arr = torch.tensor(rec_min_dist_lifted[:target_total])
    fd_arr = torch.tensor(rec_final_dist[:target_total])
    fl_arr = torch.tensor(rec_final_lifted[:target_total], dtype=torch.bool)
    bh_arr = torch.tensor(rec_best_hold[:target_total])  # (n, K)
    n = md_arr.numel()

    # sustained-success rate at each swept threshold (hold>=hold_steps within that thresh)
    sustained_by_thresh = {
        f"{sweep[k]:.3f}": float((bh_arr[:, k] >= args_cli.hold_steps).float().mean().cpu())
        for k in range(K)
    }
    # headline metric: use the sweep column closest to --dist_thresh
    k_head = min(range(K), key=lambda k: abs(sweep[k] - args_cli.dist_thresh))
    lifted_ever = torch.isfinite(md_arr)
    success_sustained = bh_arr[:, k_head] >= args_cli.hold_steps   # SPEC §5.1 primary
    success_final = fl_arr & (fd_arr < args_cli.dist_thresh)       # simpler final-state variant

    def pct(t, q):
        finite = t[torch.isfinite(t)]
        if finite.numel() == 0:
            return None
        return float(torch.quantile(finite, q).cpu())

    summary = {
        "task": args_cli.task,
        "checkpoint": resume_path,
        "eval_seed": args_cli.eval_seed,
        "num_envs": N,
        "num_episodes_per_env": args_cli.num_episodes,
        "n_episodes": int(n),
        "params": {
            "lift_height": args_cli.lift_height,
            "dist_thresh": args_cli.dist_thresh,
            "hold_steps": args_cli.hold_steps,
        },
        "dist_thresh_sweep": sweep,
        "rates": {
            "lifted_ever": float(lifted_ever.float().mean().cpu()),
            "success_sustained": float(success_sustained.float().mean().cpu()),
            "success_final": float(success_final.float().mean().cpu()),
        },
        # sustained-success (hold>=hold_steps) at EACH threshold — the ruler-calibration curve.
        "success_sustained_by_thresh": sustained_by_thresh,
        # calibration: distribution of how close the cube got to the goal while lifted.
        # use these percentiles to pick dist_thresh so baseline lands ~50-80% (SPEC §3.1).
        "min_dist_lifted_pctiles": {
            "p10": pct(md_arr, 0.10), "p25": pct(md_arr, 0.25), "p50": pct(md_arr, 0.50),
            "p75": pct(md_arr, 0.75), "p90": pct(md_arr, 0.90),
        },
        "final_dist_pctiles": {
            "p10": pct(fd_arr, 0.10), "p25": pct(fd_arr, 0.25), "p50": pct(fd_arr, 0.50),
            "p75": pct(fd_arr, 0.75), "p90": pct(fd_arr, 0.90),
        },
        # raw per-episode arrays so dist_thresh / hold_steps can be re-swept OFFLINE.
        "raw": {
            "min_dist_lifted": [None if not torch.isfinite(torch.tensor(v)) else round(v, 5) for v in rec_min_dist_lifted[:target_total]],
            "final_dist": [round(v, 5) for v in rec_final_dist[:target_total]],
            "final_lifted": rec_final_lifted[:target_total],
            "best_hold_by_thresh": [[int(x) for x in row] for row in rec_best_hold[:target_total]],  # (n, K)
        },
    }

    out_path = args_cli.out or os.path.join(run_dir, "eval_success.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n================ EVAL SUCCESS SUMMARY ================")
    print(f"  episodes evaluated : {n}")
    print(f"  lifted_ever        : {summary['rates']['lifted_ever']:.3f}")
    print(f"  success (sustained): {summary['rates']['success_sustained']:.3f}  "
          f"[lift>{args_cli.lift_height}, dist<{args_cli.dist_thresh}, hold>={args_cli.hold_steps}]")
    print(f"  success (final)    : {summary['rates']['success_final']:.3f}")
    print(f"  min_dist_lifted p50/p25/p10 : "
          f"{summary['min_dist_lifted_pctiles']['p50']}/{summary['min_dist_lifted_pctiles']['p25']}/{summary['min_dist_lifted_pctiles']['p10']}")
    print(f"  sustained success vs dist_thresh (hold>={args_cli.hold_steps}):")
    for th, r in sustained_by_thresh.items():
        print(f"      dist<{th}: {r:.3f}")
    print(f"  -> JSON: {out_path}")
    print("=====================================================\n")


if __name__ == "__main__":
    main()
    simulation_app.close()
