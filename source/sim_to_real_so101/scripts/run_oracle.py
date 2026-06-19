# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Diagnostic: drive the cube env with the IK + scripted oracle (no recording).

Gate 1 (IK): pass --ik_waypoints to track 5 fixed base-frame waypoints and print error.
Gate 2/3 (oracle): default mode runs the full pick-place oracle and prints grasp/place.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="SO-101 cube oracle diagnostic.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default="Lerobot-So101-Cube-To-Zone-Eval")
parser.add_argument("--num_episodes", type=int, default=5)
parser.add_argument("--seed", type=int, default=1984)
parser.add_argument("--ik_waypoints", action="store_true", default=False,
                    help="Gate 1: track fixed waypoints instead of running the oracle.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.math import subtract_frame_transforms

import sim_to_real_so101.tasks  # noqa: F401
from sim_to_real_so101.utils.ik_controller import ArmIK
from sim_to_real_so101.utils.cube_oracle import CubePickPlaceOracle


def cube_pos_b(env, ik):
    """Cube position expressed in the robot base frame, shape (3,)."""
    robot = env.unwrapped.scene["robot"]
    root_pose_w = robot.data.root_state_w[:, 0:7]
    cube_w = env.unwrapped.scene["cube"].data.root_pos_w
    pos_b, _ = subtract_frame_transforms(
        root_pose_w[:, 0:3], root_pose_w[:, 3:7], cube_w, root_pose_w[:, 3:7]
    )
    return pos_b[0]


def main():
    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
                            use_fabric=not args_cli.disable_fabric)
    env_cfg.seed = args_cli.seed
    env = gym.make(args_cli.task, cfg=env_cfg)
    obs, _ = env.reset()

    ik = ArmIK(env)
    actions = torch.zeros(env.action_space.shape, device=env.unwrapped.device)
    from sim_to_real_so101.tasks.cube_to_zone_env_cfg import TARGET_ZONE_POS

    # --- Gate 1: waypoint tracking ---
    if args_cli.ik_waypoints:
        waypoints = [
            torch.tensor([0.15, -0.10, 0.18], device=env.unwrapped.device),
            torch.tensor([0.20, -0.05, 0.10], device=env.unwrapped.device),
            torch.tensor([0.20, -0.05, 0.06], device=env.unwrapped.device),
            torch.tensor([0.15, 0.05, 0.18], device=env.unwrapped.device),
            torch.tensor([0.10, 0.08, 0.10], device=env.unwrapped.device),
        ]
        jaw_home = obs["policy"]["joint_pos_obs"][0, 5].item()
        for wi, wp in enumerate(waypoints):
            for _ in range(60):
                q_arm = ik.solve(wp.unsqueeze(0))[0]
                actions[0, :5] = q_arm
                actions[0, 5] = jaw_home
                obs, _, _, _, _ = env.step(actions)
            err = torch.linalg.vector_norm(ik.ee_pos_b()[0] - wp).item()
            print(f"[GATE1] waypoint {wi}: target={wp.tolist()} err={err:.4f} m")
        print("[GATE1] DONE — every err should be < 0.03 m")
        env.close()
        return

    # --- Gates 2/3: full oracle ---
    oracle = CubePickPlaceOracle(device=str(env.unwrapped.device))
    target_b = None
    successes = 0
    episodes = 0
    step = 0
    while simulation_app.is_running() and episodes < args_cli.num_episodes:
        with torch.inference_mode():
            if target_b is None:
                # target zone in base frame (fixed marker; convert once per episode)
                robot = env.unwrapped.scene["robot"]
                root_pose_w = robot.data.root_state_w[:, 0:7]
                tz = torch.tensor([TARGET_ZONE_POS], device=env.unwrapped.device)
                tz_b, _ = subtract_frame_transforms(
                    root_pose_w[:, 0:3], root_pose_w[:, 3:7], tz, root_pose_w[:, 3:7]
                )
                target_b = tz_b[0]

            ee = ik.ee_pos_b()[0]
            cb = cube_pos_b(env, ik)
            grasped = obs["subtask_terms"]["cube_grasped_obs"][0, 0].item() > 0.5
            goal, jaw, done = oracle.compute(ee, cb, target_b, grasped)
            q_arm = ik.solve(goal.unsqueeze(0))[0]
            actions[0, :5] = q_arm
            actions[0, 5] = jaw
            obs, _, terminated, truncated, _ = env.step(actions)
            step += 1

            is_term = terminated.any().item()
            is_trunc = truncated.any().item()
            if is_term or is_trunc:
                episodes += 1
                if is_term and not is_trunc:
                    successes += 1
                print(f"[GATE3] episode {episodes}: success={is_term and not is_trunc} "
                      f"(state={oracle.state}, steps={step})")
                obs, _ = env.reset()
                oracle.reset()
                target_b = None
                step = 0

    print(f"[GATE3] success rate: {successes}/{episodes}")
    env.close()


if __name__ == "__main__":
    main()
    while True:
        simulation_app.update()
