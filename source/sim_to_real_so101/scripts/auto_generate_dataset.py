# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Automated cube pick-and-place demonstration generator.

Drives the SO-101 with a scripted oracle (IK + FSM), records every step into a
LeRobot dataset, and keeps only episodes the env marks as success. Sim-only: no
physical leader arm. Optional perturbation injection produces recovery demos.
"""
import argparse
import random

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Automated SO-101 cube demo generator.")
parser.add_argument("--disable_fabric", action="store_true", default=False)
parser.add_argument("--num_envs", type=int, default=1)
parser.add_argument("--task", type=str, default="Lerobot-So101-Cube-To-Zone-DR-Eval")
parser.add_argument("--num_episodes", type=int, default=50, help="Successful episodes to collect.")
parser.add_argument("--max_attempts", type=int, default=None, help="Cap on total attempts.")
parser.add_argument("--repo_id", type=str, required=True)
parser.add_argument("--repo_root", type=str, required=True)
parser.add_argument("--task_name", type=str, default="Pick up the cube and place it on the target")
parser.add_argument("--seed", type=int, default=1984)
parser.add_argument("--perturb", action="store_true", default=False)
parser.add_argument("--save_mp4", action="store_true", default=False)
parser.add_argument("--depth", action="store_true", default=False)
parser.add_argument("--instance_id_seg", action="store_true", default=False)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import gymnasium as gym
import numpy as np
import torch

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab.utils.math import subtract_frame_transforms

import sim_to_real_so101.tasks  # noqa: F401
from sim_to_real_so101.utils.ik_controller import ArmIK
from sim_to_real_so101.utils.cube_oracle import CubePickPlaceOracle
from sim_to_real_so101.utils.perturbations import PerturbationSampler
from sim_to_real_so101.utils.lerobot_interface import LeRobotSO101Interface
from sim_to_real_so101.utils.lerobot_recorder import LeRobotRecorder
from sim_to_real_so101.tasks.cube_to_zone_env_cfg import TARGET_ZONE_POS


def to_base_frame(robot, point_w):
    root_pose_w = robot.data.root_state_w[:, 0:7]
    pt = point_w if point_w.dim() == 2 else point_w.unsqueeze(0)
    pos_b, _ = subtract_frame_transforms(
        root_pose_w[:, 0:3], root_pose_w[:, 3:7], pt, root_pose_w[:, 3:7]
    )
    return pos_b[0]


def main():
    random.seed(args_cli.seed)
    np.random.seed(args_cli.seed)
    torch.manual_seed(args_cli.seed)

    env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs,
                            use_fabric=not args_cli.disable_fabric)
    env_cfg.seed = args_cli.seed
    env = gym.make(args_cli.task, cfg=env_cfg)
    obs, _ = env.reset()
    device = env.unwrapped.device
    robot = env.unwrapped.scene["robot"]
    cube = env.unwrapped.scene["cube"]

    # cameras
    cameras = {}
    for obj in env.unwrapped.scene.keys():
        if obj.startswith("camera_"):
            ccfg = getattr(env.unwrapped.scene.cfg, obj)
            cameras[obj.replace("camera_", "")] = {"height": ccfg.height, "width": ccfg.width}
    if not cameras:
        raise RuntimeError("No cameras in scene; the VLA dataset needs camera views.")

    robot_iface = LeRobotSO101Interface(
        device=device, port=None, id="generator", cameras=cameras,
        fps=30, kind="follower",
    )
    robot_iface.init_device()

    recorder = LeRobotRecorder(
        task_name=args_cli.task_name, repo_id=args_cli.repo_id, dataset_root=args_cli.repo_root,
        fps=30, device=device, cameras=cameras,
        save_mp4=args_cli.save_mp4, depth=args_cli.depth, instance_id_seg=args_cli.instance_id_seg,
    )
    recorder.init_dataset()

    ik = ArmIK(env)
    oracle = CubePickPlaceOracle(device=str(device))
    perturb = PerturbationSampler(device=str(device), enabled=args_cli.perturb, seed=args_cli.seed)

    actions = torch.zeros(env.action_space.shape, device=device)
    target_b = None
    saved = 0
    attempts = 0
    step = 0

    while simulation_app.is_running() and saved < args_cli.num_episodes:
        with torch.inference_mode():
            if target_b is None:
                tz = torch.tensor([TARGET_ZONE_POS], device=device)
                target_b = to_base_frame(robot, tz)
                oracle.reset()
                perturb.reset()

            # Optional cube perturbation (within camera view; XY only).
            shift = perturb.sample_cube_shift(step)
            if shift is not None:
                new_pose = cube.data.root_state_w[:, 0:7].clone()
                new_pose[0, 0:2] += shift[0:2]
                cube.write_root_pose_to_sim(new_pose, env_ids=torch.tensor([0], device=device))

            ee = ik.ee_pos_b()[0]
            cb = to_base_frame(robot, cube.data.root_pos_w)
            grasped = obs["subtask_terms"]["cube_grasped_obs"][0, 0].item() > 0.5
            goal, jaw, _done = oracle.compute(ee, cb, target_b, grasped)

            q_arm = ik.solve(goal.unsqueeze(0))[0]
            sim_action = torch.empty(6, device=device)
            sim_action[:5] = q_arm
            sim_action[5] = jaw
            sim_action = sim_action + perturb.sample_action_noise(num_joints=6)
            actions[0] = sim_action

            obs, _, terminated, truncated, _ = env.step(actions)
            step += 1

            # Record this frame (mirrors lerobot_agent, action source = oracle).
            real_action = robot_iface.get_raw_actions_from_radians(sim_action)
            joint_pos_obs = obs["policy"]["joint_pos_obs"][0]
            real_obs, vbuf, dbuf, sbuf = robot_iface.sim_to_real_dataset_processor(
                joint_pos_obs, obs["visual"]
            )
            recorder.push_frame_to_buffer(real_action, real_obs, vbuf, dbuf, sbuf)

            is_term = terminated.any().item()
            is_trunc = truncated.any().item()
            if is_term or is_trunc:
                attempts += 1
                if is_term and not is_trunc:
                    recorder.save_episode_now()
                    saved += 1
                    print(f"[GEN] SAVED episode {saved}/{args_cli.num_episodes} "
                          f"(attempt {attempts}, steps {step})")
                else:
                    recorder.cancel_episode_now()
                    print(f"[GEN] discarded failed attempt {attempts} "
                          f"(state={oracle.state}, steps {step})")
                obs, _ = env.reset()
                target_b = None
                step = 0
                if args_cli.max_attempts is not None and attempts >= args_cli.max_attempts:
                    print(f"[GEN] reached max_attempts={args_cli.max_attempts}; stopping.")
                    break

    print(f"[GEN] done: saved {saved} successful episodes in {attempts} attempts.")
    recorder.close()
    env.close()


if __name__ == "__main__":
    main()
    simulation_app.close()
