# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Position-only differential-IK helper for the SO-101 arm (5 arm joints).

Returns absolute target joint angles (radians) for the arm joints, in the env
action order [Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll]. The gripper (Jaw)
is commanded separately by the oracle.
"""
import torch

from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
from isaaclab.utils.math import subtract_frame_transforms

ARM_JOINT_NAMES = ["Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll"]
EE_BODY_NAME = "gripper"


class ArmIK:
    def __init__(self, env):
        self.env = env.unwrapped
        self.device = self.env.device
        self.robot = self.env.scene["robot"]

        # Resolve joint/body ids, preserving the action-vector order.
        self.arm_joint_ids, _ = self.robot.find_joints(ARM_JOINT_NAMES, preserve_order=True)
        body_ids, _ = self.robot.find_bodies([EE_BODY_NAME], preserve_order=True)
        self.ee_body_idx = body_ids[0]
        # Fixed base: the Jacobian omits the (fixed) root body, so shift by 1.
        self.ee_jacobi_idx = self.ee_body_idx - 1

        cfg = DifferentialIKControllerCfg(
            command_type="position", use_relative_mode=False, ik_method="dls"
        )
        self.controller = DifferentialIKController(
            cfg, num_envs=self.env.num_envs, device=self.device
        )

    def ee_pos_b(self) -> torch.Tensor:
        """Current end-effector position in the robot base frame, shape (num_envs, 3)."""
        ee_pose_w = self.robot.data.body_state_w[:, self.ee_body_idx, 0:7]
        root_pose_w = self.robot.data.root_state_w[:, 0:7]
        pos_b, _ = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
        )
        return pos_b

    def solve(self, target_pos_b: torch.Tensor) -> torch.Tensor:
        """Return absolute arm-joint targets (num_envs, 5) for a base-frame position goal.

        Args:
            target_pos_b: desired EE position in the robot base frame, shape (num_envs, 3).
        """
        ee_pose_w = self.robot.data.body_state_w[:, self.ee_body_idx, 0:7]
        root_pose_w = self.robot.data.root_state_w[:, 0:7]
        ee_pos_b, ee_quat_b = subtract_frame_transforms(
            root_pose_w[:, 0:3], root_pose_w[:, 3:7], ee_pose_w[:, 0:3], ee_pose_w[:, 3:7]
        )
        jacobian = self.robot.root_physx_view.get_jacobians()[
            :, self.ee_jacobi_idx, :, self.arm_joint_ids
        ]
        joint_pos = self.robot.data.joint_pos[:, self.arm_joint_ids]

        self.controller.set_command(target_pos_b)
        return self.controller.compute(ee_pos_b, ee_quat_b, jacobian, joint_pos)
