# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-logic finite-state-machine oracle for SO-101 cube pick-and-place.

Single-environment. Operates on plain torch tensors and has no Isaac dependency,
so it is unit-testable in isolation. Given the current end-effector position and
the ground-truth cube and target positions (all in the robot base frame, metres),
it returns the next desired EE position, a jaw command, and a done flag.

Jaw commands are absolute Jaw-joint angles in SIM RADIANS. JAW_OPEN / JAW_CLOSED
are CALIBRATION constants — confirm/tune them at Gate 3 (the grasp gate).
"""
import torch


class CubePickPlaceOracle:
    # --- Calibration constants (tune at Gate 3) ---
    APPROACH_HEIGHT = 0.10   # m above the cube before descending
    LIFT_HEIGHT = 0.15       # m above the table while transporting
    PLACE_HEIGHT = 0.055     # m: EE height when releasing over the target
    GRASP_Z_OFFSET = 0.0     # m added to cube z for the grasp point
    POS_TOL = 0.015          # m: "reached" tolerance
    JAW_OPEN = 0.6           # rad (Jaw joint), gripper open  <-- CALIBRATE
    JAW_CLOSED = -0.15       # rad (Jaw joint), gripper closed <-- CALIBRATE
    GRASP_SETTLE_STEPS = 20  # steps to hold closed before lifting
    RELEASE_SETTLE_STEPS = 15

    STATES = (
        "APPROACH", "DESCEND", "GRASP", "LIFT", "MOVE", "PLACE", "RELEASE", "RETRACT", "DONE"
    )

    def __init__(self, device: str = "cpu"):
        self.device = device
        self.reset()

    def reset(self):
        self.state = "APPROACH"
        self._counter = 0

    def _reached(self, ee, goal) -> bool:
        return torch.linalg.vector_norm(ee - goal).item() < self.POS_TOL

    def _xy_reached(self, ee, goal) -> bool:
        return torch.linalg.vector_norm(ee[:2] - goal[:2]).item() < self.POS_TOL

    def compute(self, ee_pos, cube_pos, target_pos, is_grasped: bool):
        """Return (target_ee_pos (3,), jaw_cmd (float), done (bool)) for this step."""
        cube_pos = cube_pos.to(ee_pos.dtype)
        target_pos = target_pos.to(ee_pos.dtype)

        above_cube = cube_pos.clone()
        above_cube[2] = cube_pos[2] + self.APPROACH_HEIGHT
        grasp_pt = cube_pos.clone()
        grasp_pt[2] = cube_pos[2] + self.GRASP_Z_OFFSET
        lift_pt = cube_pos.clone()
        lift_pt[2] = self.LIFT_HEIGHT
        above_target = target_pos.clone()
        above_target[2] = self.LIFT_HEIGHT
        place_pt = target_pos.clone()
        place_pt[2] = self.PLACE_HEIGHT

        s = self.state
        if s == "APPROACH":
            goal, jaw = above_cube, self.JAW_OPEN
            if self._reached(ee_pos, above_cube):
                self.state = "DESCEND"
        elif s == "DESCEND":
            goal, jaw = grasp_pt, self.JAW_OPEN
            if self._reached(ee_pos, grasp_pt):
                self.state = "GRASP"
                self._counter = 0
        elif s == "GRASP":
            goal, jaw = grasp_pt, self.JAW_CLOSED
            self._counter += 1
            if is_grasped or self._counter >= self.GRASP_SETTLE_STEPS:
                self.state = "LIFT"
        elif s == "LIFT":
            goal, jaw = lift_pt, self.JAW_CLOSED
            if ee_pos[2].item() >= self.LIFT_HEIGHT - self.POS_TOL:
                self.state = "MOVE"
        elif s == "MOVE":
            goal, jaw = above_target, self.JAW_CLOSED
            if self._xy_reached(ee_pos, above_target):
                self.state = "PLACE"
        elif s == "PLACE":
            goal, jaw = place_pt, self.JAW_CLOSED
            if self._reached(ee_pos, place_pt):
                self.state = "RELEASE"
                self._counter = 0
        elif s == "RELEASE":
            goal, jaw = place_pt, self.JAW_OPEN
            self._counter += 1
            if self._counter >= self.RELEASE_SETTLE_STEPS:
                self.state = "RETRACT"
        elif s == "RETRACT":
            goal, jaw = above_target, self.JAW_OPEN
            if ee_pos[2].item() >= self.LIFT_HEIGHT - self.POS_TOL:
                self.state = "DONE"
        else:  # DONE
            goal, jaw = above_target, self.JAW_OPEN

        return goal, jaw, (self.state == "DONE")
