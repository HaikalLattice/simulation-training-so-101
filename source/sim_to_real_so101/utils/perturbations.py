# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pure-logic perturbation sampler for robustness-oriented demo generation.

No Isaac dependency. Produces bounded mid-episode cube XY displacements and bounded
additive joint-action noise. The generation script applies whatever this returns.
"""
import torch


class PerturbationSampler:
    def __init__(
        self,
        device: str = "cpu",
        enabled: bool = True,
        seed: int = 0,
        cube_shift_prob: float = 0.4,
        cube_shift_max: float = 0.02,
        cube_shift_window: tuple[int, int] = (30, 120),
        action_noise_std: float = 0.005,
    ):
        self.device = device
        self.enabled = enabled
        self.cube_shift_prob = cube_shift_prob
        self.cube_shift_max = cube_shift_max
        self.cube_shift_window = cube_shift_window
        self.action_noise_std = action_noise_std
        self._gen = torch.Generator(device="cpu")
        self._gen.manual_seed(seed)
        self._fired_this_episode = False

    def reset(self):
        self._fired_this_episode = False

    def sample_cube_shift(self, step: int):
        """Return a (3,) XY cube displacement to apply this step, or None.

        Fires at most once per episode, within the configured step window.
        """
        if not self.enabled or self._fired_this_episode:
            return None
        lo, hi = self.cube_shift_window
        if not (lo <= step <= hi):
            return None
        if torch.rand(1, generator=self._gen).item() > self.cube_shift_prob:
            return None
        self._fired_this_episode = True
        xy = (torch.rand(2, generator=self._gen) * 2 - 1) * self.cube_shift_max
        return torch.tensor([xy[0].item(), xy[1].item(), 0.0], device=self.device)

    def sample_action_noise(self, num_joints: int = 6):
        """Return bounded additive joint noise (num_joints,) in sim radians."""
        if not self.enabled or self.action_noise_std <= 0.0:
            return torch.zeros(num_joints, device=self.device)
        noise = torch.randn(num_joints, generator=self._gen) * self.action_noise_std
        noise = torch.clamp(noise, -5 * self.action_noise_std, 5 * self.action_noise_std)
        return noise.to(self.device)
