import importlib.util
import os

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_MOD = os.path.join(_HERE, "..", "utils", "perturbations.py")
_spec = importlib.util.spec_from_file_location("perturbations", _MOD)
perturbations = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(perturbations)
PerturbationSampler = perturbations.PerturbationSampler


def test_disabled_sampler_never_perturbs():
    s = PerturbationSampler(device="cpu", enabled=False, seed=0)
    for _ in range(50):
        assert s.sample_cube_shift(step=10) is None
        noise = s.sample_action_noise(num_joints=6)
        assert torch.count_nonzero(noise) == 0


def test_cube_shift_is_bounded_when_enabled():
    s = PerturbationSampler(device="cpu", enabled=True, seed=0,
                            cube_shift_prob=1.0, cube_shift_max=0.02)
    shifts = [s.sample_cube_shift(step=40) for _ in range(100)]
    shifts = [x for x in shifts if x is not None]
    assert len(shifts) > 0
    for sh in shifts:
        assert sh.shape == (3,)
        assert abs(sh[0].item()) <= 0.02 and abs(sh[1].item()) <= 0.02
        assert sh[2].item() == 0.0  # XY only


def test_action_noise_bounded():
    s = PerturbationSampler(device="cpu", enabled=True, seed=0, action_noise_std=0.01)
    n = s.sample_action_noise(num_joints=6)
    assert n.shape == (6,)
    assert torch.all(torch.abs(n) <= 0.05)  # clamped to 5*std
