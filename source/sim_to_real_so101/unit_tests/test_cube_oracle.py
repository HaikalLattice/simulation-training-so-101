import importlib.util
import os

import torch

# Import the module by file path so no Isaac-dependent package __init__ runs.
_HERE = os.path.dirname(os.path.abspath(__file__))
_MOD = os.path.join(_HERE, "..", "utils", "cube_oracle.py")
_spec = importlib.util.spec_from_file_location("cube_oracle", _MOD)
cube_oracle = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cube_oracle)
CubePickPlaceOracle = cube_oracle.CubePickPlaceOracle


def _t(x):
    return torch.tensor(x, dtype=torch.float32)


def test_starts_in_approach_and_opens_gripper():
    o = CubePickPlaceOracle(device="cpu")
    cube = _t([0.23, -0.08, 0.05])
    target = _t([0.18, 0.08, 0.05])
    ee = _t([0.0, 0.0, 0.20])
    tgt_pos, jaw, done = o.compute(ee, cube, target, is_grasped=False)
    assert o.state == "APPROACH"
    assert jaw == o.JAW_OPEN
    # Approach target is above the cube.
    assert tgt_pos[2] > cube[2]
    assert not done


def test_progresses_to_grasp_when_above_then_at_cube():
    o = CubePickPlaceOracle(device="cpu")
    cube = _t([0.23, -0.08, 0.05])
    target = _t([0.18, 0.08, 0.05])
    # Place EE exactly at the approach point -> should advance to DESCEND.
    approach = cube.clone()
    approach[2] = cube[2] + o.APPROACH_HEIGHT
    o.compute(approach, cube, target, is_grasped=False)
    assert o.state == "DESCEND"
    # Now place EE at the cube grasp point -> should advance to GRASP.
    o.compute(cube, cube, target, is_grasped=False)
    assert o.state == "GRASP"


def test_full_sequence_reaches_done_and_releases():
    o = CubePickPlaceOracle(device="cpu")
    cube = _t([0.23, -0.08, 0.05])
    target = _t([0.18, 0.08, 0.05])

    # Drive the oracle by always teleporting the EE to whatever it asks for, and
    # report grasped once the gripper has closed.
    grasped = False
    ee = _t([0.0, 0.0, 0.2])
    for _ in range(2000):
        tgt, jaw, done = o.compute(ee, cube, target, is_grasped=grasped)
        ee = tgt.clone()
        grasped = jaw == o.JAW_CLOSED  # closing the gripper grasps the (co-located) cube
        if o.state in ("LIFT", "MOVE", "PLACE"):
            cube = ee.clone()  # cube follows the gripper while carried
        if done:
            break
    assert done
    assert o.state == "DONE"
    assert jaw == o.JAW_OPEN  # released at the end
