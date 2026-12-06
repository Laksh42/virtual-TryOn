"""Shared test helpers: a synthetic front-facing Pose, so validation logic is tested without the model."""

import numpy as np
import pytest

from pipeline import pose as P

W, H = 768, 1024


def build_pose(overrides_px: dict | None = None, world_z: dict | None = None, visibility: dict | None = None):
    """A front-facing person in a 768x1024 frame. 'left' = person's left = image right.

    Default: shoulders y=250, hips y=600, arms ~27 deg from the torso, hands by the hips.
    """
    px = np.zeros((33, 2))
    px[P.NOSE] = (384, 150)
    px[P.L_SHOULDER], px[P.R_SHOULDER] = (468, 250), (300, 250)
    px[P.L_HIP], px[P.R_HIP] = (450, 600), (318, 600)
    px[P.L_ELBOW], px[P.R_ELBOW] = (540, 410), (228, 410)
    px[P.L_WRIST], px[P.R_WRIST] = (580, 560), (188, 560)
    for i, wi in ((P.L_PINKY, P.L_WRIST), (P.L_INDEX, P.L_WRIST), (P.L_THUMB, P.L_WRIST),
                  (P.R_PINKY, P.R_WRIST), (P.R_INDEX, P.R_WRIST), (P.R_THUMB, P.R_WRIST)):
        px[i] = px[wi] + (0, 15)
    for i, xy in (overrides_px or {}).items():
        px[i] = xy

    world = np.zeros((33, 3))
    world[:, 0] = (px[:, 0] - W / 2) / 900  # ~metres; shoulders ~0.19 m apart
    world[:, 1] = (px[:, 1] - H / 2) / 900
    for i, z in (world_z or {}).items():
        world[i, 2] = z

    vis = np.full(33, 0.99)
    for i, v in (visibility or {}).items():
        vis[i] = v
    return P.Pose(xy_px=px, xy_norm=px / np.array([W, H]), visibility=vis, world=world)


@pytest.fixture
def make_pose():
    return build_pose


@pytest.fixture
def frame():
    return np.zeros((H, W, 3), dtype=np.uint8)
