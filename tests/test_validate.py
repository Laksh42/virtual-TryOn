"""Validation gates: every rejection code is reachable and named; warn-vs-reject actions follow config."""

import dataclasses

import numpy as np
import pytest

from config_schema import load_config
from pipeline import pose as P
from pipeline.validate import REJECTION_CODES, validate


@pytest.fixture
def cfg():
    return load_config()


def run(frame, poses, cfg, **v_overrides):
    v = dataclasses.replace(cfg.validation, **v_overrides)
    return validate(frame, poses, v, cfg.models.pose.min_visibility)


def test_clean_front_pose_passes(frame, make_pose, cfg):
    r = run(frame, [make_pose()], cfg)
    assert r["passed"], r["detail"]
    assert r["rejection_code"] is None
    assert r["flags"] == []


def test_low_resolution_rejected_before_pose(cfg):
    small = np.zeros((cfg.validation.min_long_edge_px - 1, 100, 3), np.uint8)
    r = run(small, None, cfg)
    assert r["rejection_code"] == "RESOLUTION_TOO_LOW"
    assert str(cfg.validation.min_long_edge_px) in r["detail"]


def test_no_person(frame, cfg):
    assert run(frame, [], cfg)["rejection_code"] == "NO_PERSON_DETECTED"


def test_multiple_persons(frame, make_pose, cfg):
    r = run(frame, [make_pose(), make_pose()], cfg)
    assert r["rejection_code"] == "MULTIPLE_PERSONS"
    assert r["person_count"] == 2


def test_hip_far_out_of_frame_is_torso_occluded(frame, make_pose, cfg):
    pose = make_pose({P.L_HIP: (450, 1400), P.R_HIP: (318, 1400)})
    r = run(frame, [pose], cfg)
    assert r["rejection_code"] == "TORSO_OCCLUDED"
    assert "hip" in r["detail"]


def test_hip_just_below_frame_is_flagged_not_rejected(frame, make_pose, cfg):
    y = 1024 * (1 + cfg.validation.hip_below_frame_max_frac / 2)
    r = run(frame, [make_pose({P.L_HIP: (450, y), P.R_HIP: (318, y)})], cfg)
    assert r["passed"], r["detail"]
    assert "torso_cropped" in r["flags"]


def test_invisible_shoulder_is_torso_occluded(frame, make_pose, cfg):
    r = run(frame, [make_pose(visibility={P.L_SHOULDER: 0.05})], cfg)
    assert r["rejection_code"] == "TORSO_OCCLUDED"
    assert "left_shoulder" in r["detail"]


def test_turned_body_is_off_axis(frame, make_pose, cfg):
    z = {P.L_SHOULDER: 0.3, P.R_SHOULDER: -0.3, P.L_HIP: 0.3, P.R_HIP: -0.3}
    r = run(frame, [make_pose(world_z=z)], cfg)
    assert r["rejection_code"] == "POSE_OFF_AXIS"
    assert "max_torso_yaw_deg" in r["detail"]


def test_tilted_shoulders_are_off_axis(frame, make_pose, cfg):
    r = run(frame, [make_pose({P.L_SHOULDER: (468, 330)})], cfg)
    assert r["rejection_code"] == "POSE_OFF_AXIS"
    assert "max_shoulder_tilt_deg" in r["detail"]


CROSSED = {P.L_ELBOW: (500, 430), P.L_WRIST: (320, 440), P.R_ELBOW: (268, 450), P.R_WRIST: (448, 440)}


def test_arms_crossed_is_torso_occluded(frame, make_pose, cfg):
    r = run(frame, [make_pose(CROSSED)], cfg)
    assert r["rejection_code"] == "TORSO_OCCLUDED"
    assert "forearm" in r["detail"]


def test_one_forearm_across_torso_is_flagged_only(frame, make_pose, cfg):
    one = {k: v for k, v in CROSSED.items() if k in (P.L_ELBOW, P.L_WRIST)}
    r = run(frame, [make_pose(one)], cfg)
    assert r["passed"], r["detail"]
    assert "forearm_on_torso" in r["flags"]


def test_hidden_forearm_is_not_judged(frame, make_pose, cfg):
    r = run(frame, [make_pose(CROSSED, visibility={P.R_WRIST: 0.05})], cfg)
    assert r["passed"], r["detail"]  # only one visible forearm across the torso
    assert "forearm_on_torso" in r["flags"]


ARMS_DOWN = {P.L_ELBOW: (480, 420), P.L_WRIST: (482, 580), P.R_ELBOW: (288, 420), P.R_WRIST: (286, 580)}
ARM_RAISED = {P.L_ELBOW: (600, 160), P.L_WRIST: (560, 60)}


def test_arms_close_warns_by_default(frame, make_pose, cfg):
    r = run(frame, [make_pose(ARMS_DOWN)], cfg, arms_close_action="warn")
    assert r["passed"]
    assert "arms_close" in r["flags"]


def test_arms_close_rejects_when_configured(frame, make_pose, cfg):
    r = run(frame, [make_pose(ARMS_DOWN)], cfg, arms_close_action="reject")
    assert r["rejection_code"] == "ARMS_TOO_CLOSE"
    assert "arm_torso_angle_min_deg" in r["detail"]


def test_arm_raised_warns_or_rejects(frame, make_pose, cfg):
    warn = run(frame, [make_pose(ARM_RAISED)], cfg, arms_wide_action="warn")
    assert warn["passed"] and "arms_raised" in warn["flags"]
    reject = run(frame, [make_pose(ARM_RAISED)], cfg, arms_wide_action="reject")
    assert reject["rejection_code"] == "POSE_OFF_AXIS"
    assert "arm_torso_angle_max_deg" in reject["detail"]


def test_hidden_arm_flagged(frame, make_pose, cfg):
    r = run(frame, [make_pose(visibility={P.R_ELBOW: 0.05})], cfg)
    assert r["passed"]
    assert "arm_not_visible" in r["flags"]


def test_every_rejection_code_is_reachable(frame, make_pose, cfg):
    small = np.zeros((10, 10, 3), np.uint8)
    seen = {
        run(small, None, cfg)["rejection_code"],
        run(frame, [], cfg)["rejection_code"],
        run(frame, [make_pose(), make_pose()], cfg)["rejection_code"],
        run(frame, [make_pose(CROSSED)], cfg)["rejection_code"],
        run(frame, [make_pose({P.L_SHOULDER: (468, 330)})], cfg)["rejection_code"],
        run(frame, [make_pose(ARMS_DOWN)], cfg, arms_close_action="reject")["rejection_code"],
    }
    assert seen == set(REJECTION_CODES)


def test_result_is_json_serialisable(frame, make_pose, cfg):
    import json
    json.dumps(run(frame, [make_pose()], cfg))
