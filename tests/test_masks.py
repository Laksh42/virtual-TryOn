"""Mask construction: set relations, protection, stray-piece rule, geometry from config constants."""

import dataclasses

import numpy as np
import pytest

from config_schema import load_config
from pipeline import masks as M
from pipeline import pose as P

BG, UPPER, PANTS, FACE, HAIR, LARM, RARM = 0, 4, 6, 11, 2, 14, 15


@pytest.fixture
def cfg():
    return load_config()


@pytest.fixture
def scene(make_pose):
    """768x1024 person: shirt block on the torso, pants below, arms hanging beside, face above."""
    pose = make_pose()
    labels = np.zeros((1024, 768), np.uint8)
    labels[240:620, 290:480] = UPPER          # shirt
    labels[620:1024, 300:470] = PANTS         # pants
    labels[90:230, 340:430] = FACE            # face
    labels[250:600, 488:600] = LARM           # left arm (image right), separated from the torso by a gap
    labels[250:600, 170:282] = RARM           # right arm (image left)
    return labels, pose


def build(cfg, labels, pose, **mask_overrides):
    mask_cfg = dataclasses.replace(cfg.mask, **mask_overrides)
    return M.build_masks(labels, pose, mask_cfg, cfg.categories["tshirt_short_sleeve"], cfg.models.parse)


def test_m_old_is_the_garment_labels(cfg, scene):
    labels, pose = scene
    m = build(cfg, labels, pose)
    assert (m["m_old"] == (labels == UPPER)).all()


def test_m_edit_covers_old_garment_except_protected(cfg, scene):
    labels, pose = scene
    m = build(cfg, labels, pose)
    assert not (m["m_old_clean"] & ~m["m_edit"] & ~m["protected"]).any()
    assert m["summary"]["m_old_not_in_edit_px"] == 0


def test_m_edit_covers_new_garment_except_protected(cfg, scene):
    labels, pose = scene
    m = build(cfg, labels, pose)
    assert not (m["m_new"] & ~m["m_edit"] & ~m["protected"]).any()


def test_protected_pixels_never_in_m_edit(cfg, scene):
    labels, pose = scene
    m = build(cfg, labels, pose)
    assert not (m["m_edit"] & m["protected"]).any()
    assert not (m["m_edit"] & (labels == FACE)).any()


def test_forearm_protected_upper_arm_not(cfg, scene, make_pose):
    labels, pose = scene
    m = build(cfg, labels, pose)
    elbow_y = int(pose.xy_px[P.L_ELBOW][1])
    left_arm = labels == LARM
    below = left_arm.copy()
    below[:elbow_y + 20] = False
    above = left_arm.copy()
    above[elbow_y - 60:] = False
    assert m["protected"][below].mean() > 0.9    # forearm/hand region copied from source
    assert m["protected"][above].mean() < 0.1    # upper arm (sleeve area) stays editable
    off = build(cfg, labels, pose, protect_hands_forearms=False)
    assert not (off["protected"] & left_arm).any()


def test_torso_width_takes_run_nearest_centre_not_arms(cfg, scene):
    labels, pose = scene
    labels = labels.copy()
    labels[250:600, 482:488] = UPPER  # bridge the gap so arm-adjacent pixels touch the torso run
    new, _ = M.m_new(labels, pose, cfg.categories["tshirt_short_sleeve"], [0], [LARM, RARM])
    row = 450
    xs = np.flatnonzero(new[row])
    sleeve_free = xs[(xs > 250) & (xs < 520)]
    assert sleeve_free.min() >= 285 and sleeve_free.max() <= 490  # torso only, arm columns excluded


def test_hem_and_neck_follow_category_constants(cfg, scene):
    labels, pose = scene
    cat = cfg.categories["tshirt_short_sleeve"]
    _, geo = M.m_new(labels, pose, cat, [0], [LARM, RARM])
    shoulder_y, hip_y = 250, 600
    assert geo["hem_y"] == pytest.approx(shoulder_y + cat.hem_frac_shoulder_to_hip * (hip_y - shoulder_y), abs=0.2)
    sw = geo["shoulder_width_px"]
    assert geo["neckline_bottom_y"] == pytest.approx(shoulder_y + cat.collar_offset_frac * sw, abs=0.2)
    deeper = dataclasses.replace(cat, hem_frac_shoulder_to_hip=cat.hem_frac_shoulder_to_hip + 0.1)
    _, geo2 = M.m_new(labels, pose, deeper, [0], [LARM, RARM])
    assert geo2["hem_y"] > geo["hem_y"]


def test_sleeve_opening_is_perpendicular_to_arm(cfg, scene):
    labels, pose = scene
    _, geo = M.m_new(labels, pose, cfg.categories["tshirt_short_sleeve"], [0], [LARM, RARM])
    a, b = (np.array(p) for p in geo["sleeves"]["left"]["opening_px"])
    arm = pose.xy_px[P.L_ELBOW] - pose.xy_px[P.L_SHOULDER]
    cos = abs(np.dot(b - a, arm)) / (np.linalg.norm(b - a) * np.linalg.norm(arm))
    assert cos < 1e-3  # opening coords are stored rounded to 0.1 px


def test_stray_fragment_on_pants_dropped_split_piece_kept(cfg, scene):
    labels, pose = scene
    labels = labels.copy()
    labels[900:940, 380:410] = UPPER   # fragment inside the pants -> stray
    labels[560:610, 140:165] = UPPER   # piece beyond the right arm, bordered by background/arm -> real
    m = build(cfg, labels, pose)
    assert not m["m_old_clean"][900:940, 380:410].any()
    assert m["m_old_clean"][560:610, 140:165].all()
    assert len(m["summary"]["stray_pieces_dropped"]) == 1
    assert m["summary"]["stray_pieces_dropped"][0]["lower_garment_border"] >= cfg.mask.stray_lower_border_frac


def test_dilation_scales_with_resolution(cfg, scene, make_pose):
    labels, pose = scene
    m1 = build(cfg, labels, pose)
    big = np.repeat(np.repeat(labels, 2, axis=0), 2, axis=1)
    pose2 = P.Pose(xy_px=pose.xy_px * 2, xy_norm=pose.xy_norm, visibility=pose.visibility, world=pose.world)
    m2 = build(cfg, big, pose2)
    assert m2["summary"]["dilate_px"] == pytest.approx(2 * m1["summary"]["dilate_px"], abs=1)
    assert m2["summary"]["px_frac"]["m_edit"] == pytest.approx(m1["summary"]["px_frac"]["m_edit"], abs=0.01)


def test_overlays_render(cfg, scene):
    labels, pose = scene
    m = build(cfg, labels, pose)
    image = np.full((1024, 768, 3), 128, np.uint8)
    ov = M.mask_overlays(image, m)
    assert set(ov) == {"04_mask_old.png", "04_mask_new.png", "04_mask_edit.png", "_combined"}
    assert all(v.shape == image.shape for v in ov.values())


def test_neck_skin_inside_new_garment_is_editable_face_above_collar_is_not(cfg, scene):
    labels, pose = scene
    labels = labels.copy()
    labels[250:330, 360:410] = FACE   # scoop-neck source: "Face" label runs down onto the chest
    m = build(cfg, labels, pose)
    chest = (labels == FACE) & m["m_new"]
    assert chest.any()
    assert m["m_edit"][chest].all()             # new garment may cover the chest skin
    head = labels == FACE
    head[240:] = False                          # face proper, above the garment top
    assert not m["m_edit"][head].any()          # still copied from source
    hair = np.zeros_like(labels, bool)
    labels[260:300, 300:330] = HAIR             # hair lying over the shirt stays protected even inside M_new
    m2 = build(cfg, labels, pose)
    assert not m2["m_edit"][labels == HAIR].any()
