"""Input validation gates and rejection codes.

Every rejection names its cause (one code from REJECTION_CODES plus a human-readable detail).
Every threshold comes from config.yaml `validation:` (and `models.pose.min_visibility`).

Order of checks (first failure wins):
  1. RESOLUTION_TOO_LOW   long edge < validation.min_long_edge_px            (before pose: cheap)
  2. NO_PERSON_DETECTED   pose model found nobody
  3. MULTIPLE_PERSONS     more than validation.max_persons people
  4. TORSO_OCCLUDED       require_full_torso and a shoulder/hip is not visible or outside the frame
                          (hips may sit up to hip_below_frame_max_frac below the bottom edge: flag torso_cropped)
  5. POSE_OFF_AXIS        torso yaw > max_torso_yaw_deg, or shoulder tilt > max_shoulder_tilt_deg
  6. TORSO_OCCLUDED       >= forearms_on_torso_reject_count forearms lying across the torso (arms crossed).
                          A forearm "lies across" when >= forearm_on_torso_min_frac of the elbow->wrist segment is
                          inside the inner torso polygon. Hands resting on the opposite upper arm (crossed arms)
                          sit at the torso edge, so the forearm, not the hand, is what is tested.
  7. ARMS_TOO_CLOSE       an arm below arm_torso_angle_min_deg      (only if arms_close_action = reject)
     POSE_OFF_AXIS        an arm above arm_torso_angle_max_deg      (only if arms_wide_action = reject)
Non-fatal findings are returned as flags: arms_close, arms_raised, forearm_on_torso, arm_not_visible,
torso_cropped (D-002).
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from pipeline.pose import L_ELBOW, L_HIP, L_SHOULDER, L_WRIST, R_ELBOW, R_HIP, R_SHOULDER, R_WRIST, TORSO, Pose

REJECTION_CODES = (
    "ARMS_TOO_CLOSE",
    "TORSO_OCCLUDED",
    "RESOLUTION_TOO_LOW",
    "POSE_OFF_AXIS",
    "NO_PERSON_DETECTED",
    "MULTIPLE_PERSONS",
)

SIDES = {
    "left": dict(shoulder=L_SHOULDER, elbow=L_ELBOW, hip=L_HIP, wrist=L_WRIST),
    "right": dict(shoulder=R_SHOULDER, elbow=R_ELBOW, hip=R_HIP, wrist=R_WRIST),
}
FOREARM_SAMPLES = 21  # points sampled along elbow->wrist; resolution of the fraction, not a tunable


def _angle_between(v1: np.ndarray, v2: np.ndarray) -> float:
    cos = float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)))
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def inner_torso_polygon(pose: Pose, inner_frac: float) -> np.ndarray:
    """Shoulder-hip quadrilateral, each edge shrunk horizontally toward its midpoint by inner_frac."""
    ls, rs, rh, lh = (pose.xy_px[i] for i in TORSO)
    top_mid, bot_mid = (ls + rs) / 2, (lh + rh) / 2
    shrink = lambda p, m: m + inner_frac * (p - m)  # noqa: E731
    return np.array([shrink(ls, top_mid), shrink(rs, top_mid), shrink(rh, bot_mid), shrink(lh, bot_mid)],
                    dtype=np.float32)


def measure(pose: Pose, min_visibility: float, inner_frac: float, hip_below_frame_max_frac: float) -> dict:
    """Geometry used by the gates. Angles in degrees; None where a landmark is not visible."""
    m: dict = {}
    vis = pose.visibility
    names = ("left_shoulder", "right_shoulder", "right_hip", "left_hip")
    torso_vis = {name: float(vis[i]) for name, i in zip(names, TORSO)}
    m["torso_visibility"] = torso_vis
    m["torso_missing"] = [k for k, v in torso_vis.items() if v < min_visibility]
    m["torso_out_of_frame"], m["torso_cropped"] = [], []
    for name, i in zip(names, TORSO):
        x, y = pose.xy_norm[i]
        if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
            continue
        if name.endswith("hip") and 0.0 <= x <= 1.0 and 1.0 < y <= 1.0 + hip_below_frame_max_frac:
            m["torso_cropped"].append(name)  # hips just below the bottom edge: tight dataset crop, acceptable
        else:
            m["torso_out_of_frame"].append(name)

    # Yaw: how far the body is turned from the camera, from metric 3-D shoulders and hips.
    yaws = []
    for a, b in ((L_SHOULDER, R_SHOULDER), (L_HIP, R_HIP)):
        d = pose.world[a] - pose.world[b]
        yaws.append(math.degrees(math.atan2(abs(d[2]), abs(d[0]) + 1e-9)))
    m["torso_yaw_deg"] = float(np.mean(yaws))

    d = pose.xy_px[L_SHOULDER] - pose.xy_px[R_SHOULDER]
    m["shoulder_tilt_deg"] = math.degrees(math.atan2(abs(d[1]), abs(d[0]) + 1e-9))
    m["shoulder_width_px"] = float(np.linalg.norm(d))

    poly = inner_torso_polygon(pose, inner_frac)
    m["arm_torso_angle_deg"] = {}
    m["forearm_on_torso_frac"] = {}
    for side, idx in SIDES.items():
        s, e, h = pose.xy_px[idx["shoulder"]], pose.xy_px[idx["elbow"]], pose.xy_px[idx["hip"]]
        if min(vis[idx["shoulder"]], vis[idx["elbow"]], vis[idx["hip"]]) < min_visibility:
            m["arm_torso_angle_deg"][side] = None
        else:
            m["arm_torso_angle_deg"][side] = _angle_between(e - s, h - s)
        if min(vis[idx["elbow"]], vis[idx["wrist"]]) < min_visibility:
            m["forearm_on_torso_frac"][side] = None  # hidden arm: position is a guess, do not judge it
        else:
            w = pose.xy_px[idx["wrist"]]
            pts = [e + t * (w - e) for t in np.linspace(0.0, 1.0, FOREARM_SAMPLES)]
            inside = [cv2.pointPolygonTest(poly, (float(p[0]), float(p[1])), False) >= 0 for p in pts]
            m["forearm_on_torso_frac"][side] = float(np.mean(inside))
    return m


def _reject(code: str, detail: str, flags: list, measurements: dict, person_count) -> dict:
    assert code in REJECTION_CODES, code
    return dict(passed=False, rejection_code=code, detail=detail, flags=flags,
                measurements=measurements, person_count=person_count)


def validate(image: np.ndarray, poses: list[Pose] | None, v, min_visibility: float) -> dict:
    """Run all gates. `v` is cfg.validation. `poses` may be None only if resolution fails first.

    Returns a JSON-serialisable dict:
      passed, rejection_code (None if passed), detail, flags, measurements, person_count
    """
    h, w = image.shape[:2]
    measurements: dict = {"image_wh": [w, h]}
    flags: list[str] = []

    if max(h, w) < v.min_long_edge_px:
        return _reject("RESOLUTION_TOO_LOW", f"long edge {max(h, w)} px < min_long_edge_px {v.min_long_edge_px}",
                       flags, measurements, None)

    n = len(poses or [])
    if n == 0:
        return _reject("NO_PERSON_DETECTED", "pose model found no person", flags, measurements, 0)
    if n > v.max_persons:
        return _reject("MULTIPLE_PERSONS", f"{n} people detected, max_persons is {v.max_persons}",
                       flags, measurements, n)

    m = measure(poses[0], min_visibility, v.torso_inner_frac, v.hip_below_frame_max_frac)
    measurements.update(m)
    if m["torso_cropped"]:
        flags.append("torso_cropped")

    if v.require_full_torso and (m["torso_missing"] or m["torso_out_of_frame"]):
        parts = sorted(set(m["torso_missing"]) | set(m["torso_out_of_frame"]))
        return _reject("TORSO_OCCLUDED", f"torso landmarks not visible / out of frame: {', '.join(parts)}",
                       flags, measurements, n)

    if m["torso_yaw_deg"] > v.max_torso_yaw_deg:
        return _reject("POSE_OFF_AXIS", f"torso turned {m['torso_yaw_deg']:.1f} deg > max_torso_yaw_deg "
                       f"{v.max_torso_yaw_deg}", flags, measurements, n)
    if m["shoulder_tilt_deg"] > v.max_shoulder_tilt_deg:
        return _reject("POSE_OFF_AXIS", f"shoulders tilted {m['shoulder_tilt_deg']:.1f} deg > "
                       f"max_shoulder_tilt_deg {v.max_shoulder_tilt_deg}", flags, measurements, n)

    across = [s for s, f in m["forearm_on_torso_frac"].items() if f is not None and f >= v.forearm_on_torso_min_frac]
    if len(across) >= v.forearms_on_torso_reject_count:
        return _reject("TORSO_OCCLUDED", f"{len(across)} forearm(s) across the torso ({', '.join(across)}), e.g. arms "
                       f"crossed; forearms_on_torso_reject_count is {v.forearms_on_torso_reject_count}",
                       flags, measurements, n)
    if across:
        flags.append("forearm_on_torso")

    for side, angle in m["arm_torso_angle_deg"].items():
        if angle is None:
            if "arm_not_visible" not in flags:
                flags.append("arm_not_visible")
            continue
        if angle < v.arm_torso_angle_min_deg:
            if v.arms_close_action == "reject":
                return _reject("ARMS_TOO_CLOSE", f"{side} arm {angle:.1f} deg from torso < arm_torso_angle_min_deg "
                               f"{v.arm_torso_angle_min_deg}", flags, measurements, n)
            if "arms_close" not in flags:
                flags.append("arms_close")
        elif angle > v.arm_torso_angle_max_deg:
            if v.arms_wide_action == "reject":
                return _reject("POSE_OFF_AXIS", f"{side} arm {angle:.1f} deg from torso > arm_torso_angle_max_deg "
                               f"{v.arm_torso_angle_max_deg}", flags, measurements, n)
            if "arms_raised" not in flags:
                flags.append("arms_raised")

    return dict(passed=True, rejection_code=None, detail="ok", flags=flags, measurements=measurements,
                person_count=n)
