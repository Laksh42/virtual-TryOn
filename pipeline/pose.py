"""Pose wrapper: MediaPipe Pose Landmarker (Tasks API), CPU, image mode.

detect_poses() returns every detected person as a Pose with 33 landmarks:
  xy_px      (33, 2) pixel coordinates in the input image (may fall outside the frame)
  xy_norm    (33, 2) normalised [0, 1] coordinates (outside [0, 1] = off-frame)
  visibility (33,)   MediaPipe visibility score
  world      (33, 3) metric 3-D coordinates, hip-centred (x right, y down, z toward camera is negative)

Landmark indices are fixed by the MediaPipe model (not tunables):
https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
Phase 2 adds the keypoint overlay.
"""

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# MediaPipe pose landmark indices ("left" = the person's left, which is image-right for a front view).
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_ELBOW, R_ELBOW = 13, 14
L_WRIST, R_WRIST = 15, 16
L_PINKY, R_PINKY = 17, 18
L_INDEX, R_INDEX = 19, 20
L_THUMB, R_THUMB = 21, 22
L_HIP, R_HIP = 23, 24

TORSO = (L_SHOULDER, R_SHOULDER, R_HIP, L_HIP)

# Silence MediaPipe/TFLite C++ info logging (set before mediapipe is imported).
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


@dataclass
class Pose:
    xy_px: np.ndarray
    xy_norm: np.ndarray
    visibility: np.ndarray
    world: np.ndarray


def ensure_model(model_path: Path, model_url: str) -> Path:
    """Download the .task model file to model_path if it is not there yet (models/ is gitignored)."""
    model_path = Path(model_path)
    if model_path.is_file():
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = model_path.with_suffix(model_path.suffix + ".part")
    print(f"downloading pose model -> {model_path}")
    urllib.request.urlretrieve(model_url, tmp)
    tmp.rename(model_path)
    return model_path


def load_landmarker(model_path: Path, num_poses: int, min_detection_confidence: float):
    """Create a PoseLandmarker. Reuse the returned object across images (batch)."""
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=num_poses,
        min_pose_detection_confidence=min_detection_confidence,
        min_pose_presence_confidence=min_detection_confidence,
    )
    return vision.PoseLandmarker.create_from_options(options)


def detect_poses(landmarker, image: np.ndarray) -> list[Pose]:
    """Run pose detection on an RGB uint8 image. Returns [] when no person is found."""
    import mediapipe as mp

    h, w = image.shape[:2]
    result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image)))
    poses = []
    for lms, world in zip(result.pose_landmarks, result.pose_world_landmarks):
        xy_norm = np.array([[lm.x, lm.y] for lm in lms], dtype=np.float64)
        poses.append(Pose(
            xy_px=xy_norm * np.array([w, h], dtype=np.float64),
            xy_norm=xy_norm,
            visibility=np.array([lm.visibility for lm in lms], dtype=np.float64),
            world=np.array([[lm.x, lm.y, lm.z] for lm in world], dtype=np.float64),
        ))
    return poses


# ---------------------------------------------------------------- debug overlay

SKELETON = [  # upper-body connections drawn in the overlay
    (L_SHOULDER, R_SHOULDER), (L_SHOULDER, L_ELBOW), (L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW), (R_ELBOW, R_WRIST),
    (L_SHOULDER, L_HIP), (R_SHOULDER, R_HIP), (L_HIP, R_HIP), (L_WRIST, L_INDEX), (R_WRIST, R_INDEX),
]
VISIBLE_COLOUR, HIDDEN_COLOUR, LINE_COLOUR, TORSO_COLOUR = (0, 220, 0), (255, 0, 0), (255, 255, 255), (255, 200, 0)


def pose_overlay(image, pose: Pose, min_visibility: float, torso_polygon=None, measurements: dict | None = None):
    """Keypoints (green = visible, red = below min_visibility), upper-body skeleton, inner torso polygon
    used by the occlusion check, and the measured arm angles. Display-only colours."""
    import cv2

    out = image.copy()
    h = image.shape[0]
    t = max(1, round(h / 350))
    r = max(3, round(h / 180))
    pt = lambda i: tuple(int(round(v)) for v in pose.xy_px[i])  # noqa: E731
    if torso_polygon is not None:
        cv2.polylines(out, [np.round(torso_polygon).astype(np.int32)], True, TORSO_COLOUR, t, cv2.LINE_AA)
    for a, b in SKELETON:
        cv2.line(out, pt(a), pt(b), LINE_COLOUR, t + 1, cv2.LINE_AA)
    for i in range(len(pose.xy_px)):
        colour = VISIBLE_COLOUR if pose.visibility[i] >= min_visibility else HIDDEN_COLOUR
        cv2.circle(out, pt(i), r, colour, -1, cv2.LINE_AA)
        cv2.circle(out, pt(i), r, (0, 0, 0), 1, cv2.LINE_AA)
    if measurements:
        scale = h / 1400
        lines = []
        for side, angle in (measurements.get("arm_torso_angle_deg") or {}).items():
            lines.append(f"{side} arm {'hidden' if angle is None else f'{angle:.0f} deg'}")
        if measurements.get("torso_yaw_deg") is not None:
            lines.append(f"yaw {measurements['torso_yaw_deg']:.0f}  tilt {measurements['shoulder_tilt_deg']:.0f}")
        for k, text in enumerate(lines):
            y = round((k + 1) * 34 * scale) + 8
            cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), t + 2, cv2.LINE_AA)
            cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), t, cv2.LINE_AA)
    return out
