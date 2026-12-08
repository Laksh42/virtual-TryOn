"""Colour match, feather, hard composite — the preservation invariant (CLAUDE.md §9).

    generate inside M_edit
    hard-composite source pixels everywhere outside M_edit
    feather 3-5 px at the boundary (INSIDE M_edit, so outside stays exactly source)
    ASSERT: pixel_diff(output, source) outside M_edit == 0

Preservation is structural: after blending, every pixel outside M_edit is explicitly copied from the
source, and check_preservation() verifies it on every run. Never weaken this to hide a seam; colour
matching (Phase 6) pays for the seam instead.
"""

from __future__ import annotations

import cv2
import numpy as np


class PreservationError(AssertionError):
    """A pixel outside M_edit differs from the source. The composite is broken (failure mode #7)."""


def feather_alpha(m_edit: np.ndarray, feather_px: int) -> np.ndarray:
    """float32 alpha in [0, 1]: 0 outside M_edit, ramping to 1 over feather_px pixels INSIDE M_edit.

    The ramp lies entirely inside M_edit, so the feather can never touch a pixel outside it.
    """
    inside = m_edit.astype(np.uint8)
    if feather_px <= 0:
        return inside.astype(np.float32)
    dist = cv2.distanceTransform(inside, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)  # 0 outside, distance to edge inside
    alpha = np.clip(dist / float(feather_px), 0.0, 1.0).astype(np.float32)
    alpha[~m_edit] = 0.0
    return alpha


def colour_match(generated: np.ndarray, source: np.ndarray, m_edit: np.ndarray, cm_cfg,
                 provider: str) -> tuple[np.ndarray, dict]:
    """Match the generated region's exposure/colour to the source surroundings (Phase 6).

    Identity until Phase 6, and ALWAYS identity for the null generator (D-010): with the source pasted back
    there is nothing to match, and any change would break the byte-identical check.
    """
    if provider == "null" or not cm_cfg.enabled:
        return generated, {"applied": False, "reason": "null generator" if provider == "null" else "disabled"}
    return generated, {"applied": False, "reason": "not built yet (Phase 6)"}


def composite(source: np.ndarray, generated: np.ndarray, m_edit: np.ndarray, feather_px: int) -> np.ndarray:
    """Blend generated into source inside M_edit with an inner feather; outside M_edit is copied verbatim."""
    if source.shape != generated.shape:
        raise ValueError(f"generated image {generated.shape} must match source {source.shape}")
    if m_edit.shape != source.shape[:2] or m_edit.dtype != bool:
        raise ValueError("m_edit must be a boolean (H, W) mask matching the source")
    alpha = feather_alpha(m_edit, feather_px)[..., None]
    src = source.astype(np.float32)
    # source + alpha * (generated - source): exactly source wherever generated == source or alpha == 0.
    out = np.rint(src + alpha * (generated.astype(np.float32) - src))
    out = np.clip(out, 0, 255).astype(np.uint8)
    out[~m_edit] = source[~m_edit]  # structural guarantee, independent of the float arithmetic above
    return out


def check_preservation(output: np.ndarray, source: np.ndarray, m_edit: np.ndarray) -> dict:
    """Verify pixel_diff(output, source) outside M_edit == 0. Raises PreservationError if not."""
    outside = ~m_edit
    diff = np.abs(output.astype(np.int16) - source.astype(np.int16))[outside]
    changed = int(np.count_nonzero(diff.max(axis=-1))) if diff.size else 0
    result = {"outside_edit_px": int(outside.sum()), "outside_edit_changed_px": changed,
              "outside_edit_max_abs_diff": int(diff.max()) if diff.size else 0}
    if changed:
        raise PreservationError(f"{changed} pixel(s) outside M_edit differ from the source "
                                f"(max abs diff {result['outside_edit_max_abs_diff']})")
    return result
