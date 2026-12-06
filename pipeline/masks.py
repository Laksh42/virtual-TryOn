"""M_old, M_new, M_edit construction (CLAUDE.md §8). Plain set operations; no learning.

  M_old       = parsed upper-garment region (models.parse.garment_label_ids)
  M_new       = predicted new-garment extent from pose keypoints + category constants:
                  torso band (shoulder line -> hem) whose width per row comes from the body silhouette,
                  + two sleeves (perpendicular openings) - neck opening
  M_old_clean = M_old minus stray fragments: pieces mostly outside M_new AND mostly bordered by lower-garment
                labels (e.g. patterned shorts read as shirt). Pieces split off by hair or an arm are kept (D-024)
  protected   = hair labels; face/neck-skin labels ABOVE the new collar line (outside M_new);
                forearm/hand pixels (copied from source, CLAUDE.md §8)
  M_edit      = dilate(M_old_clean | M_new) - protected

Every constant comes from config (`categories.<category>`, `mask`, `models.parse`). Sizes are fractions of
the shoulder width SW so they scale with resolution (D-007).

Torso width: rows are scanned between the garment top and the hem; in each row the foreground run
NEAREST THE TORSO CENTRE is taken (not the widest run), so arms are not swallowed. This is the mechanism
from the owner's phase1_body_measurements.py prior art; the foreground excludes arm labels.
"""

from __future__ import annotations

import cv2
import numpy as np

from pipeline.pose import L_ELBOW, L_HIP, L_SHOULDER, L_WRIST, R_ELBOW, R_HIP, R_SHOULDER, R_WRIST, Pose

# Display-only overlay colours (RGB)
OLD_COLOUR, NEW_COLOUR, EDIT_COLOUR, PROTECT_COLOUR = (0, 120, 255), (255, 220, 0), (255, 0, 0), (255, 0, 255)
OVERLAY_ALPHA = 0.45


# ---------------------------------------------------------------- geometry helpers


def _shoulder_frame(pose: Pose) -> dict:
    ls, rs = pose.xy_px[L_SHOULDER], pose.xy_px[R_SHOULDER]
    lh, rh = pose.xy_px[L_HIP], pose.xy_px[R_HIP]
    return dict(ls=ls, rs=rs, shoulder_mid=(ls + rs) / 2, hip_mid=(lh + rh) / 2, sw=float(np.linalg.norm(ls - rs)))


def _disk(radius_px: int) -> np.ndarray:
    r = max(0, int(round(radius_px)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _dist_to_segment(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((points - a) @ ab) / max(float(ab @ ab), 1e-9), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def _nearest_centre_run(row: np.ndarray, cx: float) -> tuple[int, int] | None:
    """[start, end) of the True run in `row` containing cx, else the run nearest to cx."""
    padded = np.concatenate([[False], row, [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    if edges.size == 0:
        return None
    starts, ends = edges[0::2], edges[1::2]
    dist = np.where((starts <= cx) & (cx < ends), 0.0, np.minimum(np.abs(starts - cx), np.abs(ends - 1 - cx)))
    k = int(np.argmin(dist))
    return int(starts[k]), int(ends[k])


# ---------------------------------------------------------------- masks


def m_old(labels: np.ndarray, garment_label_ids: list[int]) -> np.ndarray:
    return np.isin(labels, garment_label_ids)


def m_new(labels: np.ndarray, pose: Pose, cat, background_label_ids: list[int], arm_label_ids: list[int]) -> tuple[np.ndarray, dict]:
    """Predicted new-garment extent. Returns (mask, geometry) — geometry is recorded in run.json."""
    h, w = labels.shape
    f = _shoulder_frame(pose)
    sw = f["sw"]
    mask = np.zeros((h, w), bool)

    # --- torso band: garment top (shoulder line raised) -> hem; width = body run nearest the torso centre
    shoulder_y = float(f["shoulder_mid"][1])
    span = float(f["hip_mid"][1] - shoulder_y)
    top_y = shoulder_y - cat.shoulder_rise_frac * sw
    hem_y = shoulder_y + cat.hem_frac_shoulder_to_hip * span
    body = ~np.isin(labels, list(background_label_ids) + list(arm_label_ids))
    y0, y1 = max(0, int(np.floor(top_y))), min(h, int(np.ceil(hem_y)))
    for y in range(y0, y1):
        frac = (y - shoulder_y) / span if span else 0.0
        cx = float(f["shoulder_mid"][0] + np.clip(frac, 0.0, 1.0) * (f["hip_mid"][0] - f["shoulder_mid"][0]))
        run = _nearest_centre_run(body[y], cx)
        if run is not None:
            mask[y, run[0]:run[1]] = True
    # Above the shoulder line the body run is the neck/head: limit those rows to the shoulder span.
    if y0 < int(shoulder_y):
        x_lo, x_hi = int(min(f["ls"][0], f["rs"][0])), int(max(f["ls"][0], f["rs"][0])) + 1
        above = np.zeros((h, w), bool)
        above[y0:int(shoulder_y), x_lo:x_hi] = True
        mask[y0:int(shoulder_y)] &= above[y0:int(shoulder_y)]

    # --- sleeves: quad from the shoulder to the sleeve end, opening perpendicular to the upper-arm axis
    sleeves = {}
    for side, (si, ei) in {"left": (L_SHOULDER, L_ELBOW), "right": (R_SHOULDER, R_ELBOW)}.items():
        s, e = pose.xy_px[si], pose.xy_px[ei]
        axis = e - s
        length = float(np.linalg.norm(axis))
        if length < 1e-6:
            continue
        u = axis / length
        n = np.array([-u[1], u[0]])
        end = s + cat.sleeve_frac_upper_arm * axis
        half = cat.sleeve_width_frac * sw / 2
        start = s - u * cat.shoulder_rise_frac * sw  # start a little above the joint so the cap is covered
        quad = np.array([start + n * half, start - n * half, end - n * half, end + n * half])
        cv2.fillPoly(mask.view(np.uint8), [np.round(quad).astype(np.int32)], 1)
        sleeves[side] = {"end_px": end.round(1).tolist(), "opening_px": [(end + n * half).round(1).tolist(),
                                                                         (end - n * half).round(1).tolist()]}

    # --- neck opening: half-ellipse centred on the shoulder midpoint, reaching collar_offset below it
    cx, cy = f["shoulder_mid"]
    axes = (max(1, int(round(cat.neck_width_frac * sw / 2))),
            max(1, int(round(cat.collar_offset_frac * sw + cat.shoulder_rise_frac * sw))))
    neck = np.zeros((h, w), np.uint8)
    cv2.ellipse(neck, (int(round(cx)), int(round(cy - cat.shoulder_rise_frac * sw))), axes, 0, 0, 180, 1, -1)
    mask &= ~neck.astype(bool)

    geometry = {"shoulder_width_px": round(sw, 1), "garment_top_y": round(top_y, 1), "hem_y": round(hem_y, 1),
                "neckline_bottom_y": round(cy + cat.collar_offset_frac * sw, 1), "sleeves": sleeves}
    return mask, geometry


BORDER_RING_PX = 2  # width of the ring sampled around a piece to see what it borders (measurement detail)


def drop_stray_pieces(old: np.ndarray, new: np.ndarray, labels: np.ndarray, lower_garment_label_ids: list[int],
                      min_overlap_frac: float, lower_border_frac: float) -> tuple[np.ndarray, list[dict]]:
    """Drop M_old pieces that are stray fragments on the lower garment (D-024).

    A piece is dropped only if < min_overlap_frac of it lies inside M_new AND >= lower_border_frac of its
    surrounding ring is lower-garment labels. The largest piece is never dropped. Pieces split off by hair
    or an arm (p35, p13, p14) border background/arm/hair and are kept even when outside M_new — dropping
    them would leave old-garment pixels outside M_edit (bleed-through). Returns (cleaned mask, dropped).
    """
    n, cc, stats, _ = cv2.connectedComponentsWithStats(old.astype(np.uint8), connectivity=8)
    if n <= 2:
        return old.copy(), []
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ring_kernel = np.ones((2 * BORDER_RING_PX + 1, 2 * BORDER_RING_PX + 1), np.uint8)
    keep = np.ones(n, bool)
    keep[0] = False
    dropped = []
    for i in range(1, n):
        if i == largest:
            continue
        piece = cc == i
        overlap = float(new[piece].mean())
        if overlap >= min_overlap_frac:
            continue
        ring = cv2.dilate(piece.astype(np.uint8), ring_kernel).astype(bool) & ~piece
        lower = float(np.isin(labels[ring], lower_garment_label_ids).mean()) if ring.any() else 0.0
        if lower >= lower_border_frac:
            keep[i] = False
            x, y, bw, bh, area = stats[i]
            dropped.append({"area_px": int(area), "overlap_with_m_new": round(overlap, 3),
                            "lower_garment_border": round(lower, 3), "bbox_xywh": [int(x), int(y), int(bw), int(bh)]})
    return keep[cc], dropped


def protected_mask(labels: np.ndarray, pose: Pose, protect_label_ids: list[int], yield_label_ids: list[int],
                   new: np.ndarray, arm_label_ids: list[int], protect_hands_forearms: bool) -> np.ndarray:
    """Pixels that are always copied from the source: protect_label_ids (hair, face) and forearms + hands.

    Labels in yield_label_ids are protected only OUTSIDE M_new: the parser's Face label includes neck and
    chest skin (p05, p15, p27, p49), and a new garment with a higher neckline must be generated over it.

    An arm pixel counts as forearm/hand when it is nearer the elbow->wrist segment than the
    shoulder->elbow segment (so the upper arm, where the sleeve sits, stays editable).
    """
    protect = np.isin(labels, protect_label_ids)
    protect &= ~(np.isin(labels, yield_label_ids) & new)
    if protect_hands_forearms:
        ys, xs = np.nonzero(np.isin(labels, arm_label_ids))
        if ys.size:
            pts = np.stack([xs, ys], axis=1).astype(np.float64)
            d_upper = np.full(len(pts), np.inf)
            d_fore = np.full(len(pts), np.inf)
            for s, e, wr in ((L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST)):
                S, E, W = pose.xy_px[s], pose.xy_px[e], pose.xy_px[wr]
                d_upper = np.minimum(d_upper, _dist_to_segment(pts, S, E))
                d_fore = np.minimum(d_fore, _dist_to_segment(pts, E, W))
            fore = d_fore < d_upper
            protect[ys[fore], xs[fore]] = True
    return protect


def build_masks(labels: np.ndarray, pose: Pose, cfg_mask, cat, parse_cfg) -> dict:
    """All masks for one image + a JSON-able summary."""
    old = m_old(labels, parse_cfg.garment_label_ids)
    new, geometry = m_new(labels, pose, cat, parse_cfg.background_label_ids, parse_cfg.arm_label_ids)
    old_clean, dropped = drop_stray_pieces(old, new, labels, parse_cfg.lower_garment_label_ids,
                                           cfg_mask.stray_min_overlap_frac, cfg_mask.stray_lower_border_frac)
    protect = protected_mask(labels, pose, cfg_mask.protect_label_ids, cfg_mask.protect_yields_to_m_new_label_ids,
                             new, parse_cfg.arm_label_ids, cfg_mask.protect_hands_forearms)
    sw = geometry["shoulder_width_px"]
    dilate_px = int(round(cfg_mask.dilate_frac * sw))
    union = (old_clean | new).astype(np.uint8)
    dilated = cv2.dilate(union, _disk(dilate_px)).astype(bool)
    edit = dilated & ~protect
    protected_cut = dilated & protect  # pixels the edit would have reached but are kept from the source
    total = labels.size
    summary = {
        "geometry": geometry,
        "dilate_px": dilate_px,
        "feather_px": int(round(cfg_mask.feather_frac * sw)),
        "px_frac": {"m_old": round(float(old.mean()), 4), "m_old_clean": round(float(old_clean.mean()), 4),
                    "m_new": round(float(new.mean()), 4), "m_edit": round(float(edit.mean()), 4),
                    "protected_cut": round(float(protected_cut.mean()), 4)},
        "m_old_not_in_edit_px": int((old_clean & ~edit).sum()),  # > 0 only where protected (e.g. hair over shirt)
        "stray_pieces_dropped": dropped,
    }
    return {"m_old": old, "m_old_clean": old_clean, "m_new": new, "protected": protect,
            "protected_cut": protected_cut, "m_edit": edit, "summary": summary}


# ---------------------------------------------------------------- debug overlays


def tint(image: np.ndarray, mask: np.ndarray, colour, alpha: float = OVERLAY_ALPHA) -> np.ndarray:
    out = image.copy()
    out[mask] = (out[mask] * (1 - alpha) + np.array(colour, np.float32) * alpha).astype(np.uint8)
    return out


def outline(image: np.ndarray, mask: np.ndarray, colour, thickness: int) -> np.ndarray:
    out = image.copy()
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, colour, thickness, cv2.LINE_AA)
    return out


def mask_overlays(image: np.ndarray, masks: dict) -> dict:
    """The three §6 debug overlays plus one combined review panel.

    Colours: blue = M_old (kept pieces), magenta in 04_mask_old = dropped stray pieces,
    yellow = M_new, red = M_edit, magenta in 04_mask_edit / combined = protected pixels cut out of the edit.
    """
    t = max(1, round(image.shape[0] / 400))
    old_view = tint(image, masks["m_old_clean"], OLD_COLOUR)
    dropped = masks["m_old"] & ~masks["m_old_clean"]
    old_view = tint(old_view, dropped, PROTECT_COLOUR, 0.8)  # dropped stray pieces in magenta
    combined = tint(image, masks["m_edit"], EDIT_COLOUR, 0.25)
    combined = tint(combined, masks["protected_cut"], PROTECT_COLOUR, 0.6)
    combined = outline(combined, masks["m_old_clean"], OLD_COLOUR, t)
    combined = outline(combined, masks["m_new"], NEW_COLOUR, t)
    combined = outline(combined, masks["m_edit"], EDIT_COLOUR, t)
    return {
        "04_mask_old.png": outline(old_view, masks["m_old_clean"], OLD_COLOUR, t),
        "04_mask_new.png": outline(tint(image, masks["m_new"], NEW_COLOUR), masks["m_new"], NEW_COLOUR, t),
        "04_mask_edit.png": outline(tint(tint(image, masks["m_edit"], EDIT_COLOUR), masks["protected_cut"],
                                         PROTECT_COLOUR, 0.6), masks["m_edit"], EDIT_COLOUR, t),
        "_combined": combined,
    }
