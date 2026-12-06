"""Clothes-parsing wrapper: multi-class SegFormer (mattmdjaga/segformer_b2_clothes, ATR labels).

parse_image() returns an (H, W) uint8 label map at the input image's resolution.
garment_mask() turns it into the upper-garment region (the basis of M_old in Phase 3) using
models.parse.garment_label_ids from config.yaml.

----------------------------------------------------------------------------------------------
OBSERVED PARSE FAILURE PATTERNS (Phase 2). These predict where the pipeline will break later.
Format: pattern — example ids — consequence.
Claude's gross screening (2026-12-07), PENDING OWNER CONFIRMATION — the owner's review is authoritative:
  - Multicoloured / striped lower garment partly read as Upper-clothes — p12 (19 fragments on striped
    shorts, 7% of garment px), p36 (one 551 px blob at hip) — M_old would spill onto the shorts, so the
    generator would repaint parts of them.
  - Garment legitimately split into pieces by hair or an arm crossing it — p35 (sleeve cut off by hair),
    p13, p14 (hem behind the arm) — a naive "keep largest piece" cleanup would DROP real garment and
    leave old-garment pixels (bleed-through). Any fragment cleanup in Phase 3 must tell these apart.
  - Disagreement with VITON-HD's own parse on a large chest graphic — p29 (IoU 0.72); our mask covers the
    whole tee incl. the graphic, the reference differs. Reference IoU is a screen, not ground truth.
  - Long-sleeve sources (p44-p46) parse the full sleeve as Upper-clothes, as expected: M_old will reach
    the wrists, so a short-sleeve swap there means generating forearm skin (known hard case, D-018).
----------------------------------------------------------------------------------------------
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

# Display-only colours for the 18 ATR labels (cosmetic; not a tunable). RGB.
PALETTE = np.array([
    (0, 0, 0), (128, 0, 0), (255, 140, 0), (255, 255, 0), (220, 20, 60), (0, 128, 0), (255, 0, 255),
    (0, 0, 255), (128, 128, 0), (0, 128, 128), (128, 0, 128), (255, 200, 150), (64, 64, 192),
    (192, 64, 64), (0, 255, 255), (64, 255, 64), (160, 82, 45), (255, 105, 180),
], dtype=np.uint8)
OVERLAY_ALPHA = 0.5          # display-only blend for debug overlays
GARMENT_TINT = (0, 255, 0)   # display-only highlight colour for the garment region


def resolve_device(device: str) -> str:
    if device == "auto":
        return "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("models.parse.device is 'mps' but MPS is not available on this machine")
    return device


def load_parser(model_id: str, revision: str, cache_dir: Path, device: str, garment_label_ids: list[int]):
    """Load processor + model once. Verifies every garment_label_id exists in the model's label map.

    Returns (processor, model, device, id2label).
    """
    from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

    device = resolve_device(device)
    processor = AutoImageProcessor.from_pretrained(model_id, revision=revision, cache_dir=str(cache_dir))
    model = AutoModelForSemanticSegmentation.from_pretrained(model_id, revision=revision, cache_dir=str(cache_dir))
    model = model.to(device).eval()
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    unknown = [i for i in garment_label_ids if i not in id2label]
    if unknown:
        raise ValueError(f"models.parse.garment_label_ids {unknown} not in the model's labels {id2label}")
    if len(id2label) > len(PALETTE):
        raise ValueError(f"model has {len(id2label)} labels; PALETTE covers {len(PALETTE)}")
    return processor, model, device, id2label


@torch.no_grad()
def parse_image(parser, image: np.ndarray) -> np.ndarray:
    """RGB uint8 image -> (H, W) uint8 label map at full input resolution."""
    processor, model, device, _ = parser
    inputs = processor(images=image, return_tensors="pt").to(device)
    logits = model(**inputs).logits  # (1, C, h/4, w/4)
    upsampled = torch.nn.functional.interpolate(logits, size=image.shape[:2], mode="bilinear", align_corners=False)
    return upsampled.argmax(dim=1)[0].to("cpu").numpy().astype(np.uint8)


def garment_mask(labels: np.ndarray, garment_label_ids: list[int]) -> np.ndarray:
    """Boolean (H, W) mask of the upper-garment labels."""
    return np.isin(labels, garment_label_ids)


def garment_components(mask: np.ndarray) -> dict:
    """Connected pieces of the garment mask. Stray fragments (e.g. patterned shorts read as upper clothes)
    show up as extra components; stray_px_frac = garment pixels outside the largest piece."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = sorted(stats[1:, cv2.CC_STAT_AREA].tolist(), reverse=True)
    total = sum(areas)
    return {"count": len(areas), "areas_px": areas[:10],
            "stray_px_frac": round(1 - areas[0] / total, 4) if total else 0.0}


def garment_iou(ours: np.ndarray, reference_labels: np.ndarray, reference_ids: list[int]) -> float | None:
    """IoU of our garment mask vs a reference parse (pre-screen only). None if sizes differ or both are empty."""
    if reference_labels.shape != ours.shape:
        return None
    ref = np.isin(reference_labels, reference_ids)
    union = np.logical_or(ours, ref).sum()
    if union == 0:
        return None
    return float(np.logical_and(ours, ref).sum() / union)


def load_reference_labels(path: Path) -> np.ndarray:
    """Read an indexed (palette) PNG as raw label values without colour conversion."""
    from PIL import Image
    with Image.open(path) as im:
        return np.array(im)


# ---------------------------------------------------------------- debug overlays


def colour_parse(labels: np.ndarray) -> np.ndarray:
    return PALETTE[labels]


def _legend(id2label: dict, present: set, height: int) -> np.ndarray:
    row_h = max(18, height // 40)
    width = row_h * 9
    panel = np.full((height, width, 3), 255, np.uint8)
    scale = row_h / 30
    for k, i in enumerate(sorted(present)):
        y = k * row_h + 4
        cv2.rectangle(panel, (6, y), (6 + row_h - 4, y + row_h - 4), tuple(int(c) for c in PALETTE[i]), -1)
        cv2.rectangle(panel, (6, y), (6 + row_h - 4, y + row_h - 4), (0, 0, 0), 1)
        cv2.putText(panel, f"{i} {id2label[i]}", (row_h + 8, y + row_h - 8), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (0, 0, 0), max(1, round(scale * 1.5)), cv2.LINE_AA)
    return panel


def garment_highlight(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Image with the garment region tinted and its outline drawn — the view to judge parse quality on."""
    out = image.copy()
    tint = np.array(GARMENT_TINT, np.float32)
    out[mask] = (out[mask] * (1 - OVERLAY_ALPHA) + tint * OVERLAY_ALPHA).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    thickness = max(1, round(image.shape[0] / 400))
    cv2.drawContours(out, contours, -1, (255, 0, 0), thickness)
    return out


def parse_overlay(image: np.ndarray, labels: np.ndarray, garment: np.ndarray, id2label: dict) -> np.ndarray:
    """[colour-coded parse blended over image + legend | garment region highlighted] side by side."""
    blended = (image * (1 - OVERLAY_ALPHA) + colour_parse(labels) * OVERLAY_ALPHA).astype(np.uint8)
    legend = _legend(id2label, set(np.unique(labels).tolist()), image.shape[0])
    gap = np.full((image.shape[0], 8, 3), 255, np.uint8)
    return np.concatenate([blended, legend, gap, garment_highlight(image, garment)], axis=1)
