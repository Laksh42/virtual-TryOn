"""Image loading and a side-by-side display helper.

All pipeline images are numpy uint8 arrays, shape (H, W, 3), RGB order.
EXIF orientation is always applied on load (D-010) so phone photos are upright and
every stage, including the preservation check, sees the same pixel grid.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


def load_image(path: str | Path, alpha_background: list[int] | tuple[int, int, int] | None = None) -> np.ndarray:
    """Load an image as RGB uint8 with EXIF orientation applied.

    Images with transparency are flattened onto `alpha_background` (an [r, g, b] list, e.g.
    cfg.models.generator.garment_background_rgb). If an image has transparency and no background
    is given, this raises rather than guessing a colour.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"image not found: {path}")
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
        if has_alpha:
            if alpha_background is None:
                raise ValueError(f"{path} has transparency; pass alpha_background to flatten it")
            rgba = im.convert("RGBA")
            background = Image.new("RGBA", rgba.size, tuple(alpha_background) + (255,))
            im = Image.alpha_composite(background, rgba)
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def load_pair(person_path: str | Path, garment_path: str | Path,
              garment_background_rgb: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Load a (person, garment) pair. The garment may be a transparent PNG."""
    person = load_image(person_path)
    garment = load_image(garment_path, alpha_background=garment_background_rgb)
    return person, garment


def side_by_side(images: list[np.ndarray], height: int, labels: list[str] | None = None,
                 gap_px: int = 0) -> np.ndarray:
    """Resize each RGB (or single-channel) image to `height`, keep aspect, and concatenate horizontally.

    Display-only helper for the owner; never used to produce pipeline output.
    """
    if not images:
        raise ValueError("side_by_side: no images given")
    if labels is not None and len(labels) != len(images):
        raise ValueError("side_by_side: labels and images differ in length")
    tiles = []
    for i, img in enumerate(images):
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)
        h, w = img.shape[:2]
        width = max(1, round(w * height / h))
        tile = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        if labels is not None:
            tile = tile.copy()
            scale = height / 400  # text size follows tile height; cosmetic only
            thickness = max(1, round(2 * scale))
            org = (round(10 * scale), round(35 * scale))
            cv2.putText(tile, labels[i], org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
            cv2.putText(tile, labels[i], org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        tiles.append(tile)
        if gap_px and i < len(images) - 1:
            tiles.append(np.full((height, gap_px, 3), 255, dtype=np.uint8))
    return np.concatenate(tiles, axis=1)


def save_image(img: np.ndarray, path: str | Path) -> Path:
    """Save an RGB uint8 array losslessly (PNG recommended). Creates parent folders."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)
    return path


def show(img: np.ndarray) -> None:
    """Open an RGB array in the system image viewer (Preview on macOS)."""
    Image.fromarray(img).show()
