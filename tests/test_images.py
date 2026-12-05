"""Image loader: EXIF orientation applied, alpha handled explicitly, side-by-side shape."""

import numpy as np
import pytest
from PIL import Image

from pipeline.images import load_image, load_pair, side_by_side


def test_exif_orientation_applied(tmp_path):
    # Stored 40 wide x 20 tall, EXIF says "rotate 90° CW" (orientation 6) -> displayed 20 wide x 40 tall.
    arr = np.zeros((20, 40, 3), dtype=np.uint8)
    arr[:, :20] = (255, 0, 0)
    im = Image.fromarray(arr)
    exif = im.getexif()
    exif[0x0112] = 6
    path = tmp_path / "rotated.jpg"
    im.save(path, exif=exif, quality=100)
    out = load_image(path)
    assert out.shape == (40, 20, 3)
    assert out.dtype == np.uint8


def test_transparent_png_requires_background(tmp_path):
    rgba = np.zeros((10, 10, 4), dtype=np.uint8)
    path = tmp_path / "garment.png"
    Image.fromarray(rgba, "RGBA").save(path)
    with pytest.raises(ValueError, match="transparency"):
        load_image(path)
    out = load_image(path, alpha_background=[255, 255, 255])
    assert out.shape == (10, 10, 3)
    assert (out == 255).all()


def test_load_pair_and_side_by_side(tmp_path):
    person = tmp_path / "p.png"
    garment = tmp_path / "g.png"
    Image.fromarray(np.full((100, 50, 3), 128, np.uint8)).save(person)
    Image.fromarray(np.zeros((40, 40, 4), np.uint8), "RGBA").save(garment)
    p, g = load_pair(person, garment, [255, 255, 255])
    sheet = side_by_side([p, g], height=80, labels=["person", "garment"])
    assert sheet.shape == (80, 40 + 80, 3)


def test_missing_image_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.jpg")
