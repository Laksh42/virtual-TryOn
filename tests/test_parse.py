"""Parse helpers that do not need the model: garment mask, reference IoU, overlays."""

import numpy as np

from pipeline import parse as P


def test_garment_mask_uses_only_configured_labels():
    labels = np.array([[0, 4, 7], [11, 4, 2]], np.uint8)
    assert P.garment_mask(labels, [4, 7]).tolist() == [[False, True, True], [False, True, False]]
    assert P.garment_mask(labels, [4]).sum() == 2


def test_garment_iou():
    ours = np.zeros((10, 10), bool)
    ours[:, :5] = True
    ref = np.zeros((10, 10), np.uint8)
    ref[:, :5] = 5
    assert P.garment_iou(ours, ref, [5, 6, 7]) == 1.0
    ref[:, :5] = 0
    ref[:, 5:] = 6
    assert P.garment_iou(ours, ref, [5, 6, 7]) == 0.0
    assert P.garment_iou(ours, np.zeros((5, 5), np.uint8), [5]) is None  # size mismatch
    assert P.garment_iou(np.zeros((4, 4), bool), np.zeros((4, 4), np.uint8), [5]) is None  # both empty


def test_overlays_have_expected_shapes():
    image = np.full((200, 150, 3), 120, np.uint8)
    labels = np.zeros((200, 150), np.uint8)
    labels[50:150, 40:110] = 4
    mask = P.garment_mask(labels, [4])
    hl = P.garment_highlight(image, mask)
    assert hl.shape == image.shape
    assert (hl[0, 0] == image[0, 0]).all()           # outside the garment untouched
    assert not (hl[100, 75] == image[100, 75]).all()  # inside tinted
    ov = P.parse_overlay(image, labels, mask, {0: "Background", 4: "Upper-clothes"})
    assert ov.shape[0] == 200 and ov.shape[1] > 2 * 150


def test_device_resolution():
    assert P.resolve_device("cpu") == "cpu"
    assert P.resolve_device("auto") in ("mps", "cpu")


def test_garment_components_counts_stray_fragments():
    mask = np.zeros((100, 100), bool)
    mask[10:60, 10:60] = True   # main garment, 2500 px
    mask[80:90, 80:90] = True   # stray fragment, 100 px
    c = P.garment_components(mask)
    assert c["count"] == 2
    assert c["areas_px"] == [2500, 100]
    assert c["stray_px_frac"] == round(100 / 2600, 4)
    assert P.garment_components(np.zeros((5, 5), bool)) == {"count": 0, "areas_px": [], "stray_px_frac": 0.0}
