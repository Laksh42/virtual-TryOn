"""The preservation invariant (CLAUDE.md §9) — the one gate Claude owns.

    ASSERT: pixel_diff(output, source) outside M_edit == 0
    ASSERT: with the null generator, output is identical to the input (decoded pixels, D-010)

Part 1 is pure and always runs (CI). Part 2 runs the real pipeline (pose + parse + masks) on every eval
image; it is skipped automatically where the eval images or models are not available (e.g. CI).
"""

import csv
import dataclasses
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from config_schema import load_config, project_path
from pipeline import composite as C
from pipeline import generate as G
from pipeline.images import load_image, save_image

RNG = np.random.default_rng(20261208)


def random_case(h=257, w=193):
    source = RNG.integers(0, 256, (h, w, 3), dtype=np.uint8)
    yy, xx = np.mgrid[:h, :w]
    m_edit = ((yy - h / 2) ** 2 / (h / 3) ** 2 + (xx - w / 2) ** 2 / (w / 3) ** 2) < 1  # ellipse
    m_edit |= (yy > h - 20) & (xx < 15)                                                  # a second blob at the edge
    return source, m_edit


# ---------------------------------------------------------------- part 1: pure, always runs


@pytest.mark.parametrize("feather_px", [0, 1, 4, 12])
def test_outside_m_edit_is_untouched_for_any_generated_image(feather_px):
    for _ in range(5):
        source, m_edit = random_case()
        adversarial = RNG.integers(0, 256, source.shape, dtype=np.uint8)  # a generator that changes everything
        out = C.composite(source, adversarial, m_edit, feather_px)
        assert np.array_equal(out[~m_edit], source[~m_edit])
        C.check_preservation(out, source, m_edit)  # does not raise


@pytest.mark.parametrize("feather_px", [0, 4, 12])
def test_null_generator_output_is_identical_to_input(feather_px):
    for _ in range(5):
        source, m_edit = random_case()
        out = C.composite(source, G.null_generate(source), m_edit, feather_px)
        assert np.array_equal(out, source)


def test_feather_lies_inside_m_edit():
    _, m_edit = random_case()
    alpha = C.feather_alpha(m_edit, 4)
    assert (alpha[~m_edit] == 0).all()
    assert alpha.max() == 1.0 and alpha.min() == 0.0
    deep_inside = np.zeros_like(m_edit)
    deep_inside[120:136, 90:104] = True
    assert (alpha[deep_inside & m_edit] == 1.0).all()


def test_generated_pixels_are_used_inside_m_edit():
    source, m_edit = random_case()
    gen = np.full_like(source, 7)
    out = C.composite(source, gen, m_edit, 4)
    alpha = C.feather_alpha(m_edit, 4)
    assert (out[alpha == 1.0] == 7).all()


def test_check_preservation_catches_a_violation():
    source, m_edit = random_case()
    out = source.copy()
    ys, xs = np.nonzero(~m_edit)
    out[ys[0], xs[0]] = (out[ys[0], xs[0]].astype(int) + 1) % 256
    with pytest.raises(C.PreservationError):
        C.check_preservation(out, source, m_edit)


def test_null_colour_match_is_identity():
    cfg = load_config()
    source, m_edit = random_case()
    on = dataclasses.replace(cfg.colour_match, enabled=True)
    matched, info = C.colour_match(source, source, m_edit, on, "null")
    assert matched is source and info["applied"] is False


def test_png_round_trip_is_lossless(tmp_path):
    source, _ = random_case()
    path = save_image(source, tmp_path / "result.png")
    assert np.array_equal(load_image(path), source)


def test_unimplemented_provider_fails_loudly():
    cfg = load_config()
    gen = dataclasses.replace(cfg.models.generator, provider="fashn")
    source, m_edit = random_case()
    with pytest.raises(G.GeneratorNotAvailable):
        G.generate(gen, source, source, m_edit, G.new_state())


# ---------------------------------------------------------------- part 2: every eval image, real pipeline


def _eval_rows():
    cfg = load_config()
    manifest = project_path(cfg.eval.manifest)
    if not manifest.is_file():
        return []
    with manifest.open(newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r["expect_reject"].lower() != "true"]
    return [r for r in rows if project_path(r["person"]).is_file()]


EVAL_ROWS = _eval_rows()
MODELS_PRESENT = project_path(load_config().models.pose.model_path).is_file() and \
    project_path(load_config().models.parse.cache_dir).is_dir()


@pytest.fixture(scope="module")
def pipeline_models():
    import tryon
    cfg = load_config()
    models = tryon.load_models(cfg)
    yield models
    models["landmarker"].close()


@pytest.mark.skipif(not EVAL_ROWS or not MODELS_PRESENT, reason="eval images / models not available (e.g. CI)")
@pytest.mark.parametrize("row", EVAL_ROWS, ids=[r["id"] for r in EVAL_ROWS])
def test_preservation_on_eval_image(row, pipeline_models, tmp_path):
    """Null generator: result.png decodes to exactly the input. Noise generator: outside M_edit unchanged."""
    import json

    import tryon
    cfg = load_config()
    cfg.models.generator.provider = "null"
    rec = tryon.run_one(cfg, project_path("config.yaml"), project_path(row["person"]), project_path(row["garment"]),
                        tmp_path, pipeline_models, {}, extra={"manifest_id": row["id"]})
    assert rec["status"] == "ok", rec.get("error") or rec.get("rejection_detail")
    source = load_image(project_path(row["person"]))
    result = load_image(rec["_run_dir"] / "result.png")
    assert np.array_equal(result, source), "null generator must reproduce the input exactly"
    data = json.loads((rec["_run_dir"] / "run.json").read_text())
    assert data["preservation"]["outside_edit_changed_px"] == 0

    # Same masks, adversarial generator: everything outside M_edit must still be the source.
    assert (rec["_run_dir"] / "debug" / "04_mask_edit.png").is_file()
    labels = np.array(Image.open(rec["_run_dir"] / "debug" / "02_parse_labels.png"))
    from pipeline import masks as M
    from pipeline import pose as P
    poses = P.detect_poses(pipeline_models["landmarker"], source)
    masks = M.build_masks(labels, poses[0], cfg.mask, cfg.categories[cfg.run.category], cfg.models.parse)
    noise = RNG.integers(0, 256, source.shape, dtype=np.uint8)
    out = C.composite(source, noise, masks["m_edit"], masks["summary"]["feather_px"])
    C.check_preservation(out, source, masks["m_edit"])
    assert not np.array_equal(out, source)  # the generator really did change the inside
