"""Entrypoint: run.json contents, run-only overrides (CLAUDE.md §7.4), rejection records."""

import argparse
import json

import numpy as np
import pytest
from PIL import Image

import tryon
from config_schema import DEFAULT_CONFIG_PATH, ConfigError, load_config
from pipeline import parse as parse_mod
from pipeline import pose as pose_mod


@pytest.fixture
def images(tmp_path):
    person = tmp_path / "pX.jpg"
    garment = tmp_path / "gX.png"
    Image.fromarray(np.full((1024, 768, 3), 200, np.uint8)).save(person)
    Image.fromarray(np.zeros((400, 300, 4), np.uint8), "RGBA").save(garment)
    return person, garment


ID2LABEL = {0: "Background", 4: "Upper-clothes", 7: "Dress"}
MODELS = {"landmarker": None, "parser": (None, None, "cpu", ID2LABEL), "gen_state": None, "gen_token": None}


def null_cfg():
    """Config with the null generator: entrypoint tests must never call the hosted generator."""
    cfg = load_config()
    cfg.models.generator.provider = "null"
    return cfg


def fake_labels(landmarker_or_parser, image):
    labels = np.zeros(image.shape[:2], np.uint8)
    labels[300:600, 300:470] = 4  # a torso-shaped block of "Upper-clothes"
    return labels


@pytest.fixture
def fake_pose(monkeypatch, make_pose):
    monkeypatch.setattr(pose_mod, "detect_poses", lambda landmarker, image: [make_pose()])
    monkeypatch.setattr(parse_mod, "parse_image", fake_labels)


def args(**kw):
    base = dict(person=None, garment=None, category=None, out_dir=None, debug=None, pairs=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_run_writes_run_json_and_debug(tmp_path, images, fake_pose):
    cfg = null_cfg()
    cfg.run.debug = True
    rec = tryon.run_one(cfg, DEFAULT_CONFIG_PATH, images[0], images[1], tmp_path / "out", MODELS, {})
    run_dir = rec["_run_dir"]
    data = json.loads((run_dir / "run.json").read_text())
    assert data["status"] == "ok"
    assert data["rejection_code"] is None
    assert data["run_id"] == run_dir.name and run_dir.name.endswith("_pX_gX")
    assert data["overrides"] == {}
    assert set(data["timing_ms"]) >= {"load", "pose", "validate", "total"}
    assert len(data["config"]["sha256"]) == 64
    assert (run_dir / "debug" / "01_validation.json").is_file()
    for name in ("02_parse_overlay.png", "02_parse_labels.png", "03_pose_overlay.png"):
        assert (run_dir / "debug" / name).is_file(), name
    assert data["stages_completed"] == ["validate", "pose", "parse", "masks", "generate", "colour_match", "composite"]
    assert (run_dir / "result.png").is_file()
    assert data["preservation"]["outside_edit_changed_px"] == 0
    assert data["preservation"]["result_identical_to_source"] is True  # null generator
    assert data["model"]["name"] == "null"
    for name in ("05_agnostic.png", "07_generated_raw.png", "08_colour_matched.png"):
        assert (run_dir / "debug" / name).is_file(), name
    for name in ("04_mask_old.png", "04_mask_new.png", "04_mask_edit.png"):
        assert (run_dir / "debug" / name).is_file(), name
    assert data["masks"]["px_frac"]["m_edit"] > 0
    assert "mask" in data["timing_ms"]
    assert data["parse"]["garment_px_frac"] == pytest.approx(300 * 170 / (1024 * 768), abs=1e-4)
    assert data["parse"]["reference_iou"] is None  # no reference map for pX
    assert "parse" in data["timing_ms"]


def test_reference_iou_and_flag(tmp_path, images, fake_pose, monkeypatch):
    cfg = null_cfg()
    ref_dir = tmp_path / "ref"
    ref_dir.mkdir()
    ref = np.zeros((1024, 768), np.uint8)
    ref[300:600, 300:385] = 5  # VITON-HD upper-clothes covering half of our block -> IoU 0.5
    Image.fromarray(ref, "L").save(ref_dir / "pX.png")
    cfg.eval.reference_parse_dir = str(ref_dir)
    rec = tryon.run_one(cfg, DEFAULT_CONFIG_PATH, images[0], images[1], tmp_path / "out", MODELS, {})
    data = json.loads((rec["_run_dir"] / "run.json").read_text())
    assert data["parse"]["reference_iou"] == pytest.approx(0.5, abs=0.01)
    assert "parse_differs_from_reference" in data["flags"]


def test_debug_off_writes_no_debug_folder(tmp_path, images, fake_pose):
    cfg = null_cfg()
    cfg.run.debug = False
    rec = tryon.run_one(cfg, DEFAULT_CONFIG_PATH, images[0], images[1], tmp_path, MODELS, {})
    assert not (rec["_run_dir"] / "debug").exists()
    assert (rec["_run_dir"] / "run.json").is_file()


def test_rejection_is_recorded_with_code(tmp_path, images, monkeypatch):
    monkeypatch.setattr(pose_mod, "detect_poses", lambda landmarker, image: [])
    cfg = null_cfg()
    rec = tryon.run_one(cfg, DEFAULT_CONFIG_PATH, images[0], images[1], tmp_path, MODELS, {})
    data = json.loads((rec["_run_dir"] / "run.json").read_text())
    assert data["status"] == "rejected"
    assert data["rejection_code"] == "NO_PERSON_DETECTED"
    assert data["rejection_detail"]


def test_missing_input_is_an_error_record_not_a_crash(tmp_path, images, fake_pose):
    cfg = null_cfg()
    rec = tryon.run_one(cfg, DEFAULT_CONFIG_PATH, tmp_path / "nope.jpg", images[1], tmp_path, MODELS, {})
    data = json.loads((rec["_run_dir"] / "run.json").read_text())
    assert data["status"] == "error"
    assert "nope.jpg" in data["error"]


def test_overrides_recorded_and_config_untouched(tmp_path, images, fake_pose):
    before = DEFAULT_CONFIG_PATH.read_bytes()
    cfg = null_cfg()
    active = tryon.apply_overrides(cfg, args(person=str(images[0]), garment=str(images[1]), debug=False))
    assert active == {"run.person": str(images[0]), "run.garment": str(images[1]), "run.debug": False}
    assert cfg.run.person == str(images[0])
    rec = tryon.run_one(cfg, DEFAULT_CONFIG_PATH, images[0], images[1], tmp_path, MODELS, active)
    data = json.loads((rec["_run_dir"] / "run.json").read_text())
    assert data["overrides"] == active
    assert DEFAULT_CONFIG_PATH.read_bytes() == before  # never written back


def test_override_to_unknown_category_fails(tmp_path):
    cfg = null_cfg()
    with pytest.raises(ConfigError, match="run.category"):
        tryon.apply_overrides(cfg, args(category="hoodie"))


@pytest.mark.parametrize("flag", ["--dilate-frac", "--bleed-through-max", "--model", "--hem-frac-shoulder-to-hip"])
def test_only_run_keys_can_be_overridden(flag):
    with pytest.raises(SystemExit):
        tryon.main([flag, "1"])
