"""Entrypoint: run.json contents, run-only overrides (CLAUDE.md §7.4), rejection records."""

import argparse
import json

import numpy as np
import pytest
from PIL import Image

import tryon
from config_schema import DEFAULT_CONFIG_PATH, ConfigError, load_config
from pipeline import pose as pose_mod


@pytest.fixture
def images(tmp_path):
    person = tmp_path / "pX.jpg"
    garment = tmp_path / "gX.png"
    Image.fromarray(np.full((1024, 768, 3), 200, np.uint8)).save(person)
    Image.fromarray(np.zeros((400, 300, 4), np.uint8), "RGBA").save(garment)
    return person, garment


@pytest.fixture
def fake_pose(monkeypatch, make_pose):
    monkeypatch.setattr(pose_mod, "detect_poses", lambda landmarker, image: [make_pose()])


def args(**kw):
    base = dict(person=None, garment=None, category=None, out_dir=None, debug=None)
    base.update(kw)
    return argparse.Namespace(**base)


def test_run_writes_run_json_and_debug(tmp_path, images, fake_pose):
    cfg = load_config()
    cfg.run.debug = True
    rec = tryon.run_one(cfg, DEFAULT_CONFIG_PATH, images[0], images[1], tmp_path / "out", None, {})
    run_dir = rec["_run_dir"]
    data = json.loads((run_dir / "run.json").read_text())
    assert data["status"] == "partial"
    assert data["rejection_code"] is None
    assert data["run_id"] == run_dir.name and run_dir.name.endswith("_pX_gX")
    assert data["overrides"] == {}
    assert set(data["timing_ms"]) >= {"load", "pose", "validate", "total"}
    assert len(data["config"]["sha256"]) == 64
    assert (run_dir / "debug" / "01_validation.json").is_file()


def test_rejection_is_recorded_with_code(tmp_path, images, monkeypatch):
    monkeypatch.setattr(pose_mod, "detect_poses", lambda landmarker, image: [])
    cfg = load_config()
    rec = tryon.run_one(cfg, DEFAULT_CONFIG_PATH, images[0], images[1], tmp_path, None, {})
    data = json.loads((rec["_run_dir"] / "run.json").read_text())
    assert data["status"] == "rejected"
    assert data["rejection_code"] == "NO_PERSON_DETECTED"
    assert data["rejection_detail"]


def test_missing_input_is_an_error_record_not_a_crash(tmp_path, images, fake_pose):
    cfg = load_config()
    rec = tryon.run_one(cfg, DEFAULT_CONFIG_PATH, tmp_path / "nope.jpg", images[1], tmp_path, None, {})
    data = json.loads((rec["_run_dir"] / "run.json").read_text())
    assert data["status"] == "error"
    assert "nope.jpg" in data["error"]


def test_overrides_recorded_and_config_untouched(tmp_path, images, fake_pose):
    before = DEFAULT_CONFIG_PATH.read_bytes()
    cfg = load_config()
    active = tryon.apply_overrides(cfg, args(person=str(images[0]), garment=str(images[1]), debug=False))
    assert active == {"run.person": str(images[0]), "run.garment": str(images[1]), "run.debug": False}
    assert cfg.run.person == str(images[0])
    rec = tryon.run_one(cfg, DEFAULT_CONFIG_PATH, images[0], images[1], tmp_path, None, active)
    data = json.loads((rec["_run_dir"] / "run.json").read_text())
    assert data["overrides"] == active
    assert DEFAULT_CONFIG_PATH.read_bytes() == before  # never written back


def test_override_to_unknown_category_fails(tmp_path):
    cfg = load_config()
    with pytest.raises(ConfigError, match="run.category"):
        tryon.apply_overrides(cfg, args(category="hoodie"))


@pytest.mark.parametrize("flag", ["--dilate-frac", "--bleed-through-max", "--model", "--hem-frac-shoulder-to-hip"])
def test_only_run_keys_can_be_overridden(flag):
    with pytest.raises(SystemExit):
        tryon.main([flag, "1"])
