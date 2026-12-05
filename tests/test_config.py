"""Config loads, validates, and rejects bad values (CLAUDE.md §7.1)."""

import copy

import pytest
import yaml

from config_schema import DEFAULT_CONFIG_PATH, ConfigError, load_config, resolve_secret


@pytest.fixture
def base():
    with open(DEFAULT_CONFIG_PATH) as fh:
        return yaml.safe_load(fh)


def write(tmp_path, data):
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def test_real_config_loads():
    cfg = load_config()
    assert cfg.run.category in cfg.categories
    assert cfg.validation.min_long_edge_px > 0


def test_missing_required_key_names_it(tmp_path, base):
    del base["validation"]["min_long_edge_px"]
    with pytest.raises(ConfigError, match=r"validation\.min_long_edge_px.*missing"):
        load_config(write(tmp_path, base))


def test_missing_block_names_it(tmp_path, base):
    del base["gates"]
    with pytest.raises(ConfigError, match=r"^gates: required key is missing"):
        load_config(write(tmp_path, base))


def test_missing_category_constant_names_it(tmp_path, base):
    del base["categories"]["tshirt_short_sleeve"]["sleeve_frac_upper_arm"]
    with pytest.raises(ConfigError, match=r"categories\.tshirt_short_sleeve\.sleeve_frac_upper_arm"):
        load_config(write(tmp_path, base))


@pytest.mark.parametrize("block,key,value,pattern", [
    ("models.pose", "min_visibility", 1.5, r"models\.pose\.min_visibility"),
    ("gates", "bleed_through_max", -0.1, r"gates\.bleed_through_max"),
    ("validation", "min_long_edge_px", 0, r"validation\.min_long_edge_px"),
    ("validation", "arm_torso_angle_min_deg", 90, r"validation\.arm_torso_angle_min_deg.*< arm_torso_angle_max_deg"),
    ("models.generator", "provider", "openai", r"models\.generator\.provider.*one of"),
    ("models.generator", "resolution", [768], r"models\.generator\.resolution"),
    ("models.parse", "device", "cuda", r"models\.parse\.device"),
    ("mask", "dilate_frac", 2.0, r"mask\.dilate_frac"),
    ("eval", "mode", "both", r"eval\.mode"),
    ("models.pose", "num_poses", 1, r"models\.pose\.num_poses"),
])
def test_out_of_range_value_errors(tmp_path, base, block, key, value, pattern):
    node = base
    for part in block.split("."):
        node = node[part]
    node[key] = value
    with pytest.raises(ConfigError, match=pattern):
        load_config(write(tmp_path, base))


@pytest.mark.parametrize("block,key,value", [
    ("validation", "min_long_edge_px", "1024"),
    ("validation", "require_full_torso", "yes"),
    ("mask", "dilate_frac", True),
    ("models.parse", "garment_label_ids", 4),
])
def test_wrong_type_errors(tmp_path, base, block, key, value):
    node = base
    for part in block.split("."):
        node = node[part]
    node[key] = value
    with pytest.raises(ConfigError, match=f"{block}.{key}".replace(".", r"\.")):
        load_config(write(tmp_path, base))


def test_unknown_category_selected_errors(tmp_path, base):
    base["run"]["category"] = "hoodie"
    with pytest.raises(ConfigError, match=r"run\.category.*hoodie"):
        load_config(write(tmp_path, base))


def test_unknown_key_warns(tmp_path, base):
    base["mask"]["dilate_pixels"] = 12
    base["typo_block"] = {"x": 1}
    with pytest.warns(UserWarning) as record:
        load_config(write(tmp_path, base))
    messages = " ".join(str(w.message) for w in record)
    assert "mask.dilate_pixels" in messages
    assert "typo_block" in messages


def test_secret_value_in_config_rejected(tmp_path, base):
    base["secrets"]["hf_token_env"] = "hf_abcDEF123secret"
    with pytest.raises(ConfigError, match=r"secrets\.hf_token_env.*NAME"):
        load_config(write(tmp_path, base))


def test_empty_config_errors(tmp_path):
    p = tmp_path / "config.yaml"
    p.write_text("")
    with pytest.raises(ConfigError, match="empty"):
        load_config(p)


def test_missing_file_errors(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_resolve_secret_reads_env_by_name(monkeypatch):
    cfg = load_config()
    monkeypatch.setenv(cfg.secrets.fal_key_env, "test-value")
    assert resolve_secret(cfg, "fal_key_env") == "test-value"


def test_resolve_secret_unset_errors(monkeypatch):
    cfg = copy.deepcopy(load_config())
    cfg.secrets.fashn_key_env = "TRYON_TEST_DEFINITELY_UNSET_VAR"
    monkeypatch.delenv("TRYON_TEST_DEFINITELY_UNSET_VAR", raising=False)
    with pytest.raises(ConfigError, match="TRYON_TEST_DEFINITELY_UNSET_VAR"):
        resolve_secret(cfg, "fashn_key_env")
