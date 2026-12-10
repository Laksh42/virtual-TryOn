"""Dataclasses for config.yaml, plus load-time validation.

Rules (CLAUDE.md §7):
  - missing required key  -> ConfigError naming the key path
  - wrong type            -> ConfigError naming the key path
  - out-of-range value    -> ConfigError naming the key path
  - unknown key           -> warning naming the key path (never silently ignored)
  - nothing is defaulted: every key must be present in config.yaml
Secrets are resolved from environment variables (loaded from .env) by name, never stored here.
"""

from __future__ import annotations

import dataclasses
import os
import typing
import warnings
from dataclasses import dataclass
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


class ConfigError(ValueError):
    """Raised when config.yaml is missing a key, has a wrong type, or has an out-of-range value."""


# ---------------------------------------------------------------- dataclasses


@dataclass
class RunConfig:
    person: str
    garment: str
    category: str
    out_dir: str
    debug: bool
    pairs: str


@dataclass
class ParseModelConfig:
    id: str
    revision: str
    cache_dir: str
    device: str
    garment_label_ids: list[int]
    background_label_ids: list[int]
    arm_label_ids: list[int]
    lower_garment_label_ids: list[int]


@dataclass
class PoseModelConfig:
    backend: str
    model_path: str
    model_url: str
    min_visibility: float
    min_detection_confidence: float
    num_poses: int


@dataclass
class MattingModelConfig:
    backend: str


@dataclass
class GeneratorConfig:
    provider: str
    space: str
    model: str
    steps: int
    seed: int
    garment_description: str
    resolution: list[int]
    timeout_s: float
    retries: int
    max_api_calls: int
    garment_background_rgb: list[int]


@dataclass
class ModelsConfig:
    parse: ParseModelConfig
    pose: PoseModelConfig
    matting: MattingModelConfig
    generator: GeneratorConfig


@dataclass
class ValidationConfig:
    min_long_edge_px: int
    arm_torso_angle_min_deg: float
    arm_torso_angle_max_deg: float
    arms_close_action: str
    arms_wide_action: str
    max_persons: int
    require_full_torso: bool
    hip_below_frame_max_frac: float
    max_torso_yaw_deg: float
    max_shoulder_tilt_deg: float
    torso_inner_frac: float
    forearm_on_torso_min_frac: float
    forearms_on_torso_reject_count: int


@dataclass
class MaskConfig:
    dilate_frac: float
    feather_frac: float
    protect_hands_forearms: bool
    protect_label_ids: list[int]
    protect_yields_to_m_new_label_ids: list[int]
    stray_min_overlap_frac: float
    stray_lower_border_frac: float


@dataclass
class CategoryConfig:
    hem_frac_shoulder_to_hip: float
    shoulder_rise_frac: float
    sleeve_frac_upper_arm: float
    sleeve_width_frac: float
    collar_offset_frac: float
    neck_width_frac: float


@dataclass
class ColourMatchConfig:
    enabled: bool
    method: str


@dataclass
class GatesConfig:
    bleed_through_max: float
    boundary_halo_max: float
    colour_fidelity_min: float
    retry_on_fail: bool


@dataclass
class EvalConfig:
    persons_dir: str
    garments_dir: str
    manifest: str
    rubric: str
    reference_parse_dir: str
    reference_garment_label_ids: list[int]
    parse_iou_flag_below: float
    dataset_root: str
    curated_list: str
    lowres_test_long_edge_px: int
    subsample: int
    mode: str
    metrics: list[str]


@dataclass
class SecretsConfig:
    hf_token_env: str
    replicate_token_env: str
    fal_key_env: str
    fashn_key_env: str


@dataclass
class Config:
    run: RunConfig
    models: ModelsConfig
    validation: ValidationConfig
    mask: MaskConfig
    categories: dict[str, CategoryConfig]
    colour_match: ColourMatchConfig
    gates: GatesConfig
    eval: EvalConfig
    secrets: SecretsConfig


# ---------------------------------------------------------------- allowed values

PARSE_DEVICES = {"auto", "mps", "cpu"}
POSE_BACKENDS = {"mediapipe"}
MATTING_BACKENDS = {"rembg"}
GENERATOR_PROVIDERS = {"hf_space", "replicate", "fal", "fashn", "null"}
ARMS_CLOSE_ACTIONS = {"warn", "reject"}
COLOUR_MATCH_METHODS = {"skin_tone_reference"}
EVAL_MODES = {"paired", "unpaired"}
EVAL_METRICS = {"ssim", "lpips"}


# ---------------------------------------------------------------- building


def _check_type(value, expected, path: str):
    """Check a leaf value against a simple type annotation (str/int/float/bool/list[X])."""
    origin = typing.get_origin(expected)
    if origin is list:
        (item_type,) = typing.get_args(expected)
        if not isinstance(value, list):
            raise ConfigError(f"{path}: expected a list, got {type(value).__name__} ({value!r})")
        return [_check_type(v, item_type, f"{path}[{i}]") for i, v in enumerate(value)]
    # bool is a subclass of int in Python; never accept it where a number is expected.
    if expected is bool:
        if not isinstance(value, bool):
            raise ConfigError(f"{path}: expected true/false, got {value!r}")
        return value
    if expected is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path}: expected a number, got {value!r}")
        return float(value)
    if expected is int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ConfigError(f"{path}: expected an integer, got {value!r}")
        return value
    if expected is str:
        if not isinstance(value, str):
            raise ConfigError(f"{path}: expected a string, got {value!r}")
        return value
    raise TypeError(f"unsupported annotation {expected!r} at {path}")  # programming error, not a config error


def _build(cls, data, path: str):
    """Build dataclass `cls` from dict `data`. Every field is required; unknown keys warn."""
    if not isinstance(data, dict):
        raise ConfigError(f"{path or '<root>'}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    field_names = [f.name for f in dataclasses.fields(cls)]

    for key in data:
        if key not in field_names:
            warnings.warn(f"config: unknown key '{_join(path, key)}' is ignored", UserWarning, stacklevel=3)

    kwargs = {}
    for name in field_names:
        key_path = _join(path, name)
        if name not in data:
            raise ConfigError(f"{key_path}: required key is missing")
        value = data[name]
        expected = hints[name]
        if dataclasses.is_dataclass(expected):
            kwargs[name] = _build(expected, value, key_path)
        elif typing.get_origin(expected) is dict:
            _, value_cls = typing.get_args(expected)
            if not isinstance(value, dict) or not value:
                raise ConfigError(f"{key_path}: expected a non-empty mapping")
            kwargs[name] = {k: _build(value_cls, v, _join(key_path, k)) for k, v in value.items()}
        else:
            kwargs[name] = _check_type(value, expected, key_path)
    return cls(**kwargs)


def _join(path: str, key: str) -> str:
    return f"{path}.{key}" if path else key


# ---------------------------------------------------------------- range / value validation


def _require(condition: bool, path: str, message: str):
    if not condition:
        raise ConfigError(f"{path}: {message}")


def _one_of(value, allowed: set, path: str):
    _require(value in allowed, path, f"must be one of {sorted(allowed)}, got {value!r}")


def _between(value, lo, hi, path: str):
    _require(lo <= value <= hi, path, f"must be in [{lo}, {hi}], got {value!r}")


def _positive(value, path: str):
    _require(value > 0, path, f"must be > 0, got {value!r}")


def _non_negative(value, path: str):
    _require(value >= 0, path, f"must be >= 0, got {value!r}")


def validate(cfg: Config) -> None:
    """Range and cross-field checks. Raises ConfigError naming the offending key."""
    # run
    _require(bool(cfg.run.person), "run.person", "must not be empty")
    _require(bool(cfg.run.garment), "run.garment", "must not be empty")
    _require(cfg.run.category in cfg.categories, "run.category",
             f"'{cfg.run.category}' is not defined under categories: {sorted(cfg.categories)}")

    # models.parse
    _one_of(cfg.models.parse.device, PARSE_DEVICES, "models.parse.device")
    _require(len(cfg.models.parse.garment_label_ids) > 0, "models.parse.garment_label_ids", "must not be empty")
    for i, label in enumerate(cfg.models.parse.garment_label_ids):
        _non_negative(label, f"models.parse.garment_label_ids[{i}]")

    # models.pose
    _one_of(cfg.models.pose.backend, POSE_BACKENDS, "models.pose.backend")
    _between(cfg.models.pose.min_visibility, 0.0, 1.0, "models.pose.min_visibility")
    _between(cfg.models.pose.min_detection_confidence, 0.0, 1.0, "models.pose.min_detection_confidence")
    _require(cfg.models.pose.num_poses > cfg.validation.max_persons, "models.pose.num_poses",
             f"must be > validation.max_persons ({cfg.validation.max_persons}) so MULTIPLE_PERSONS can be detected")

    # models.matting
    _one_of(cfg.models.matting.backend, MATTING_BACKENDS, "models.matting.backend")

    # models.generator
    gen = cfg.models.generator
    _one_of(gen.provider, GENERATOR_PROVIDERS, "models.generator.provider")
    if gen.provider == "hf_space":
        _require(bool(gen.space), "models.generator.space", "must be set when provider is hf_space")
    _positive(gen.steps, "models.generator.steps")
    _require(len(gen.resolution) == 2, "models.generator.resolution", "must be [width, height]")
    for i, v in enumerate(gen.resolution):
        _positive(v, f"models.generator.resolution[{i}]")
    _positive(gen.timeout_s, "models.generator.timeout_s")
    _non_negative(gen.retries, "models.generator.retries")
    _non_negative(gen.max_api_calls, "models.generator.max_api_calls")
    _require(len(gen.garment_background_rgb) == 3, "models.generator.garment_background_rgb", "must be [r, g, b]")
    for i, v in enumerate(gen.garment_background_rgb):
        _between(v, 0, 255, f"models.generator.garment_background_rgb[{i}]")

    # validation
    v = cfg.validation
    _positive(v.min_long_edge_px, "validation.min_long_edge_px")
    _between(v.arm_torso_angle_min_deg, 0.0, 180.0, "validation.arm_torso_angle_min_deg")
    _between(v.arm_torso_angle_max_deg, 0.0, 180.0, "validation.arm_torso_angle_max_deg")
    _require(v.arm_torso_angle_min_deg < v.arm_torso_angle_max_deg, "validation.arm_torso_angle_min_deg",
             f"must be < arm_torso_angle_max_deg ({v.arm_torso_angle_max_deg})")
    _one_of(v.arms_close_action, ARMS_CLOSE_ACTIONS, "validation.arms_close_action")
    _one_of(v.arms_wide_action, ARMS_CLOSE_ACTIONS, "validation.arms_wide_action")
    _require(v.max_persons >= 1, "validation.max_persons", f"must be >= 1, got {v.max_persons}")
    _between(v.max_torso_yaw_deg, 0.0, 90.0, "validation.max_torso_yaw_deg")
    _between(v.max_shoulder_tilt_deg, 0.0, 90.0, "validation.max_shoulder_tilt_deg")
    _between(v.torso_inner_frac, 0.0, 1.0, "validation.torso_inner_frac")
    _between(v.forearm_on_torso_min_frac, 0.0, 1.0, "validation.forearm_on_torso_min_frac")
    _between(v.forearms_on_torso_reject_count, 1, 2, "validation.forearms_on_torso_reject_count")
    _between(v.hip_below_frame_max_frac, 0.0, 1.0, "validation.hip_below_frame_max_frac")

    # mask
    _between(cfg.mask.dilate_frac, 0.0, 1.0, "mask.dilate_frac")
    _between(cfg.mask.feather_frac, 0.0, 1.0, "mask.feather_frac")
    _between(cfg.mask.stray_min_overlap_frac, 0.0, 1.0, "mask.stray_min_overlap_frac")
    _between(cfg.mask.stray_lower_border_frac, 0.0, 1.0, "mask.stray_lower_border_frac")

    # categories
    for name, cat in cfg.categories.items():
        p = f"categories.{name}"
        _between(cat.hem_frac_shoulder_to_hip, 0.0, 3.0, f"{p}.hem_frac_shoulder_to_hip")
        _between(cat.sleeve_frac_upper_arm, 0.0, 1.0, f"{p}.sleeve_frac_upper_arm")
        _between(cat.collar_offset_frac, 0.0, 1.0, f"{p}.collar_offset_frac")
        _between(cat.shoulder_rise_frac, 0.0, 1.0, f"{p}.shoulder_rise_frac")
        _between(cat.sleeve_width_frac, 0.0, 2.0, f"{p}.sleeve_width_frac")
        _between(cat.neck_width_frac, 0.0, 1.0, f"{p}.neck_width_frac")

    # colour_match
    _one_of(cfg.colour_match.method, COLOUR_MATCH_METHODS, "colour_match.method")

    # gates
    _between(cfg.gates.bleed_through_max, 0.0, 1.0, "gates.bleed_through_max")
    _between(cfg.gates.boundary_halo_max, 0.0, 1.0, "gates.boundary_halo_max")
    _between(cfg.gates.colour_fidelity_min, 0.0, 1.0, "gates.colour_fidelity_min")

    # eval
    _positive(cfg.eval.subsample, "eval.subsample")
    _between(cfg.eval.parse_iou_flag_below, 0.0, 1.0, "eval.parse_iou_flag_below")
    _positive(cfg.eval.lowres_test_long_edge_px, "eval.lowres_test_long_edge_px")
    _one_of(cfg.eval.mode, EVAL_MODES, "eval.mode")
    for i, m in enumerate(cfg.eval.metrics):
        _one_of(m, EVAL_METRICS, f"eval.metrics[{i}]")

    # secrets: names only. Reject anything that looks like a pasted credential.
    for f in dataclasses.fields(SecretsConfig):
        name = getattr(cfg.secrets, f.name)
        _require(name.isidentifier() and name.upper() == name, f"secrets.{f.name}",
                 "must be an UPPER_CASE environment variable NAME, never the secret value itself")


# ---------------------------------------------------------------- public API


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    """Load and validate config.yaml. Fails loudly, naming the offending key."""
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open() as fh:
        data = yaml.safe_load(fh)
    if data is None:
        raise ConfigError(f"config file is empty: {path}")
    cfg = _build(Config, data, "")
    validate(cfg)
    return cfg


def resolve_secret(cfg: Config, field: str) -> str:
    """Return the value of the environment variable named by cfg.secrets.<field>.

    .env (gitignored) is loaded first. Raises ConfigError if the variable is unset or empty.
    """
    load_dotenv(PROJECT_ROOT / ".env")
    env_name = getattr(cfg.secrets, field)
    value = os.environ.get(env_name, "")
    if not value:
        raise ConfigError(f"secrets.{field}: environment variable {env_name} is not set (put it in .env)")
    return value


def project_path(p: str | Path) -> Path:
    """Resolve a config path relative to the project root (absolute paths pass through)."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p
