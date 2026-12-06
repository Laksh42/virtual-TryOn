"""Virtual try-on entrypoint. Reads config.yaml and runs the pipeline.

    python tryon.py                                   # one run, inputs from config.yaml `run:`
    python tryon.py --person eval/persons/p12.jpg --garment eval/garments/g05.jpg
    python tryon.py --batch                           # every manifest row (paired: pNN + gNN)
    python tryon.py --config experiments/x.yaml

Overrides exist only for `run.*` keys (CLAUDE.md §7.4). They apply to this invocation only, are never
written back to the config, and every active override is recorded in run.json under `overrides`.

Built so far: Phase 1 (load, validate). Later stages are added phase by phase; until then a run that
passes validation ends with status "partial".
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

from config_schema import DEFAULT_CONFIG_PATH, ConfigError, load_config, project_path, validate as validate_config
from pipeline import pose as pose_mod
from pipeline.images import load_image
from pipeline.validate import validate

STAGES_BUILT = ["validate"]
RUN_OVERRIDE_FLAGS = {  # argparse dest -> config key
    "person": "run.person",
    "garment": "run.garment",
    "category": "run.category",
    "out_dir": "run.out_dir",
    "debug": "run.debug",
}


# ---------------------------------------------------------------- helpers


def _now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _ms(t0: float) -> int:
    return round((time.perf_counter() - t0) * 1000)


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_json_default) + "\n")


def _json_default(o):
    if hasattr(o, "item"):  # numpy scalars
        return o.item()
    if hasattr(o, "tolist"):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _unique_dir(parent: Path, name: str) -> Path:
    path, k = parent / name, 2
    while path.exists():
        path, k = parent / f"{name}_{k}", k + 1
    path.mkdir(parents=True)
    return path


def _rel(p: Path) -> str:
    p = Path(p).resolve()
    try:
        return str(p.relative_to(project_path(".").resolve()))
    except ValueError:
        return str(p)


def apply_overrides(cfg, args) -> dict:
    """Apply run.* CLI overrides to cfg in memory. Returns {config_key: value} of the active ones."""
    active = {}
    for dest, key in RUN_OVERRIDE_FLAGS.items():
        value = getattr(args, dest)
        if value is not None:
            setattr(cfg.run, key.split(".", 1)[1], value)
            active[key] = value
    if active:
        validate_config(cfg)  # e.g. an overridden category must exist under categories:
    return active


# ---------------------------------------------------------------- one run


def run_one(cfg, config_path: Path, person: Path, garment: Path, out_root: Path, landmarker,
            overrides: dict, extra: dict | None = None) -> dict:
    """Run the pipeline for one (person, garment) pair. Always writes run.json; never raises."""
    t_total = time.perf_counter()
    run_dir = _unique_dir(out_root, f"run_{_now_stamp()}_{person.stem}_{garment.stem}")
    record = {
        "run_id": run_dir.name,
        "inputs": {"person": _rel(person), "garment": _rel(garment), "category": cfg.run.category},
        "status": None,
        "rejection_code": None,
        "rejection_detail": None,
        "flags": [],
        "quality": None,
        "timing_ms": {},
        "model": {"name": f"{cfg.models.generator.provider}:{cfg.models.generator.space or cfg.models.generator.model}",
                  "version": None},
        "pose_model": cfg.models.pose.model_path,
        "overrides": overrides,
        "config": {"path": _rel(config_path), "sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest()},
        "stages_completed": [],
    }
    if extra:
        record.update(extra)
    validation = None
    try:
        t = time.perf_counter()
        image = load_image(person)
        load_image(garment, alpha_background=cfg.models.generator.garment_background_rgb)  # fail early if unreadable
        record["timing_ms"]["load"] = _ms(t)

        poses = None
        if max(image.shape[:2]) >= cfg.validation.min_long_edge_px:  # skip the model on frames rejected anyway
            t = time.perf_counter()
            poses = pose_mod.detect_poses(landmarker, image)
            record["timing_ms"]["pose"] = _ms(t)

        t = time.perf_counter()
        validation = validate(image, poses, cfg.validation, cfg.models.pose.min_visibility)
        record["timing_ms"]["validate"] = _ms(t)
        record["flags"] = validation["flags"]
        record["stages_completed"].append("validate")

        if not validation["passed"]:
            record["status"] = "rejected"
            record["rejection_code"] = validation["rejection_code"]
            record["rejection_detail"] = validation["detail"]
        else:
            record["status"] = "partial"  # later stages not built yet (Phase 1)
    except Exception as exc:  # noqa: BLE001 — a run must always leave a record
        record["status"] = "error"
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["traceback"] = traceback.format_exc()
    record["timing_ms"]["total"] = _ms(t_total)

    if cfg.run.debug and validation is not None:
        _write_json(run_dir / "debug" / "01_validation.json", validation)
    _write_json(run_dir / "run.json", record)
    record["_run_dir"] = run_dir
    record["_validation"] = validation
    return record


# ---------------------------------------------------------------- batch


def run_batch(cfg, config_path: Path, landmarker, overrides: dict) -> int:
    """Paired batch over every manifest row. Writes summary.csv + arm-angle plot into the batch folder."""
    manifest = project_path(cfg.eval.manifest)
    with manifest.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    batch_dir = _unique_dir(project_path(cfg.run.out_dir), f"batch_{_now_stamp()}")
    print(f"batch: {len(rows)} rows from {_rel(manifest)} -> {_rel(batch_dir)}")

    summary = []
    for row in rows:
        rec = run_one(cfg, config_path, project_path(row["person"]), project_path(row["garment"]), batch_dir,
                      landmarker, overrides, extra={"manifest_id": row["id"]})
        meas = (rec["_validation"] or {}).get("measurements", {})
        angles = meas.get("arm_torso_angle_deg", {})
        forearms = meas.get("forearm_on_torso_frac", {})
        expect_reject = row.get("expect_reject", "").strip().lower() == "true"
        rejected = rec["status"] == "rejected"
        summary.append({
            "id": row["id"],
            "status": rec["status"],
            "rejection_code": rec["rejection_code"] or "",
            "detail": rec["rejection_detail"] or rec.get("error", ""),
            "flags": " ".join(rec["flags"]),
            "expect_reject": expect_reject,
            "as_expected": expect_reject == rejected and rec["status"] != "error",
            "arm_left_deg": _fmt(angles.get("left")),
            "arm_right_deg": _fmt(angles.get("right")),
            "torso_yaw_deg": _fmt(meas.get("torso_yaw_deg")),
            "shoulder_tilt_deg": _fmt(meas.get("shoulder_tilt_deg")),
            "forearm_on_torso_left": _fmt(forearms.get("left")),
            "forearm_on_torso_right": _fmt(forearms.get("right")),
            "notes": row.get("notes", ""),
            "run_dir": rec["_run_dir"].name,
        })
        mark = "ok " if summary[-1]["as_expected"] else "!! "
        print(f"  {mark}{row['id']:>4}  {rec['status']:<8} {rec['rejection_code'] or '':<18} {' '.join(rec['flags'])}")

    with (batch_dir / "summary.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    _plot_distributions(summary, cfg.validation, batch_dir / "validation_distributions.png")

    unexpected = [s["id"] for s in summary if not s["as_expected"]]
    print(f"done: {len(summary)} runs, {sum(s['status'] == 'rejected' for s in summary)} rejected, "
          f"{len(unexpected)} not as expected {unexpected}")
    print(f"summary: {_rel(batch_dir / 'summary.csv')}")
    return 0 if not unexpected else 1


def _fmt(x):
    return "" if x is None else round(float(x), 1)


def _plot_distributions(summary: list[dict], v, path: Path) -> None:
    """Strip charts of the measured validation quantities with the current thresholds drawn in."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [
        ("arm-torso angle (deg), both arms", ["arm_left_deg", "arm_right_deg"],
         [(v.arm_torso_angle_min_deg, "min"), (v.arm_torso_angle_max_deg, "max")]),
        ("torso yaw (deg)", ["torso_yaw_deg"], [(v.max_torso_yaw_deg, "max")]),
        ("shoulder tilt (deg)", ["shoulder_tilt_deg"], [(v.max_shoulder_tilt_deg, "max")]),
        ("forearm fraction over torso, both arms", ["forearm_on_torso_left", "forearm_on_torso_right"],
         [(v.forearm_on_torso_min_frac, "occluding")]),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, 2.6 * len(panels)))
    for ax, (title, cols, lines) in zip(axes, panels):
        for s in summary:
            for c in cols:
                if s[c] == "":
                    continue
                colour = "tab:red" if s["expect_reject"] else "tab:blue"
                ax.plot(s[c], 0, "|", markersize=28, color=colour, alpha=0.7)
                ax.annotate(s["id"], (s[c], 0), xytext=(0, 18 if "left" in c or len(cols) == 1 else -26),
                            textcoords="offset points", ha="center", fontsize=6, rotation=90)
        for x, label in lines:
            ax.axvline(x, color="tab:orange", linestyle="--")
            ax.annotate(f"{label} {x:g}", (x, 0.8), xycoords=("data", "axes fraction"), color="tab:orange", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_yticks([])
        ax.set_ylim(-1, 1)
    fig.suptitle("Validation measurements per image (red = expected reject)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Virtual try-on prototype", allow_abbrev=False)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="path to config yaml")
    parser.add_argument("--batch", action="store_true", help="run every manifest row (paired)")
    parser.add_argument("--person", help="override run.person")
    parser.add_argument("--garment", help="override run.garment")
    parser.add_argument("--category", help="override run.category")
    parser.add_argument("--out-dir", dest="out_dir", help="override run.out_dir")
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=None, help="override run.debug")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    try:
        cfg = load_config(config_path)
        overrides = apply_overrides(cfg, args)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2

    model_path = pose_mod.ensure_model(project_path(cfg.models.pose.model_path), cfg.models.pose.model_url)
    landmarker = pose_mod.load_landmarker(model_path, cfg.models.pose.num_poses,
                                          cfg.models.pose.min_detection_confidence)

    try:
        if args.batch:
            return run_batch(cfg, config_path, landmarker, overrides)
        rec = run_one(cfg, config_path, project_path(cfg.run.person), project_path(cfg.run.garment),
                      project_path(cfg.run.out_dir), landmarker, overrides)
    finally:
        landmarker.close()
    print(f"{rec['status']}: {rec['rejection_code'] or ''} {rec['rejection_detail'] or ''} flags={rec['flags']}")
    if rec["status"] == "error":
        print(rec["error"], file=sys.stderr)
    print(f"run folder: {_rel(rec['_run_dir'])}")
    return 0 if rec["status"] in ("ok", "partial", "rejected") else 1


if __name__ == "__main__":
    sys.exit(main())
