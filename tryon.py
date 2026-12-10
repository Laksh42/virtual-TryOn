"""Virtual try-on entrypoint. Reads config.yaml and runs the pipeline.

    python tryon.py                                   # one run, inputs from config.yaml `run:`
    python tryon.py --person eval/persons/p12.jpg --garment eval/garments/g05.jpg
    python tryon.py --batch                           # every manifest row (paired: pNN + gNN)
    python tryon.py --config experiments/x.yaml

Overrides exist only for `run.*` keys (CLAUDE.md §7.4). They apply to this invocation only, are never
written back to the config, and every active override is recorded in run.json under `overrides`.

Built so far: Phase 1 (load, validate), Phase 2 (parse, pose overlays), Phase 3 (masks), Phase 4 (composite,
preservation check -> result.png), Phase 5 (hosted generator: IDM-VTON Space, our mask). Later stages are added phase
by phase; a run that completes them ends with status "ok".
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

import numpy as np

from config_schema import (DEFAULT_CONFIG_PATH, ConfigError, load_config, project_path, resolve_secret,
                           validate as validate_config)
from pipeline import composite as composite_mod
from pipeline import generate as gen_mod
from pipeline import masks as masks_mod
from pipeline import parse as parse_mod
from pipeline import pose as pose_mod
from pipeline.images import load_image, save_image, side_by_side
from pipeline.validate import inner_torso_polygon, validate

STAGES_BUILT = ["validate", "parse", "pose", "masks", "generate", "colour_match", "composite"]
REVIEW_TILE_HEIGHT = 320   # display-only: tile height in the batch review contact sheets
REVIEW_SHEET_COLUMNS = 10  # display-only
AGNOSTIC_GREY = 128        # display-only: fill for 05_agnostic.png (the Space builds its own agnostic internally)
RUN_OVERRIDE_FLAGS = {  # argparse dest -> config key
    "person": "run.person",
    "garment": "run.garment",
    "category": "run.category",
    "out_dir": "run.out_dir",
    "debug": "run.debug",
    "pairs": "run.pairs",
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


def _generator_name(gen) -> str:
    if gen.provider == "null":
        return "null"
    return f"{gen.provider}:{gen.space if gen.provider == 'hf_space' else gen.model}"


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


def load_models(cfg) -> dict:
    """Load every model once (reused across a batch)."""
    model_path = pose_mod.ensure_model(project_path(cfg.models.pose.model_path), cfg.models.pose.model_url)
    landmarker = pose_mod.load_landmarker(model_path, cfg.models.pose.num_poses,
                                          cfg.models.pose.min_detection_confidence)
    parser = parse_mod.load_parser(cfg.models.parse.id, cfg.models.parse.revision,
                                   project_path(cfg.models.parse.cache_dir), cfg.models.parse.device,
                                   cfg.models.parse.garment_label_ids)
    token = resolve_secret(cfg, "hf_token_env") if cfg.models.generator.provider == "hf_space" else None
    return {"landmarker": landmarker, "parser": parser, "gen_state": gen_mod.new_state(), "gen_token": token}


def _reference_parse_path(cfg, person: Path, manifest_id: str | None) -> Path | None:
    """VITON-HD's own parse map for this person, if we have it (pre-screen only)."""
    path = project_path(cfg.eval.reference_parse_dir) / f"{manifest_id or person.stem}.png"
    return path if path.is_file() else None


def run_one(cfg, config_path: Path, person: Path, garment: Path, out_root: Path, models: dict,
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
        "model": {"name": _generator_name(cfg.models.generator), "version": None},
        "pose_model": cfg.models.pose.model_path,
        "overrides": overrides,
        "config": {"path": _rel(config_path), "sha256": hashlib.sha256(Path(config_path).read_bytes()).hexdigest()},
        "stages_completed": [],
    }
    if extra:
        record.update(extra)
    validation = None
    review = {}  # in-memory panels for batch contact sheets
    try:
        t = time.perf_counter()
        image = load_image(person)
        garment_img = load_image(garment, alpha_background=cfg.models.generator.garment_background_rgb)
        record["timing_ms"]["load"] = _ms(t)

        poses = None
        if max(image.shape[:2]) >= cfg.validation.min_long_edge_px:  # skip the model on frames rejected anyway
            t = time.perf_counter()
            poses = pose_mod.detect_poses(models["landmarker"], image)
            record["timing_ms"]["pose"] = _ms(t)

        t = time.perf_counter()
        validation = validate(image, poses, cfg.validation, cfg.models.pose.min_visibility)
        record["timing_ms"]["validate"] = _ms(t)
        record["flags"] = validation["flags"]
        record["stages_completed"].append("validate")

        if poses:
            torso_poly = inner_torso_polygon(poses[0], cfg.validation.torso_inner_frac)
            pose_img = pose_mod.pose_overlay(image, poses[0], cfg.models.pose.min_visibility, torso_poly,
                                             validation.get("measurements"))
            review["pose"] = pose_img
            record["stages_completed"].append("pose")
            if cfg.run.debug:
                save_image(pose_img, run_dir / "debug" / "03_pose_overlay.png")

        if not validation["passed"]:
            record["status"] = "rejected"
            record["rejection_code"] = validation["rejection_code"]
            record["rejection_detail"] = validation["detail"]
        else:
            t = time.perf_counter()
            labels = parse_mod.parse_image(models["parser"], image)
            garment_region = parse_mod.garment_mask(labels, cfg.models.parse.garment_label_ids)
            record["timing_ms"]["parse"] = _ms(t)
            id2label = models["parser"][3]
            parse_info = {
                "model": f"{cfg.models.parse.id}@{cfg.models.parse.revision[:12]}",
                "garment_label_ids": cfg.models.parse.garment_label_ids,
                "garment_px_frac": round(float(garment_region.mean()), 4),
                "label_px_frac": {id2label[int(k)]: round(float(v) / labels.size, 4)
                                  for k, v in zip(*np.unique(labels, return_counts=True))},
                "garment_components": parse_mod.garment_components(garment_region),
                "reference_iou": None,
            }
            ref_path = _reference_parse_path(cfg, person, record.get("manifest_id"))
            if ref_path is not None:
                iou = parse_mod.garment_iou(garment_region, parse_mod.load_reference_labels(ref_path),
                                            cfg.eval.reference_garment_label_ids)
                parse_info["reference_iou"] = None if iou is None else round(iou, 4)
                if iou is not None and iou < cfg.eval.parse_iou_flag_below:
                    record["flags"].append("parse_differs_from_reference")
            record["parse"] = parse_info
            record["stages_completed"].append("parse")
            review["garment"] = parse_mod.garment_highlight(image, garment_region)
            if cfg.run.debug:
                save_image(parse_mod.parse_overlay(image, labels, garment_region, id2label),
                           run_dir / "debug" / "02_parse_overlay.png")
                save_image(labels, run_dir / "debug" / "02_parse_labels.png")  # raw label ids, reused in Phase 3

            t = time.perf_counter()
            masks = masks_mod.build_masks(labels, poses[0], cfg.mask, cfg.categories[cfg.run.category],
                                          cfg.models.parse)
            record["timing_ms"]["mask"] = _ms(t)
            record["masks"] = masks["summary"]
            record["stages_completed"].append("masks")
            if masks["summary"]["stray_pieces_dropped"]:
                record["flags"].append("stray_garment_pieces_dropped")
            overlays = masks_mod.mask_overlays(image, masks)
            review["mask"] = overlays.pop("_combined")
            if cfg.run.debug:
                for name, img in overlays.items():
                    save_image(img, run_dir / "debug" / name)

            m_edit = masks["m_edit"]
            if cfg.run.debug:  # what the generator is asked to repaint: M_edit greyed out
                agnostic = image.copy()
                agnostic[m_edit] = AGNOSTIC_GREY
                save_image(agnostic, run_dir / "debug" / "05_agnostic.png")
            t = time.perf_counter()
            generated, gen_info = gen_mod.generate(cfg.models.generator, image, garment_img, m_edit,
                                                   models["gen_state"], models.get("gen_token"))
            record["timing_ms"]["generate"] = _ms(t)
            record["generator"] = gen_info
            record["model"]["version"] = gen_info.get("space_sha")
            if generated.shape != image.shape:
                raise ValueError(f"generator returned {generated.shape}, expected {image.shape}")
            record["stages_completed"].append("generate")
            if cfg.run.debug:
                save_image(generated, run_dir / "debug" / "07_generated_raw.png")

            t = time.perf_counter()
            matched, cm_info = composite_mod.colour_match(generated, image, m_edit, cfg.colour_match,
                                                          cfg.models.generator.provider)
            record["colour_match"] = cm_info
            record["stages_completed"].append("colour_match")
            if cfg.run.debug:
                save_image(matched, run_dir / "debug" / "08_colour_matched.png")
            result = composite_mod.composite(image, matched, m_edit, masks["summary"]["feather_px"])
            preservation = composite_mod.check_preservation(result, image, m_edit)  # raises if violated
            preservation["result_identical_to_source"] = bool(np.array_equal(result, image))
            record["preservation"] = preservation
            record["timing_ms"]["composite"] = _ms(t)
            record["stages_completed"].append("composite")
            save_image(result, run_dir / "result.png")
            review["tryon"] = (image, garment_img, result)
            record["status"] = "ok"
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
    record["_review"] = review
    return record


# ---------------------------------------------------------------- batch


def run_batch(cfg, config_path: Path, models: dict, overrides: dict) -> int:
    """Paired batch over every manifest row. Writes summary.csv, the validation plot and review sheets."""
    manifest = project_path(cfg.eval.manifest)
    with manifest.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    source = _rel(manifest)
    if cfg.run.pairs:
        rows, source = _pair_rows(rows, project_path(cfg.run.pairs)), _rel(project_path(cfg.run.pairs))
    batch_dir = _unique_dir(project_path(cfg.run.out_dir), f"batch_{_now_stamp()}")
    print(f"batch: {len(rows)} runs from {source} -> {_rel(batch_dir)}  (generator: {_generator_name(cfg.models.generator)})")

    summary = []
    tiles = {"garment": [], "pose": [], "mask": [], "tryon": []}
    for row in rows:
        rec = run_one(cfg, config_path, project_path(row["person"]), project_path(row["garment"]), batch_dir,
                      models, overrides, extra={"manifest_id": row["id"], "garment_id": row.get("garment_id", row["id"])})
        iou = (rec.get("parse") or {}).get("reference_iou")
        if "tryon" in rec["_review"]:
            person_img, garment_img, result = rec["_review"].pop("tryon")
            tiles["tryon"].append((0, f"{row['id']} + {row.get('garment_id', row['id'])}",
                                   side_by_side([person_img, garment_img, result], height=person_img.shape[0], gap_px=6)))
        for kind, panel in rec["_review"].items():
            label = row["id"] if kind != "garment" or iou is None else f"{row['id']} IoU {iou:.2f}"
            tiles[kind].append((iou if kind == "garment" else 0, label, panel))
        meas = (rec["_validation"] or {}).get("measurements", {})
        angles = meas.get("arm_torso_angle_deg", {})
        forearms = meas.get("forearm_on_torso_frac", {})
        expect_reject = row.get("expect_reject", "").strip().lower() == "true"
        rejected = rec["status"] == "rejected"
        summary.append({
            "id": row["id"],
            "garment_id": row.get("garment_id", row["id"]),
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
            "parse_garment_px_frac": (rec.get("parse") or {}).get("garment_px_frac", ""),
            "parse_iou_vs_reference": "" if iou is None else iou,
            "parse_components": ((rec.get("parse") or {}).get("garment_components") or {}).get("count", ""),
            "parse_stray_px_frac": ((rec.get("parse") or {}).get("garment_components") or {}).get("stray_px_frac", ""),
            "parse_ms": rec["timing_ms"].get("parse", ""),
            "m_old_px_frac": ((rec.get("masks") or {}).get("px_frac") or {}).get("m_old", ""),
            "m_new_px_frac": ((rec.get("masks") or {}).get("px_frac") or {}).get("m_new", ""),
            "m_edit_px_frac": ((rec.get("masks") or {}).get("px_frac") or {}).get("m_edit", ""),
            "stray_pieces_dropped": len((rec.get("masks") or {}).get("stray_pieces_dropped", [])) if rec.get("masks") else "",
            "mask_ms": rec["timing_ms"].get("mask", ""),
            "outside_edit_changed_px": (rec.get("preservation") or {}).get("outside_edit_changed_px", ""),
            "result_identical_to_source": (rec.get("preservation") or {}).get("result_identical_to_source", ""),
            "generate_ms": rec["timing_ms"].get("generate", ""),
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
    # Parse review: worst agreement with the VITON-HD reference first, so problems surface at the top.
    garment_tiles = sorted(tiles["garment"], key=lambda t: (t[0] is None, t[0] if t[0] is not None else 0))
    _review_sheet(garment_tiles, batch_dir / "parse_review_sheet.png")
    _review_sheet(tiles["pose"], batch_dir / "pose_review_sheet.png")
    _review_sheet(tiles["mask"], batch_dir / "mask_review_sheet.png")
    _review_sheet(tiles["tryon"], batch_dir / "tryon_review_sheet.png", columns=2)

    unexpected = [s["id"] for s in summary if not s["as_expected"]]
    print(f"done: {len(summary)} runs, {sum(s['status'] == 'rejected' for s in summary)} rejected, "
          f"{len(unexpected)} not as expected {unexpected}")
    ious = [s["parse_iou_vs_reference"] for s in summary if s["parse_iou_vs_reference"] != ""]
    if ious:
        low = [s["id"] for s in summary if s["parse_iou_vs_reference"] != ""
               and s["parse_iou_vs_reference"] < cfg.eval.parse_iou_flag_below]
        print(f"parse vs VITON-HD reference: median IoU {float(np.median(ious)):.3f}, min {min(ious):.3f}; "
              f"below {cfg.eval.parse_iou_flag_below}: {low}")
    composited = [s for s in summary if s["outside_edit_changed_px"] != ""]
    if composited:
        violations = [s["id"] for s in composited if s["outside_edit_changed_px"] != 0]
        identical = sum(s["result_identical_to_source"] is True for s in composited)
        print(f"preservation: {len(composited)} composited, outside-M_edit violations {violations or 'none'}; "
              f"result identical to source: {identical}/{len(composited)}")
    print(f"summary: {_rel(batch_dir / 'summary.csv')}")
    return 0 if not unexpected else 1


def _pair_rows(manifest_rows: list[dict], pairs_path: Path) -> list[dict]:
    """Batch rows from a person_id,garment_id CSV (pNN, gNN). Person attributes come from the person's row."""
    by_person = {r["id"]: r for r in manifest_rows}
    by_garment = {Path(r["garment"]).stem: r for r in manifest_rows}
    if not pairs_path.is_file():
        raise ConfigError(f"run.pairs: file not found: {pairs_path}")
    with pairs_path.open(newline="") as fh:
        pairs = list(csv.DictReader(fh))
    rows = []
    for p in pairs:
        pid, gid = p["person_id"].strip(), p["garment_id"].strip()
        if pid not in by_person:
            raise ConfigError(f"run.pairs: unknown person_id '{pid}' in {pairs_path.name}")
        if gid not in by_garment:
            raise ConfigError(f"run.pairs: unknown garment_id '{gid}' in {pairs_path.name}")
        g = by_garment[gid]
        if g["id"] != pid and g.get("garment_in_scope", "").lower() != "true":
            raise ConfigError(f"run.pairs: garment {gid} is not garment_in_scope (D-018)")
        rows.append({**by_person[pid], "garment": g["garment"], "garment_id": gid})
    return rows


def _review_sheet(tiles: list, path: Path, columns: int = REVIEW_SHEET_COLUMNS) -> None:
    """Grid of labelled panels (display only)."""
    if not tiles:
        return
    rows = []
    for i in range(0, len(tiles), columns):
        chunk = tiles[i:i + columns]
        rows.append(side_by_side([t[2] for t in chunk], height=REVIEW_TILE_HEIGHT, labels=[t[1] for t in chunk],
                                 gap_px=4))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 4), (0, width - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
    save_image(np.concatenate(rows, axis=0), path)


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
    parser.add_argument("--pairs", help="override run.pairs (batch: CSV of person_id,garment_id)")
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    try:
        cfg = load_config(config_path)
        overrides = apply_overrides(cfg, args)
    except ConfigError as exc:
        print(f"CONFIG ERROR: {exc}", file=sys.stderr)
        return 2

    models = load_models(cfg)
    try:
        if args.batch:
            try:
                return run_batch(cfg, config_path, models, overrides)
            except ConfigError as exc:
                print(f"CONFIG ERROR: {exc}", file=sys.stderr)
                return 2
        rec = run_one(cfg, config_path, project_path(cfg.run.person), project_path(cfg.run.garment),
                      project_path(cfg.run.out_dir), models, overrides)
    finally:
        models["landmarker"].close()
    print(f"{rec['status']}: {rec['rejection_code'] or ''} {rec['rejection_detail'] or ''} flags={rec['flags']}")
    if rec["status"] == "error":
        print(rec["error"], file=sys.stderr)
    print(f"run folder: {_rel(rec['_run_dir'])}")
    return 0 if rec["status"] in ("ok", "partial", "rejected") else 1


if __name__ == "__main__":
    sys.exit(main())
