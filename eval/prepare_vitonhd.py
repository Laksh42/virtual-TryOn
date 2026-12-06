"""Copy the curated eval set from the VITON-HD test split into eval/, plus synthetic reject cases.

Run from the project root:
    python eval/prepare_vitonhd.py                   # full build; external drive must be connected
    python eval/prepare_vitonhd.py --force           # rebuild (wipes eval/persons, eval/garments, eval/reference_parse)
    python eval/prepare_vitonhd.py --synthetic-only  # only (re)create the synthetic cases from local files; no drive

The ids come from eval.curated_list (eval/curated_ids.csv, D-018), in file order -> p01..pNN.
Person i and garment i are the SAME VITON-HD id, i.e. a paired sample (the person is wearing that garment).
Unpaired runs combine person i with garment j != i; only garments with garment_in_scope=true may be used.
Synthetic cases (source != viton_hd_test) are appended after the curated ids.

Dataset files are copied byte-for-byte (no re-encoding) so the eval images are exactly the dataset's.
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config_schema import load_config, project_path  # noqa: E402
from pipeline.images import load_image, save_image  # noqa: E402

MANIFEST_COLUMNS = [
    "id", "person", "garment", "dataset_id",
    "build", "source_garment_type", "source_garment_volume", "source_garment_tone", "hair_occlusion",
    "foreign_object", "pose", "lighting", "skin_tone", "expect_reject", "garment_in_scope", "source", "notes",
]
CURATED_COLUMNS = ["dataset_id", "source_garment_type", "source_garment_volume", "build",
                   "hair_occlusion", "expect_reject", "garment_in_scope", "notes"]
SOURCE_TAG = "viton_hd_test"
LOWRES_TAG = "synthetic_lowres"


def read_curated(cfg) -> list[dict]:
    with project_path(cfg.eval.curated_list).open(newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != CURATED_COLUMNS:
            raise SystemExit(f"ERROR: {cfg.eval.curated_list} columns must be {CURATED_COLUMNS}")
        curated = list(reader)
    ids = [r["dataset_id"] for r in curated]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"ERROR: duplicate dataset_id in {cfg.eval.curated_list}")
    if len(curated) != cfg.eval.subsample:
        raise SystemExit(f"ERROR: {cfg.eval.curated_list} has {len(curated)} ids, eval.subsample is {cfg.eval.subsample}")
    return curated


def copy_curated(cfg, curated: list[dict], force: bool) -> list[dict]:
    """Copy person/garment/parse for each curated id. Returns manifest rows."""
    root = Path(cfg.eval.dataset_root)
    image_dir, cloth_dir, parse_dir = root / "image", root / "cloth", root / "image-parse-v3"
    for d in (image_dir, cloth_dir, parse_dir):
        if not d.is_dir():
            raise SystemExit(f"ERROR: {d} not found — is the external drive connected? (eval.dataset_root)")
    missing = [c["dataset_id"] for c in curated if not all(
        (d / f"{c['dataset_id']}{ext}").is_file() for d, ext in ((image_dir, ".jpg"), (cloth_dir, ".jpg"),
                                                                  (parse_dir, ".png")))]
    if missing:
        raise SystemExit(f"ERROR: ids missing from dataset: {missing}")

    persons_out = project_path(cfg.eval.persons_dir)
    garments_out = project_path(cfg.eval.garments_dir)
    parse_out = project_path(cfg.eval.reference_parse_dir)
    existing = [p for p in persons_out.glob("*") if p.name != ".gitkeep"]
    if existing and not force:
        raise SystemExit(f"ERROR: {persons_out} already has {len(existing)} files; pass --force to rebuild")
    for d in (persons_out, garments_out, parse_out):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*"):
            if f.name != ".gitkeep":
                f.unlink()

    rows = []
    for i, c in enumerate(curated, start=1):
        pid, gid = person_id(i, len(curated)), f"g{i:0{id_width(len(curated))}d}"
        shutil.copy2(image_dir / f"{c['dataset_id']}.jpg", persons_out / f"{pid}.jpg")
        shutil.copy2(cloth_dir / f"{c['dataset_id']}.jpg", garments_out / f"{gid}.jpg")
        shutil.copy2(parse_dir / f"{c['dataset_id']}.png", parse_out / f"{pid}.png")
        row = {k: c[k] for k in CURATED_COLUMNS}
        row.update(id=pid, person=f"{cfg.eval.persons_dir}/{pid}.jpg",
                   garment=f"{cfg.eval.garments_dir}/{gid}.jpg", source=SOURCE_TAG)
        rows.append(row)
    return rows


def id_width(n_curated: int) -> int:
    return max(2, len(str(n_curated + 1)))


def person_id(i: int, n_curated: int) -> str:
    return f"p{i:0{id_width(n_curated)}d}"


def add_synthetic(cfg, rows: list[dict], n_curated: int) -> list[dict]:
    """Append the deliberate-failure low-resolution case: the first curated person downscaled (lossless PNG)."""
    base = rows[0]
    lowres_id = person_id(n_curated + 1, n_curated)
    src = load_image(project_path(base["person"]))
    scale = cfg.eval.lowres_test_long_edge_px / max(src.shape[:2])
    small = cv2.resize(src, (round(src.shape[1] * scale), round(src.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    rel = f"{cfg.eval.persons_dir}/{lowres_id}.png"
    save_image(small, project_path(rel))
    return rows + [dict(
        id=lowres_id, person=rel, garment=base["garment"], dataset_id=base["dataset_id"],
        source_garment_type=base["source_garment_type"], source_garment_volume=base["source_garment_volume"],
        expect_reject="true", garment_in_scope="true", source=LOWRES_TAG,
        notes=f"HARD CASE: {base['id']} downscaled to {cfg.eval.lowres_test_long_edge_px} px long edge; "
              "must be rejected RESOLUTION_TOO_LOW")]


def write_manifest(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in MANIFEST_COLUMNS})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite an existing eval set")
    parser.add_argument("--synthetic-only", action="store_true",
                        help="keep the copied dataset rows, only (re)create synthetic cases; drive not needed")
    args = parser.parse_args()

    cfg = load_config()
    curated = read_curated(cfg)
    manifest_path = project_path(cfg.eval.manifest)

    if args.synthetic_only:
        with manifest_path.open(newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r["source"] == SOURCE_TAG]
        if len(rows) != len(curated):
            raise SystemExit(f"ERROR: manifest has {len(rows)} dataset rows, expected {len(curated)}; run a full build")
    else:
        rows = copy_curated(cfg, curated, args.force)

    rows = add_synthetic(cfg, rows, len(curated))
    write_manifest(manifest_path, rows)
    print(f"{len(curated)} dataset rows + {len(rows) - len(curated)} synthetic -> manifest {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
