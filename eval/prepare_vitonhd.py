"""Copy the curated eval set from the VITON-HD test split into eval/.

Run from the project root (external drive must be connected):
    python eval/prepare_vitonhd.py            # refuses to overwrite an existing set
    python eval/prepare_vitonhd.py --force    # rebuild (wipes eval/persons, eval/garments, eval/reference_parse)

The ids come from eval.curated_list (eval/curated_ids.csv, D-018), in file order -> p01..pNN.
Person i and garment i are the SAME VITON-HD id, i.e. a paired sample (the person is wearing that garment).
Unpaired runs combine person i with garment j != i; only garments with garment_in_scope=true may be used.

Files are copied byte-for-byte (no re-encoding) so the eval images are exactly the dataset's.
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config_schema import load_config, project_path  # noqa: E402

MANIFEST_COLUMNS = [
    "id", "person", "garment", "dataset_id",
    "build", "source_garment_type", "source_garment_volume", "source_garment_tone", "hair_occlusion",
    "foreign_object", "pose", "lighting", "skin_tone", "expect_reject", "garment_in_scope", "source", "notes",
]
CURATED_COLUMNS = ["dataset_id", "source_garment_type", "source_garment_volume", "build",
                   "hair_occlusion", "expect_reject", "garment_in_scope", "notes"]
SOURCE_TAG = "viton_hd_test"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="overwrite an existing eval set")
    args = parser.parse_args()

    cfg = load_config()
    root = Path(cfg.eval.dataset_root)
    image_dir, cloth_dir, parse_dir = root / "image", root / "cloth", root / "image-parse-v3"
    for d in (image_dir, cloth_dir, parse_dir):
        if not d.is_dir():
            print(f"ERROR: {d} not found — is the external drive connected? (eval.dataset_root)", file=sys.stderr)
            return 1

    with project_path(cfg.eval.curated_list).open(newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != CURATED_COLUMNS:
            print(f"ERROR: {cfg.eval.curated_list} columns must be {CURATED_COLUMNS}", file=sys.stderr)
            return 1
        curated = list(reader)
    ids = [r["dataset_id"] for r in curated]
    if len(set(ids)) != len(ids):
        print(f"ERROR: duplicate dataset_id in {cfg.eval.curated_list}", file=sys.stderr)
        return 1
    if len(curated) != cfg.eval.subsample:
        print(f"ERROR: {cfg.eval.curated_list} has {len(curated)} ids, eval.subsample is {cfg.eval.subsample}",
              file=sys.stderr)
        return 1
    missing = [i for i in ids if not ((image_dir / f"{i}.jpg").is_file() and (cloth_dir / f"{i}.jpg").is_file()
                                      and (parse_dir / f"{i}.png").is_file())]
    if missing:
        print(f"ERROR: ids missing from dataset: {missing}", file=sys.stderr)
        return 1

    persons_out = project_path(cfg.eval.persons_dir)
    garments_out = project_path(cfg.eval.garments_dir)
    parse_out = project_path(cfg.eval.reference_parse_dir)
    manifest_path = project_path(cfg.eval.manifest)

    existing = [p for p in persons_out.glob("*") if p.name != ".gitkeep"]
    if existing and not args.force:
        print(f"ERROR: {persons_out} already has {len(existing)} files; pass --force to rebuild", file=sys.stderr)
        return 1

    for d in (persons_out, garments_out, parse_out):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*"):
            if f.name != ".gitkeep":
                f.unlink()

    width = max(2, len(str(len(curated))))
    rows = []
    for i, c in enumerate(curated, start=1):
        dataset_id = c["dataset_id"]
        pid, gid = f"p{i:0{width}d}", f"g{i:0{width}d}"
        shutil.copy2(image_dir / f"{dataset_id}.jpg", persons_out / f"{pid}.jpg")
        shutil.copy2(cloth_dir / f"{dataset_id}.jpg", garments_out / f"{gid}.jpg")
        shutil.copy2(parse_dir / f"{dataset_id}.png", parse_out / f"{pid}.png")
        row = {k: c[k] for k in CURATED_COLUMNS}
        row.update(id=pid, person=f"{cfg.eval.persons_dir}/{pid}.jpg",
                   garment=f"{cfg.eval.garments_dir}/{gid}.jpg", source=SOURCE_TAG)
        rows.append(row)

    with manifest_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in MANIFEST_COLUMNS})

    print(f"copied {len(rows)} curated ids -> {persons_out}, {garments_out}, {parse_out}; manifest {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
