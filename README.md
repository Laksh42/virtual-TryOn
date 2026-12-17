# Virtual Try-On Prototype

A single local script that takes a photo of a person and an image of a short-sleeve t-shirt, and writes an
image of that person wearing that t-shirt. Inference only: nothing is trained. It runs on an Apple Silicon Mac
(no GPU) and uses a hosted generator.

```
validate → parse → pose → masks → generate → colour match → composite → gates
```

Machine learning is used at three points only: **parse** (SegFormer clothes parser), **pose** (MediaPipe
Pose Landmarker) and **generate** (IDM-VTON on a free Hugging Face Space). Every other step is deterministic.

## Status

| Phase | What | State |
|---|---|---|
| 0 | Environment, config loader, rubric | ✅ done |
| 1 | IO and input validation (rejection codes) | ✅ done |
| 2 | Clothes parsing and pose | ✅ done |
| 3 | Masks: `M_old`, `M_new`, `M_edit` | ✅ done |
| 4 | Composite with a null generator, plus the preservation invariant | ✅ done (CI) |
| 5 | Hosted generator (IDM-VTON Space, using our own mask) | ⏸ waiting on the owner's review of the first outputs |
| 6 | Colour match and feather | — |
| 7 | Quality gates and metrics | — |
| 8 | Batch report sliced by manifest attributes | — |
| 9 | Own-capture (out-of-distribution) slice | — |

## The one guarantee

Pixels outside the edit mask are **copied from the source** after generation. The check
`pixel_diff(output, source) outside M_edit == 0` runs on every run and in `tests/test_preservation.py`. The
face, hair, hands and background therefore cannot drift, whatever the generator does.

## Setup

Python 3.11 with [uv](https://github.com/astral-sh/uv):

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install --no-deps mediapipe==1.3.0     # avoids pulling in opencv-contrib
uv pip install -r requirements.txt
cp .env.example .env                              # then put HF_TOKEN=... in .env
```

Model weights download into `models/` on first use (gitignored). Secrets live only in `.env`; `config.yaml`
holds only the *names* of the environment variables.

### Eval data

The eval set comes from the VITON-HD test split (CC BY-NC). It is not committed. With the dataset extracted
at the `eval.dataset_root` path in `config.yaml`:

```bash
python eval/prepare_vitonhd.py      # copies the 50 curated ids into eval/persons, eval/garments
```

## Usage

Everything is driven by `config.yaml`:

```bash
python tryon.py                                   # one run; inputs from the run: block
python tryon.py --person eval/persons/p12.jpg --garment eval/garments/g05.jpg
python tryon.py --batch                           # every manifest row (paired)
python tryon.py --batch --pairs eval/phase5_pairs.csv   # chosen person/garment pairs
python tryon.py --config other.yaml
```

Only `run.*` keys can be overridden from the command line. Overrides are recorded in `run.json` and never
written back to the config. The free Space has a limited GPU quota, and `models.generator.max_api_calls` caps
the calls made per invocation.

### Outputs

```
outputs/run_<ts>_<person>_<garment>/
  result.png
  run.json            # status, rejection code, flags, timings, model + Space revision, config hash
  debug/              # validation, parse/pose overlays, masks, agnostic, raw generation
outputs/batch_<ts>/
  summary.csv, validation_distributions.png, *_review_sheet.png
```

## Layout

| Path | Purpose |
|---|---|
| `tryon.py` | Entrypoint: config, CLI overrides, single and batch runs, review sheets |
| `config.yaml` / `config_schema.py` | Master config; dataclasses and load-time validation |
| `pipeline/validate.py` | Input gates and rejection codes |
| `pipeline/parse.py` | SegFormer clothes parsing and overlays (observed failure patterns in the header) |
| `pipeline/pose.py` | MediaPipe pose and overlay |
| `pipeline/masks.py` | `M_old`, `M_new` (pose + category constants), `M_edit`, protected regions |
| `pipeline/generate.py` | Generator interface: null stub and the IDM-VTON Space client |
| `pipeline/composite.py` | Feather, composite, preservation check |
| `pipeline/gates.py` | Quality gates (Phase 7) |
| `eval/` | Manifest, curated ids, rubric, dataset prep script |
| `tests/` | pytest suite; CI runs it on every push |

## Docs

- `CLAUDE.md`: build instructions and phase plan
- `DECISIONS.md`: decisions made since; overrides `CLAUDE.md` where they conflict
- `OWNER_ACTIONS.md`: steps only the owner can do
- `virtual_tryon_prototype_prd.pdf`: the PRD

## Tests

```bash
pytest -q
```

Tests never call the real generator (it is faked). The 49-image preservation test runs locally when the eval
images are present and is skipped in CI.

## Licences

VITON-HD data is CC BY-NC. The IDM-VTON Space is CC BY-NC-SA. This is a non-commercial prototype.
