# Virtual Try-On Prototype — Build Instructions

> **For Claude Code.** Drop this at the repo root; Claude Code loads it automatically as project context. Written as operating instructions, not as a design document. The companion PRD (`virtual_tryon_prototype_prd.pdf`) holds the reasoning behind these decisions — read it if you need the *why*, but this file is authoritative for *what to do*.
>
> **Owner:** Lakshay. Referred to below as "the owner." Several gates require his visual judgement and cannot be cleared by you.
>
> **Read `DECISIONS.md` before working.** It logs decisions made after this file was written and **overrides this file where they conflict** (e.g. project root is `virtual-TryOn/`, `config_schema.py`, fraction-based mask sizes, free HF-Space generator, scores deprioritised). `OWNER_ACTIONS.md` tracks what only the owner can do — append new owner-only items there.

---

## 1. What you are building

A single local script that takes a photo of a person and an image of a garment, and writes an image of that person wearing that garment.

**Everything is driven by one config file.** The normal invocation takes no arguments:

```
python tryon.py                      # reads config.yaml
python tryon.py --config other.yaml  # alternate config
python tryon.py --batch              # batch over the eval grid defined in config
```

See §7 for the config specification. That is the entire deliverable. No web UI, no server, no API endpoint, no catalogue, no database.

---

## 2. Hard constraints — read before writing any code

1. **Nothing is trained or fine-tuned.** No gradients, no loss functions, no optimizers, no training loops anywhere in this project. All models are pretrained and used for inference only. If you find yourself writing a training loop, you have misunderstood the task.
2. **No camera information is used.** No intrinsics, no focal length, no camera-to-subject distance, no undistortion, no pixel-to-centimetre conversion. Try-on is entirely image-space. If you see these concepts in other project documents, they belong to a separate body-measurement track that is **not** part of this build.
3. **No GPU.** Development machine is a MacBook Air (Apple Silicon, no CUDA). See §4.
4. **The generator is an API call, not a local model.** Diffusion try-on needs ~24GB VRAM. Do not attempt to run IDM-VTON, CatVTON, Leffa or similar locally.
5. **Keep the code flat.** No factory patterns, no plugin registries, no config abstraction layers, no dependency injection. The owner will be reading intermediate values constantly; indirection makes that harder. One module per pipeline stage, plain functions, explicit arguments.
6. **Category is a parameter from Phase 3 onward, never hardcoded.** v1 handles `tshirt_short_sleeve` only, but the mask logic must read its constants from a per-category config so other categories can be added later without a rewrite.
7. **One config file is the single source of truth.** No magic numbers in code, no paths in code, no model ids in code, no thresholds in code. If a value might ever be changed or tuned, it lives in `config.yaml`. See §7.
8. **Never put a credential in `config.yaml`.** Secrets live in `.env`, which is gitignored. The config references the *name* of the environment variable, never its value. See §7.3.
9. **Do not judge visual quality.** You may open images to catch gross failures. You must not decide whether output is good enough to proceed. Surface images for the owner and stop. See §10.

---

## 3. Scope — what is deliberately excluded

| Excluded | Note |
|---|---|
| Any garment except short-sleeve upper body | t-shirts, crew and V-neck only |
| Long sleeves, hoodies, trousers, dresses, outerwear | Later phases, separate configs |
| Back or side views | Front only |
| Multiple garments, layering | One garment per run |
| Size-differentiated rendering | Architecturally impossible with this model class; do not attempt |
| Video, real-time, live preview | Still images only |
| Rendering a person from measurements | Different problem; requires a photo |
| Children as subjects | Adults only |
| Cluttered-background robustness | Controlled/clean backgrounds only |

If a request seems to need one of these, stop and ask rather than improvising.

---

## 4. Environment

Apple Silicon MacBook Air, no CUDA. Python 3.11 (**not** 3.13 — several CV packages still lag; 3.12 mostly works but 3.11 is the safe choice).

```bash
brew install git git-lfs
curl -LsSf https://astral.sh/uv/install.sh | sh

uv venv --python 3.11
source .venv/bin/activate
uv pip install numpy opencv-python pillow torch torchvision
python -c "import torch; print(torch.backends.mps.is_available())"   # expect True
```

Use `uv` for all dependency management. Pin versions in `requirements.txt` as you go.

### Device handling

Never write `.cuda()` or `device="cuda"`. Use:

```python
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
```

When adapting code from a research repo, patch every hardcoded CUDA reference.

### Mac-specific traps

These will come up. Do not spend hours fighting them — route around them.

- **`flash-attn`, `xformers`** — will not build on ARM. Almost always optional. Disable rather than fix.
- **`detectron2`** — needed for DensePose in many try-on repos. Extremely painful on Mac. **Do not install it.** The hosted generator computes its own conditioning server-side, so you never need DensePose locally.
- **`mmcv`, `basicsr`** — version hell on ARM. If a model only exists inside a repo depending on these, find a HuggingFace-hosted equivalent instead.
- **`opencv-python` vs `opencv-python-headless`** — conflict if both get pulled in transitively. Pin one, add the other to constraints.
- Thermal throttling under sustained load. Keep batch sizes modest; subsample datasets.

### Performance expectations on this hardware

Parse: 1–5 s/image. Pose: <1 s/image. A 50-image validation batch: a few minutes — acceptable. Do **not** run the full 2,032-pair VITON-HD set; subsample 50 for the dev loop, 200 for periodic full runs.

---

## 5. Models

| Role | Choice | Install |
|---|---|---|
| Pose | MediaPipe Pose Landmarker | `uv pip install mediapipe` |
| Clothes parsing | HuggingFace segformer clothes model | `uv pip install transformers` |
| Person matting | `rembg` (ONNX, CPU) | `uv pip install rembg` |
| Generation | Hosted API (Replicate / fal / FASHN) | `uv pip install replicate` |
| Metrics | scikit-image, lpips | `uv pip install scikit-image lpips` |

### Parsing — important

You need **multi-class** clothes parsing to isolate the upper-clothes region, not binary person/background segmentation. A binary mask cannot produce `M_old`.

Suggested starting point: `mattmdjaga/segformer_b2_clothes` on HuggingFace (ATR-trained, ~18 classes). **Verify this model id exists before building on it** — it is recalled from memory and may have moved. If missing, search HuggingFace for a segformer or similar clothes-parsing model trained on ATR or LIP, and confirm the class list includes a distinct upper-clothes label.

Do **not** use MediaPipe's `selfie_segmenter` for parsing. It is binary, mobile-optimized, and imprecise at boundaries.

Use `rembg` separately where a clean person/background alpha is needed — it is substantially better at boundaries than MediaPipe.

---

## 6. Project structure

Create exactly this. Do not add directories without asking.

```
virtual-TryOn/            # project root (D-005)
  tryon.py                  # entrypoint — reads config, runs pipeline
  config.yaml               # MASTER CONFIG — everything tunable lives here
  config_schema.py          # dataclasses + validation for config.yaml
  .env                      # secrets only. GITIGNORED
  .env.example              # committed template, no real values
  .gitignore
  pipeline/
    validate.py             # input gates, rejection codes
    parse.py                # clothes parsing wrapper
    pose.py                 # pose wrapper
    masks.py                # M_old, M_new, M_edit
    generate.py             # generator interface + API client
    composite.py            # colour match, feather, hard composite
    gates.py                # quality checks
  eval/
    persons/                # eval person images
    garments/               # eval garment images
    manifest.csv
    rubric.md               # owner-authored, do not generate
  outputs/                  # run folders, gitignored
  tests/
    test_preservation.py    # the zero-diff invariant
    test_config.py          # config loads, validates, rejects bad values
  requirements.txt
```

No `config/` package — a single `config.yaml` at the root, plus `config_schema.py` holding the dataclasses it parses into. Category constants that were going to live in `config/categories.py` go in the `categories:` block of `config.yaml`.

### Output layout

```
outputs/run_<YYYYMMDD_HHMMSS>_<person>_<garment>/
  result.png
  run.json
  debug/                    # only with --debug
    01_validation.json
    02_parse_overlay.png
    03_pose_overlay.png
    04_mask_old.png
    04_mask_new.png
    04_mask_edit.png
    05_agnostic.png
    07_generated_raw.png
    08_colour_matched.png
```

### `run.json`

```json
{
  "run_id": "run_20261204_143022_p07_g03",
  "inputs": { "person": "...", "garment": "...", "category": "tshirt_short_sleeve" },
  "status": "ok",
  "rejection_code": null,
  "quality": { "overall": 0.88, "bleed_through": 0.04, "boundary_halo": 0.07,
               "shadow_plausibility": 0.71, "colour_fidelity": 0.91,
               "flags": ["low_shadow_plausibility"] },
  "timing_ms": { "validate": 90, "parse": 410, "pose": 220, "mask": 60,
                 "generate": 7400, "composite": 180, "total": 8360 },
  "model": { "name": "...", "version": "..." }
}
```

---

## 7. Configuration

### 7.1 Principle

`config.yaml` is the project's remote control. Every path, model id, threshold, constant and tuning parameter lives there. Code reads config; code never contains a tunable value.

The test: if the owner might ever want to change a number, that number is in `config.yaml`. A hardcoded `0.5` threshold anywhere in `pipeline/` is a defect.

Parse it into dataclasses in `config_schema.py` and validate on load — fail loudly at startup with the offending key named, never silently default. `tests/test_config.py` covers: valid config loads, missing required key errors, out-of-range value errors, unknown key warns.

### 7.2 Structure

```yaml
# config.yaml

run:
  person:   eval/persons/p07.jpg
  garment:  eval/garments/g03.png
  category: tshirt_short_sleeve
  out_dir:  outputs/
  debug:    true

models:
  parse:
    id: mattmdjaga/segformer_b2_clothes   # VERIFY THIS EXISTS — see §5
    device: auto                          # auto | mps | cpu
    garment_label_ids: [4, 7]             # VERIFY against the model's label map
  pose:
    backend: mediapipe
    model_path: models/pose_landmarker_lite.task
    min_visibility: 0.30
    min_detection_confidence: 0.35
  matting:
    backend: rembg
  generator:
    provider: replicate                   # replicate | fal | fashn | null
    model: ""                             # fill at Phase 5
    steps: 30
    resolution: [768, 1024]
    timeout_s: 120
    retries: 1

validation:
  min_long_edge_px: 1536
  arm_torso_angle_min_deg: 30
  arm_torso_angle_max_deg: 45
  max_persons: 1
  require_full_torso: true

mask:
  dilate_px: 12
  feather_px: 4

categories:
  tshirt_short_sleeve:
    hem_frac_shoulder_to_hip: 1.05        # >1.0 = below the hip landmark
    sleeve_frac_upper_arm: 0.55
    collar_offset_px: 18
    # All of these are placeholders. The owner tunes them in Phase 3.

colour_match:
  enabled: true
  method: skin_tone_reference

gates:
  bleed_through_max: 0.10
  boundary_halo_max: 0.12
  colour_fidelity_min: 0.80
  retry_on_fail: true

eval:
  persons_dir: eval/persons
  garments_dir: eval/garments
  manifest: eval/manifest.csv
  rubric: eval/rubric.md
  subsample: 50
  mode: paired                            # paired | unpaired
  metrics: [ssim, lpips]

secrets:
  # Names of environment variables. NEVER the values.
  replicate_token_env: REPLICATE_API_TOKEN
  fal_key_env: FAL_KEY
  fashn_key_env: FASHN_API_KEY
```

Numbers above are placeholders chosen to be plausible, not correct. Phase 3 tunes the category block; Phase 7 tunes the gates.

### 7.3 Secrets

`config.yaml` holds the *name* of each environment variable. The loader resolves it at runtime:

```python
token = os.environ[cfg.secrets.replicate_token_env]
```

`.env` holds the actual values and is gitignored. `.env.example` is committed with empty placeholders so the structure is discoverable.

```
# .env.example
REPLICATE_API_TOKEN=
FAL_KEY=
FASHN_API_KEY=
```

Add `.env`, `outputs/`, `models/` and `__pycache__/` to `.gitignore` in Phase 0. A committed API key is the kind of mistake that is cheap to prevent and expensive to undo.

### 7.4 CLI overrides

Config is the source of truth, but Phase 3 involves running the same pipeline over many image pairs while adjusting constants, and editing a YAML file between every run makes that loop slow. So allow narrow overrides:

```
python tryon.py --person eval/persons/p12.jpg --garment eval/garments/g05.png
python tryon.py --batch
python tryon.py --config experiments/loose_dilate.yaml
```

Rules: an override applies to that run only and is never written back to config. Every override that was active must be recorded in `run.json` under `overrides`, so any result is reproducible. Expose overrides only for `run.*` keys — never for thresholds, model ids or category constants, which must be changed in config so the change is visible and versioned.

---

## 8. The pipeline

```
validate → parse → pose → masks → generate → colour match → composite → gates
```

ML is used at exactly three points: parse, pose, generate. Everything else is deterministic.

### Masks

```
M_old  = parsed upper-clothes region
M_new  = predicted garment extent, from shoulder/hip/elbow keypoints + category constants
M_edit = dilate(M_old ∪ M_new, k)
```

`M_edit` is **not** just the old garment region. A believable swap must also cover: neckline differences (chest/neck skin), hem differences (waist region), silhouette width differences (background pixels), and contact shadows where the old garment cast none.

### `M_new` prediction

Hand-tuned category constants anchored on pose keypoints — hem at a fraction of the shoulder-to-hip span, sleeve termination at a fraction along the upper arm, collar at an offset below the neck keypoint. Put these in the `categories:` block of `config.yaml`. Do **not** train a model for this. Do **not** invent "smart" adaptive logic; the owner tunes the constants by inspecting overlays.

Useful prior art in the owner's existing `phase1_body_measurements.py`: it scans rows within a band at a fraction of the shoulder-to-hip span and selects the foreground run **nearest the torso centre** rather than the widest run across the image, to avoid including arms. Reuse that mechanism; the constants differ.

### Generate vs copy

| Hard-copied from source — never generated | Generated |
|---|---|
| Face | The garment region |
| Hair | Neckline transition where collar shape differs |
| Neck above collar line | Contact shadows (under chin, under sleeve openings, garment/background boundary) |
| Hands, forearms | Thin band of background where the new garment is narrower |
| Everything below the hem line | |
| All background outside `M_edit` | |

The neck-to-collar junction is the hardest region. It is small, central, and viewers detect errors there instantly.

---

## 9. The preservation invariant

This is the single most important thing in the build.

```python
generate inside M_edit
hard-composite source pixels everywhere outside M_edit
feather 3-5 px at the boundary

ASSERT: pixel_diff(output, source) outside M_edit == 0
```

Preservation must be **structural, not hoped for.** Diffusion models drift wherever they are permitted to. This converts identity preservation from a model behaviour into a compositing guarantee.

Put the assertion in `tests/test_preservation.py` and run it in CI. **This is the one gate you can fully own and verify yourself** — it is automated and objective.

Cost of hard compositing: a visible seam when the generated region's exposure does not match the source. Phase 6 (colour matching) exists to pay that cost. Do not weaken the invariant to hide a seam.

---

## 10. What you can do alone vs what needs the owner

### Fully autonomous — build and verify yourself

- Environment setup, dependency resolution, version pinning
- Repo scaffolding, folder structure, entrypoint, config loader and schema, `.gitignore`
- Choosing sensible *placeholder* values for config keys (the owner replaces them during tuning)
- `run.json` schema and writers, debug artifact writing
- Mask set operations and dilation (the *code*; not the constants)
- The composite path, feathering, colour-matching implementation
- **The zero-diff preservation test** — write it and confirm it passes
- Metric wiring (SSIM, LPIPS), artefact detector implementations
- API client, retry logic, error handling
- Batch runner, contact sheet generation, summary tables
- Debugging crashes, tracebacks, import errors, dependency conflicts

### Requires the owner's visual validation before you proceed

- Parse quality (Phase 2)
- Mask correctness and the `M_new` constants (Phase 3)
- First real generations (Phase 5)
- Seam quality at boundaries (Phase 6)
- Whether automated gate scores agree with the owner's rubric (Phase 7)

### You cannot do these at all

- Request VITON-HD dataset access (manual approval, human form)
- Shoot the owner's own 16-image capture set
- Author `eval/rubric.md` — that is a product judgement
- Choose a generator vendor or resolve licensing questions
- Decide that quality is "good enough" to move on

### On looking at images

You may open images to screen for gross failures — "flag any of these 50 where the mask overlaps the face." That is useful and you should offer it.

You must not substitute your judgement for the owner's on the subtle failures that decide whether this works: a 3 px boundary halo, a shoulder seam 1 cm off, a missing contact shadow, whether a garment reads as worn or pasted on. You are unreliable on these. Present the images and the specific question; do not conclude.

---

## 11. Phase plan

Work through these in order. **Each STOP is mandatory.** Do not build ahead, even if you can.

### Phase 0 — Environment and data

**Build:** repo skeleton per §6, environment per §4, `.gitignore` (including `.env`, `outputs/`, `models/`, `__pycache__/`), `config.yaml` with the full key set from §7.2 using placeholder values, `config_schema.py` with dataclasses and load-time validation, `.env.example`, `tests/test_config.py`, and an image-pair loader with a side-by-side display helper.

Build the config loader **first**, before anything that would read a value. Everything downstream depends on it, and retrofitting config onto code that already has hardcoded values is wasted work.

**Tell the owner immediately:** submit the VITON-HD access request now. It is manually approved and can take days; every later phase is blocked on it.

**Do not:** install any model yet.

**STOP until:** the owner confirms `torch.backends.mps.is_available()` is `True`, `cv2` imports cleanly, `tests/test_config.py` passes, `.env` is gitignored (verify with `git check-ignore .env`), and `eval/rubric.md` exists (owner-authored — scoring 1–5 on garment fidelity, boundary cleanliness, shadow plausibility, overall believability, with written definitions of what a 3 means). **The rubric must exist before any output is produced.** Defining "acceptable" after seeing results guarantees moved goalposts.

---

### Phase 1 — IO and validation

**Build:** entrypoint reading `config.yaml`, the narrow CLI overrides of §7.4, image loading, folder writer, `run.json` schema (including the `overrides` field), and the validation suite with specific rejection codes:

`ARMS_TOO_CLOSE`, `TORSO_OCCLUDED`, `RESOLUTION_TOO_LOW`, `POSE_OFF_AXIS`, `NO_PERSON_DETECTED`, `MULTIPLE_PERSONS`

Validation gates: resolution ≥1536 px long edge, person detected, exactly one person, arms 30–45° clear of torso (measured from pose keypoints), torso unoccluded.

**Do not:** return generic errors. Every rejection names its cause. Do not read a threshold from anywhere but config.

**Owner validates:** runs on 50 eval pairs and reads every rejection.

**STOP until:** zero false rejections on clean dataset images, the two deliberate-failure images (arms crossed, low resolution) are rejected with the correct codes, and every validation threshold is traceable to a key in `config.yaml`.

---

### Phase 2 — Parse and pose

**Build:** model loading and inference wrappers, colour-coded parse map overlay, keypoint overlay. Both written to `debug/`.

**Do not:** proceed on the basis of your own assessment of parse quality.

**Owner validates:** inspects 50 parse overlays. This is the irreducible manual step of the whole build.

**STOP until:** the owner confirms the upper-clothes region is correct on all 50, and has recorded the failure patterns observed (hair over shoulders, dark garment on dark background, etc.). Those patterns predict where the pipeline breaks later — capture them in a comment block in `parse.py`.

> Downstream quality is capped at this stage. A wrong parse cannot be rescued by anything later.

---

### Phase 3 — Mask construction

**Build:** `M_old` from parse, `M_new` from category constants in the `categories:` block of `config.yaml`, `M_edit` from union plus dilation. Write all three as overlays on the source image.

**Do not:** tune the constants yourself. Expose them clearly and make them easy to change.

**Owner validates:** inspects mask overlays, adjusts constants, re-runs. Expect several rounds. Make this loop fast — a single command that regenerates all 50 overlays.

**STOP until:** the owner confirms masks are correct across the set, explicitly including the plus-size and baggy-source-garment cases.

---

### Phase 4 — Composite with a null generator

**Build:** the full composite path, with a generator stub that pastes the source region straight back. Plus `tests/test_preservation.py`.

**Verify yourself:**
- `pixel_diff(output, source)` outside `M_edit` is exactly zero
- output is byte-identical to input with the null generator
- the test runs in CI

**This is the one phase you can clear on your own.** Report the test result.

**STOP until:** the test passes on all 50 eval images.

> Do not skip this phase. A null generator feels pointless. It is what converts "the model usually preserves faces" into an invariant that holds regardless of model behaviour. Everything after this is debuggable because this is proven.

---

### Phase 5 — Generator

**Build:** agnostic representation construction, generator behind a thin interface in `generate.py`, API client. Write the raw generated region to `debug/07_generated_raw.png` before compositing.

**Do not:** attempt local inference. Do not add fallback logic that silently changes models. Do not tune anything yet.

**Owner validates:** looks at the first real outputs.

**STOP until:** the owner confirms recognisable garments appear on people. **Quality will be poor at this point — that is expected and correct.** Do not start fixing quality here; Phases 6 and 7 do that.

---

### Phase 6 — Colour match and feather

**Build:** exposure and colour matching of the generated region against surrounding skin tone, then 3–5 px boundary feather. Classical CV — no model.

**Owner validates:** zooms to 200% along the mask boundary on at least ten images.

**STOP until:** the owner confirms no visible seam anywhere in the eval set.

---

### Phase 7 — Quality gates and metrics

**Build:**
- Paired-mode SSIM and LPIPS (see §12)
- Bleed-through detector — residual old-garment colour/texture inside the new garment region
- Boundary halo detector — edge discontinuity at the mask border
- Shadow plausibility heuristic
- Colour fidelity against the garment reference, measured in a perceptual space, **not** RGB
- Scores into `run.json`; retry-once path on hard failures

**Owner validates:** scores 20 outputs by hand against `eval/rubric.md`, then compares to the automated scores.

**STOP until:** the automated scores rank those 20 roughly as the owner did. If they do not, the gates are measuring the wrong thing and are worse than useless — fix before proceeding.

---

### Phase 8 — Batch runner and report

**Build:** `--batch` over the person × garment grid. Contact sheet. Summary table of scores and timings, **sliced by `manifest.csv` attribute** (build, source garment volume, lighting, hair occlusion, etc.).

The slicing is the point. "It fails on plus-size sources" is actionable; "it fails sometimes" is not.

**STOP until:** one command produces the full current-quality report.

---

### Phase 9 — Out-of-distribution slice

**Owner does:** shoots the 16-image own-capture set, matching the dataset's framing geometry (subject centred, consistent crop, full torso in frame). Check the dataset's actual image dimensions and crop convention first and tell the owner what to match, or the measured gap will reflect framing mismatch rather than real distribution shift.

**Build:** reporting that keeps dataset and own-capture scores **separate, never pooled.**

**STOP until:** both slices are reported independently. The delta between them is the most informative number in the project.

---

## 12. Evaluation

### Paired mode — run this first

VITON-HD provides the person image *and* the flat image of the garment they are already wearing. Feed both; the output should reproduce the input photo. This gives real pixel ground truth, so SSIM and LPIPS are meaningful.

It is also a strong diagnostic: poor paired reconstruction means the mask or composite is broken, independent of the generator.

### Unpaired mode — the real task

Person plus a different garment. No ground truth. Judged by eye against the rubric, and by FID against the dataset distribution if useful.

### Reference baselines

Published VITON-HD paired results for current models cluster around **SSIM 0.78–0.82** and **LPIPS 0.06–0.09**.

**These figures are recalled from memory and unverified.** Before using them as a pass/fail threshold, check them against the actual papers (IDM-VTON, CatVTON, StableVITON, Leffa). Tell the owner what you find; do not quietly adopt the numbers above.

Being far off a verified baseline on the same data with the same model indicates a pipeline fault, not a model limitation.

---

## 13. Failure modes, ranked by damage

| # | Failure | Usual cause | Handling |
|---|---|---|---|
| 1 | Old garment bleed-through | Under-masked `M_old` | Most common and most damning. Rebuild mask, retry |
| 2 | Boundary halo | Exposure mismatch or insufficient feather | Phase 6 |
| 3 | Missing contact shadow | Generator omits occlusion shading | The dominant tell separating convincing from pasted-on. Easy to miss because nothing looks visibly *wrong* |
| 4 | Anatomical implausibility | Bad `M_new` | Shoulder seam off the shoulder point, sleeve opening not perpendicular to arm axis, non-horizontal hem |
| 5 | Print/logo garbling | Known weakness of this model class | Near-universal. Screen per garment, do not try to fix per request |
| 6 | Colour drift | Generator or colour match | Measure perceptually |
| 7 | Face distortion | **Composite is broken** | Should be impossible given §9. If observed, the invariant is violated — stop and fix the composite |

---

## 14. When to stop and ask

Stop and ask the owner rather than deciding, if:

- A phase gate needs visual judgement (always — see §10)
- A dependency cannot be installed after two genuine attempts
- The chosen parse model does not exist or lacks a distinct upper-clothes class
- You want to add a directory, a dependency, or an abstraction layer not in §6
- You want to add a top-level block to `config.yaml` that is not in §7.2
- You find yourself wanting to hardcode a value because putting it in config feels awkward
- A requirement seems to need something in the §3 exclusion list
- Published baseline figures you verify disagree materially with §12
- You believe a constraint in §2 should be relaxed

Do not improvise around a blocked gate. Do not build ahead while waiting. Report the blocker and stop.
