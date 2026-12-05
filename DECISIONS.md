# Decision Log

Decisions taken during the build that change or clarify `CLAUDE.md` / the PRD.
**Where this file and `CLAUDE.md` disagree, this file wins** (it is newer).
Items marked **REVIEW-LATER** are deliberate shortcuts to revisit. Config keys reference these IDs in comments.

| ID | Date | Decision | Status |
|---|---|---|---|
| D-001 | 2026-12-05 | `validation.min_long_edge_px` lowered 1536 → **1024**: VITON-HD images are 1024×768 and would all be rejected otherwise. | **REVIEW-LATER** — for phone captures (Phase 9) consider per-source thresholds |
| D-002 | 2026-12-05 | Arm-angle check relaxed. (a) Measure the actual arm-torso angle distribution on the 50-image subsample in Phase 1, set thresholds from data, owner picks final values. (b) Arms close to torso → **warn** (`arms_close` flag in run.json), not reject (`validation.arms_close_action`). Only arms crossing the torso are rejected (`TORSO_OCCLUDED`). (c) Hand/forearm pixels are subtracted from `M_edit` so they are always copied from source (`mask.protect_hands_forearms`). `require_full_torso` may also need relaxing: VITON-HD crops near the hips. | **REVIEW-LATER** — thresholds placeholders until Phase 1 measurement; (c) needs owner confirmation in Phase 3 |
| D-003 | 2026-12-05 | Config dataclasses live in **`config_schema.py`** (a dot in `config.schema.py` breaks Python imports). | Done |
| D-004 | 2026-12-05 | Git repo initialised; private GitHub repo `Laksh42/virtual-TryOn`. "CI" = local `python -m pytest` until a workflow is added. | Done |
| D-005 | 2026-12-05 | **`virtual-TryOn/` is the project root** — no nested `tryon/` folder. | Done |
| D-006 | 2026-12-05 | Generator: **free, must accept our own mask.** Primary = IDM-VTON via Hugging Face Space (`gradio_client`, `HF_TOKEN`); fallback = CatVTON Space; paid fallback = Replicate IDM-VTON (`mask_img`). FASHN/Kolors ruled out (own masking). New provider value `hf_space`, new keys `models.generator.space`, `secrets.hf_token_env`. Both models are CC BY-NC-SA — fine for a personal PoC only. | Space input names + free quota **to verify in Phase 5** |
| D-007 | 2026-12-05 | Mask/collar sizes expressed as **fractions of shoulder width**, not pixels: `mask.dilate_frac`, `mask.feather_frac`, `categories.*.collar_offset_frac` (replace `dilate_px`, `feather_px`, `collar_offset_px`). | Done (values are placeholders) |
| D-008 | 2026-12-05 | Single person only. `MULTIPLE_PERSONS` kept as a cheap check (`models.pose.num_poses: 2`), no further handling. MediaPipe has no neck keypoint: "neck" = shoulder midpoint. | Done |
| D-009 | 2026-12-05 | **Scores deprioritised.** Target is a visually good working pipeline. SSIM/LPIPS/gates (Phase 7) deferred; when built, report full-image and inside-`M_edit` scores separately (our hard composite inflates full-image scores vs published numbers). | **REVIEW-LATER** |
| D-010 | 2026-12-05 | Phase 4 "byte-identical" = **decoded pixel arrays equal** (input JPG, output PNG). Colour match is identity when `generator.provider: null`. EXIF orientation always applied on load. | Done for loader; rest in Phase 4 |
| D-011 | 2026-12-05 | VITON-HD: **no access form** — direct Google Drive link in the repo README, CC BY-NC 4.0. Dataset is **women only** (frontal-view woman/top pairs) → men and other builds come only from own capture. Use its bundled parse maps to pre-screen our parse output in Phase 2. | Download blocked on disk space (see OWNER_ACTIONS) |
| D-012 | 2026-12-05 | Category constants live in the `categories:` block of `config.yaml` (§6 wins over the `config/categories.py` mentions in §8/§11). | Done |
| D-013 | 2026-12-05 | Added deps `pyyaml`, `python-dotenv`, `pytest`; cost guard `models.generator.max_api_calls`. | Done |
| D-014 | 2026-12-05 | Own-capture photos go to a third-party Space — get consent from anyone photographed. | Owner noted |
| D-015 | 2026-12-05 | `eval/rubric.md` **drafted by Claude at the owner's explicit request** (CLAUDE.md said owner-authored). Owner must review/edit it before any output is produced. | **Owner review pending** |
| D-016 | 2026-12-05 | Files added beyond §6: `pipeline/images.py` (image loading + side-by-side helper), `tests/test_images.py`, `pytest.ini`, `DECISIONS.md`, `OWNER_ACTIONS.md`. Garment PNG transparency is flattened onto `models.generator.garment_background_rgb`. | Done |
