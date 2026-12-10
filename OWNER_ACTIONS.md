# Owner Actions — things only you can do

Tick items off as you go. Claude will add to this file as new owner-only items come up.
**Never paste a key or token into the chat.** Put them only in `.env` (created in Phase 0, gitignored).

---

## Now — before / during Phase 0

### 1. Log in to GitHub (needed for the repo)
The `gh` CLI currently has an expired token for account `Laksh42`.

In the Claude Code prompt, type (the `!` runs it inside this session):

```
! gh auth login -h github.com -p https -w
```

- Choose **GitHub.com**, then follow the browser prompt (copy the one-time code shown).
- If `Laksh42` is the wrong account, first run: `! gh auth logout -h github.com -u Laksh42`
- Then run: `! gh auth setup-git` (lets `git push` use the same login)
- Verify: `! gh auth status` should show a green tick.

- [x] Logged in (2026-12-05, `gh auth setup-git` done)
- [x] GitHub username: `Laksh42` (repo will be created **private**)

### 2. Create a free Hugging Face token (needed for the generator in Phase 5)
Used to call the free IDM-VTON / CatVTON Hugging Face Spaces. Being logged in gives you a
larger free GPU quota than anonymous use.

1. Sign up / log in at https://huggingface.co
2. Go to https://huggingface.co/settings/tokens → **Create new token** → type **Read** → name it `virtual-tryon`
3. Open `.env` in the project root (already created, with an empty placeholder) and fill in:
   ```
   HF_TOKEN=hf_xxxxxxxxxxxxxxxx
   ```

- [ ] HF token created and placed in `.env`

### 3. Review the scoring rubric — `eval/rubric.md` (Phase 0 gate)
Must be final **before any output is produced**. Claude wrote a **draft at your request** (D-015) —
read it, edit anything you disagree with, especially what a **3** means.
Score 1–5 on each of:
- Garment fidelity
- Boundary cleanliness
- Shadow plausibility
- Overall believability

For each, write in your own words **what a 3 means** (optionally also 1 and 5).

- [x] `eval/rubric.md` reviewed — approved as-is by owner (2026-12-06)

### 4. Confirm the Phase 0 checks
Claude ran these on 2026-12-05 (all passed); re-run yourself with
`source .venv/bin/activate && python -m pytest -q && git check-ignore .env`:
- [x] `torch.backends.mps.is_available()` prints `True`
- [x] `cv2` imports cleanly (5.1.0)
- [x] tests pass (29 passed)
- [x] `git check-ignore .env` prints `.env`

---

## Soon — before Phase 1/2

### 5. Free disk space for VITON-HD
Checked: **no access form needed** — direct Google Drive link, CC BY-NC 4.0 (D-011). Note: women only.
**Blocker: only ~7.6 GB free on disk.** The archive is several GB zipped and more unzipped.
Claude keeps only 50 pairs in `eval/`, but the full archive must land on disk first.
- [x] Resolved: dataset stored on external drive `/Volumes/Storage/datasets/VITON-HD/` (2026-12-06). Drive must be connected only when re-sampling eval images.

### 6. Approve the curated eval set (D-018)
Open `outputs/eval_persons_contact_sheet.png` and `outputs/eval_garments_contact_sheet.png`.
p01–p42 are normal short-sleeve tee cases, p43–p50 are deliberate hard cases. Swap any id by editing
`eval/curated_ids.csv`, then `python eval/prepare_vitonhd.py --force` (drive connected).
- [x] Eval set approved by owner (2026-12-06)

---

## Now — Phase 1 gate (validation)

### 7. Review the validation results
Run it yourself: `source .venv/bin/activate && python tryon.py --batch` (≈10 s for 51 images).
Each batch writes `outputs/batch_<time>/` with:
- `summary.csv` — one row per image: status, rejection code + reason, flags, and every measurement
- `validation_distributions.png` — arm angle, torso yaw, shoulder tilt, forearm-over-torso, with thresholds drawn in
- one `run_.../run.json` per image

Latest result (2026-12-06): **51 runs, 0 unexpected.** 49 pass; p47 (arms crossed) → `TORSO_OCCLUDED`,
p51 (low-res) → `RESOLUTION_TOO_LOW`. Decide:
- [x] Every rejection reads right to you (only p47 and p51 are rejected)
- [ ] **Turned bodies (`validation.max_torso_yaw_deg`, now 40):** p14 (maternity, visibly turned) measures 37°; everyone else ≤ 26°.
      Keep 40 (p14 accepted) or lower to ~30 (p14 rejected as `POSE_OFF_AXIS`)? → **Owner: keep 40** (2026-12-07)
- [x] **Arms close to body** stays a warning, not a rejection (`arms_close_action: warn`) — 46 of 49 accepted images have an arm < 15°
- [x] Phase 1 gate cleared by owner (2026-12-07)

---

## Now — Phase 2 gate (parse quality) — the most important manual step

### 8. Inspect the 49 parse overlays
Downstream quality is capped here: a wrong parse cannot be rescued later.
Latest batch: `outputs/batch_20261207_002033/` (re-run any time: `python tryon.py --batch`)
- `parse_review_sheet.png` — all 49, garment region tinted green with red outline, **worst agreement with VITON-HD's parse first**
- `run_..._pNN_.../debug/02_parse_overlay.png` — full colour-coded parse + legend for one image (zoom here)
- `pose_review_sheet.png`, `debug/03_pose_overlay.png` — keypoints (pose already validated in Phase 1)

What to check per image: the **upper-clothes region is exactly the shirt** — nothing missing (collar, sleeves,
hem, under hair) and nothing extra (shorts, arms, hair, background).
Claude's screening found (details in `pipeline/parse.py` header, D-023):
- p12: fragments of the striped shorts marked as shirt; p36: one small blob at the hip
- p35, p13, p14: shirt split into pieces by hair / an arm (real garment — fine)
- p29: lowest agreement with VITON-HD's reference (0.72), but our mask covers the whole tee
- [x] Upper-clothes region correct — owner confirmed observations and edge cases (2026-12-07)
- [x] Failure patterns confirmed by owner (2026-12-07)
- [x] Phase 2 gate cleared by owner (2026-12-07)

---

## Now — Phase 3 gate (masks) — tuning loop, expect several rounds

### 9. Tune the mask constants until the masks are right on every image
**The loop** (≈20 s per round):
1. Edit the constants in `config.yaml` → `categories: tshirt_short_sleeve:` (and `mask:` if needed)
2. `source .venv/bin/activate && python tryon.py --batch`
3. Open `outputs/batch_<latest>/mask_review_sheet.png` (all 49 at once). Zoom into one image with
   `run_..._pNN_.../debug/04_mask_old.png`, `04_mask_new.png`, `04_mask_edit.png`

**Colours:** blue outline = M_old (old shirt, stray pieces removed) · yellow outline = M_new (predicted new tee)
· red tint/outline = M_edit (what will be regenerated) · magenta = protected pixels cut out of the edit
(hair, face/neck above the collar, forearms + hands). In `04_mask_old.png`, magenta = dropped stray pieces.

**Constants and what they move** (fractions of shoulder width unless stated):
| key | moves | now |
|---|---|---|
| `hem_frac_shoulder_to_hip` | hem height (1.0 = hip landmark) | 1.05 |
| `shoulder_rise_frac` | top edge of shoulders | 0.08 |
| `sleeve_frac_upper_arm` | sleeve length along the upper arm | 0.55 |
| `sleeve_width_frac` | sleeve opening width | 0.38 |
| `collar_offset_frac` | neckline depth | 0.06 |
| `neck_width_frac` | neck opening width | 0.36 |
| `mask.dilate_frac` | how far M_edit extends beyond the union | 0.04 |
| `mask.stray_lower_border_frac` | stray-fragment cut-off (D-024) | 0.45 |

**Claude's screening notes (not a judgement of correctness):**
- With hem 1.05 the yellow hem sits clearly below most current hems, into the jeans/skirt waistband
  (e.g. p01, p04, p11) — the regenerated area includes the top of the lower garment.
- The shoulder top edge shows small rectangular steps where the torso band meets the sleeves.
- p12's shorts fragments are dropped; p13/p14/p35 split pieces kept (D-024). Neck skin under the new
  collar is now editable on scoop/V sources p05, p15, p27, p49 (D-025).

- [x] Masks accepted by owner with the current placeholder constants (2026-12-08) — revisit after first generations
- [x] Protect rules confirmed: hair always copied; face/neck copied above the collar; forearms + hands copied (D-002c, D-025)
- [x] Stray-piece rule confirmed (D-024)
- [x] Phase 3 gate cleared by owner (2026-12-08)

---

## Now — Phase 5 gate (first real generations)

### 10. Look at the first real try-ons
Open `outputs/batch_20261211_000742/tryon_review_sheet.png` — each row: **person | garment | result**.
Per run, `run_..._pNN_gNN/debug/` has `05_agnostic.png` (what the generator was asked to repaint) and
`07_generated_raw.png` (the Space's raw output before our composite).
| run | test |
|---|---|
| p11 + g35 | black → white tee with small text (bleed-through) |
| p01 + g30 | light → navy GAP logo (text) |
| p03 + g21 | yellow → navy/white stripes (warping) |
| p08 + g26 | white boxy → FRIENDS photo print (large graphic) |
| p13 + g04 | curvy build, long red top → green tee |
| p25 + g25 | paired: her own DKNY tee (should look like the input) |

**Quality will be poor at this stage — that is expected.** The only question for this gate:
do recognisable garments appear on the people? Seams/colour are Phase 6, scoring is Phase 7.
Claude's gross screen: the garment is recognisable in all 6; **p13 shows the old red top at the neckline edge
and in strips at the hem/side** (bleed-through) — noted in D-030, not fixed in Phase 5.
Re-run with your own pairs: edit `eval/phase5_pairs.csv`, then
`python tryon.py --batch --pairs eval/phase5_pairs.csv` (≈ 25 s per pair; free GPU quota is limited — keep it to a handful).
- [ ] Recognisable garments appear on people — Phase 5 gate cleared, Claude may start Phase 6

---

## Later — only when that phase arrives

| Phase | What you do |
|---|---|
| 6 | Zoom to 200% on mask boundaries for ≥10 images |
| 9 | Shoot the 16-image own-capture set (Claude will tell you the framing to match) and 10 garment photos (flat lay / ghost mannequin, white background). Get consent from anyone photographed — images go to a third-party Space |

### Optional — only if the free Hugging Face quota becomes a blocker
- Replicate account + API token → `.env` as `REPLICATE_API_TOKEN=` (paid, a few cents per run). Not needed now.

---

## Keys summary

| Variable in `.env` | Needed? | When |
|---|---|---|
| `HF_TOKEN` | **Yes** | Phase 5 (create now, it's free) |
| `REPLICATE_API_TOKEN` | Optional, paid | Only if free quota is a problem |
| `FAL_KEY`, `FASHN_API_KEY` | No | Kept as empty placeholders only |
