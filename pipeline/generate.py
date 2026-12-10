"""Generator interface + clients.

One function, generate(), is the only thing the pipeline calls. It returns an RGB uint8 image with the
SAME shape as the person image; the composite step then uses only its pixels inside M_edit.

Providers (models.generator.provider):
  null      — returns the source image unchanged (Phase 4: proves the composite path is lossless).
  hf_space  — IDM-VTON on a free Hugging Face Space via gradio_client (Phase 5, D-029). We send OUR M_edit
              as the inpainting mask (the Space's auto-mask is switched off), so the Space never decides
              what to edit.
  replicate, fal, fashn — not implemented; selecting one fails loudly. There is NO silent fallback to another
              model or provider, ever (CLAUDE.md §11 Phase 5).

How the IDM-VTON Space treats its inputs (read from its app.py, D-029): person, garment and mask layer are all
resized to 768x1024 (3:4) and the output is 768x1024; any non-black mask pixel means "inpaint". So images
that are not 3:4 are padded (edge-replicated) to 3:4 before sending and the padding is removed afterwards,
so nothing is stretched.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np


class GeneratorNotAvailable(RuntimeError):
    """The configured provider is not implemented / not usable. Never silently replaced by another."""


class GeneratorQuotaExhausted(RuntimeError):
    """The hosted generator refused for quota/limit reasons, or max_api_calls was reached."""


def new_state() -> dict:
    """Per-invocation generator state (client, call counter). Shared across a batch."""
    return {"calls": 0, "client": None, "quota_exhausted": None, "space_sha": None}


def generate(gen_cfg, person: np.ndarray, garment: np.ndarray, m_edit: np.ndarray, state: dict,
             token: str | None = None) -> tuple[np.ndarray, dict]:
    """Return (generated image same shape as person, info). Only pixels inside m_edit will be used."""
    if gen_cfg.provider == "null":
        return null_generate(person), {"provider": "null", "calls_made": 0}
    if gen_cfg.provider == "hf_space":
        return hf_space_generate(gen_cfg, person, garment, m_edit, state, token)
    raise GeneratorNotAvailable(f"models.generator.provider '{gen_cfg.provider}' is not implemented. "
                                "Implemented: 'hf_space', 'null'.")


def null_generate(person: np.ndarray) -> np.ndarray:
    """Null generator: paste the source straight back."""
    return person.copy()


# ---------------------------------------------------------------- aspect handling (pad, never stretch)


def pad_to_aspect(image: np.ndarray, width: int, height: int, border: int) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Pad (top, bottom, left, right) so image has aspect width:height. Returns (padded, pads)."""
    h, w = image.shape[:2]
    target = width / height
    if abs(w / h - target) < 1e-6:
        return image, (0, 0, 0, 0)
    if w / h > target:  # too wide -> pad top/bottom
        new_h = int(round(w / target))
        top = (new_h - h) // 2
        pads = (top, new_h - h - top, 0, 0)
    else:               # too tall -> pad left/right
        new_w = int(round(h * target))
        left = (new_w - w) // 2
        pads = (0, 0, left, new_w - w - left)
    return cv2.copyMakeBorder(image, *pads, border), pads


def unpad(image: np.ndarray, pads: tuple[int, int, int, int]) -> np.ndarray:
    top, bottom, left, right = pads
    h, w = image.shape[:2]
    return image[top:h - bottom, left:w - right]


# ---------------------------------------------------------------- Hugging Face Space (IDM-VTON)

QUOTA_MARKERS = ("quota", "exceeded", "gpu duration", "too many requests", "429", "rate limit")


def _space_sha(space: str, token: str | None) -> str | None:
    try:
        from huggingface_hub import HfApi
        return HfApi(token=token).space_info(space).sha
    except Exception:  # noqa: BLE001 — version is informational; never block a run on it
        return None


def hf_space_generate(gen_cfg, person: np.ndarray, garment: np.ndarray, m_edit: np.ndarray, state: dict,
                      token: str | None) -> tuple[np.ndarray, dict]:
    from gradio_client import Client, handle_file

    if state["quota_exhausted"]:
        raise GeneratorQuotaExhausted(f"skipped: earlier call hit the quota ({state['quota_exhausted']})")
    if state["calls"] >= gen_cfg.max_api_calls:
        raise GeneratorQuotaExhausted(f"models.generator.max_api_calls ({gen_cfg.max_api_calls}) reached")

    width, height = gen_cfg.resolution
    person_p, pads = pad_to_aspect(person, width, height, cv2.BORDER_REPLICATE)
    garment_p, _ = pad_to_aspect(garment, width, height, cv2.BORDER_REPLICATE)
    mask_p, _ = pad_to_aspect(m_edit.astype(np.uint8) * 255, width, height, cv2.BORDER_CONSTANT)

    if state["client"] is None:
        state["client"] = Client(gen_cfg.space, token=token, verbose=False)
        state["space_sha"] = _space_sha(gen_cfg.space, token)

    from PIL import Image
    with tempfile.TemporaryDirectory(prefix="tryon_gen_") as tmp:
        tmp = Path(tmp)
        Image.fromarray(person_p).save(tmp / "person.png")
        Image.fromarray(garment_p).save(tmp / "garment.png")
        Image.fromarray(np.repeat(mask_p[..., None], 3, axis=2)).save(tmp / "mask.png")

        last_exc = None
        for attempt in range(gen_cfg.retries + 1):
            if state["calls"] >= gen_cfg.max_api_calls:
                raise GeneratorQuotaExhausted(f"models.generator.max_api_calls ({gen_cfg.max_api_calls}) reached")
            state["calls"] += 1
            try:
                job = state["client"].submit(
                    {"background": handle_file(str(tmp / "person.png")),
                     "layers": [handle_file(str(tmp / "mask.png"))],
                     "composite": None},
                    handle_file(str(tmp / "garment.png")),
                    gen_cfg.garment_description,
                    False,   # is_checked: auto-mask OFF -> the Space uses our mask layer
                    False,   # is_checked_crop: no auto-crop; we control framing
                    gen_cfg.steps,
                    gen_cfg.seed,
                    api_name="/tryon",
                )
                out_path, _masked_path = job.result(timeout=gen_cfg.timeout_s)
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if any(m in str(exc).lower() for m in QUOTA_MARKERS):
                    state["quota_exhausted"] = str(exc)[:300]
                    raise GeneratorQuotaExhausted(f"Hugging Face quota/limit: {exc}") from exc
        else:
            raise RuntimeError(f"hf_space call failed after {gen_cfg.retries + 1} attempt(s): {last_exc}") from last_exc

        with Image.open(out_path) as im:
            out = np.asarray(im.convert("RGB"), dtype=np.uint8)

    # Back to the padded geometry, then remove the padding: same shape as the source, nothing stretched.
    out = cv2.resize(out, (person_p.shape[1], person_p.shape[0]), interpolation=cv2.INTER_CUBIC)
    out = unpad(out, pads)
    info = {"provider": "hf_space", "space": gen_cfg.space, "space_sha": state["space_sha"],
            "steps": gen_cfg.steps, "seed": gen_cfg.seed, "garment_description": gen_cfg.garment_description,
            "attempts": attempt + 1, "calls_so_far": state["calls"], "pads_tblr": list(pads),
            "returned_wh": [int(out.shape[1]), int(out.shape[0])]}
    return out, info
