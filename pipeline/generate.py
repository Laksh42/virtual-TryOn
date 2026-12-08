"""Generator interface + clients.

One function, generate(), is the only thing the pipeline calls. It returns an RGB uint8 image with the
SAME shape as the person image; the composite step then uses only its pixels inside M_edit.

Providers (models.generator.provider):
  null      — returns the source image unchanged. Phase 4: proves the composite path is lossless.
  hf_space  — Phase 5 (free Hugging Face Space, IDM-VTON / CatVTON)
  replicate, fal, fashn — not implemented; selecting one fails loudly (no silent fallback, CLAUDE.md §11 P5)
"""

from __future__ import annotations

import numpy as np


class GeneratorNotAvailable(RuntimeError):
    """The configured provider is not implemented / not usable. Never silently replaced by another."""


def generate(gen_cfg, person: np.ndarray, garment: np.ndarray, m_edit: np.ndarray) -> np.ndarray:
    """Return a generated image, same shape as `person`. Only pixels inside m_edit will be used."""
    if gen_cfg.provider == "null":
        return null_generate(person)
    raise GeneratorNotAvailable(f"models.generator.provider '{gen_cfg.provider}' is not implemented yet "
                                "(Phase 5). Use 'null' to exercise the composite path.")


def null_generate(person: np.ndarray) -> np.ndarray:
    """Null generator: paste the source straight back."""
    return person.copy()
