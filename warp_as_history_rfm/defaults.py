from __future__ import annotations

import os as _os


def _pyramid_steps_from_env(default):
    """Optional override of the pyramid denoising-step schedule via env var.

    Set WAH_PYRAMID_STEPS_OVERRIDE="4,4,4" to run 12 steps/chunk instead of the
    distilled default (2,2,2)=6. Length must equal WAH_PYRAMID_NUM_STAGES (3).
    Unset -> default unchanged, so other jobs are unaffected.
    """
    raw = _os.environ.get("WAH_PYRAMID_STEPS_OVERRIDE", "").strip()
    if not raw:
        return default
    try:
        vals = tuple(int(x) for x in raw.replace(" ", "").split(","))
    except ValueError:
        return default
    return vals if vals else default


WAH_PROMPT_TRIGGER = "camctl23x."
WAH_DEFAULT_LORA_PATH = "checkpoints/warp-as-history/visible_lora_state_step1000.safetensors"

WAH_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, "
    "overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly "
    "drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy "
    "background, three legs, many people in the background, walking backwards"
)

# Public Warp-as-History recipe.
WAH_NUM_FRAMES = 33
WAH_NUM_LATENT_FRAMES_PER_CHUNK = 9
WAH_HISTORY_SIZES = (16, 2, 1)
WAH_PREV_CHUNK_HISTORY_SIZES = WAH_HISTORY_SIZES
WAH_PYRAMID_NUM_STAGES = 3
WAH_PYRAMID_STEPS = _pyramid_steps_from_env((2, 2, 2))
WAH_VISIBLE_TOKEN_THRESHOLD = 0.1
WAH_INVISIBLE_FILL_MODES = frozenset({"mean_first_frame", "black"})

LORA_DISABLED_VALUES = frozenset({"", "0", "false", "no", "none", "null", "off"})
