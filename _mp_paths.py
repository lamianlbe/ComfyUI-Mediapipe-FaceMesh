"""
Shared utility: resolve the ComfyUI models/mp directory.

Priority:
  1. <ComfyUI models dir>/mp/   (via folder_paths)
  2. <system temp>/comfyui_mp/  (fallback when folder_paths is unavailable
                                  or the directory cannot be created)
"""

import os
import tempfile


def get_mp_models_dir() -> str:
    """
    Return the models/mp directory path, creating it if necessary.
    Falls back to a temp directory if creation fails.
    """
    try:
        import folder_paths as _fp
        candidate = os.path.join(_fp.models_dir, "mp")
    except Exception:
        candidate = os.path.join(tempfile.gettempdir(), "comfyui_mp")

    try:
        os.makedirs(candidate, exist_ok=True)
        return candidate
    except OSError:
        fallback = os.path.join(tempfile.gettempdir(), "comfyui_mp")
        os.makedirs(fallback, exist_ok=True)
        return fallback
