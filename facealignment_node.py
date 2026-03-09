import numpy as np
import torch
from PIL import Image, ImageDraw

from ._mp_paths import get_mp_models_dir

_MP_MODELS_DIR = get_mp_models_dir()
_fa_backend = None  # cached after first use


# ---------------------------------------------------------------------------
# Backend: face-alignment (2D / 3D 68-pt landmarks via FAN)
# ---------------------------------------------------------------------------

class _FaceAlignmentBackend:
    """
    face-alignment library: FAN-based 68-point landmark detector.
    Supports both 2D and 3D landmark modes.
    Uses CUDA when available, falls back to CPU.
    """

    # Standard 68-point iBUG connection map (pairs of indices, 0-based)
    CONNECTIONS = [
        # Jaw line
        *[(i, i + 1) for i in range(0, 16)],
        # Right eyebrow
        *[(i, i + 1) for i in range(17, 21)],
        # Left eyebrow
        *[(i, i + 1) for i in range(22, 26)],
        # Nose bridge
        *[(i, i + 1) for i in range(27, 30)],
        # Nose bottom
        *[(i, i + 1) for i in range(31, 35)],
        (30, 35),
        # Right eye
        (36, 37), (37, 38), (38, 39), (39, 40), (40, 41), (41, 36),
        # Left eye
        (42, 43), (43, 44), (44, 45), (45, 46), (46, 47), (47, 42),
        # Outer lip
        (48, 49), (49, 50), (50, 51), (51, 52), (52, 53), (53, 54),
        (54, 55), (55, 56), (56, 57), (57, 58), (58, 59), (59, 48),
        # Inner lip
        (60, 61), (61, 62), (62, 63), (63, 64), (64, 65), (65, 66),
        (66, 67), (67, 60),
    ]

    def __init__(self, landmark_type: str, flip_input: bool):
        import face_alignment

        device = "cuda" if torch.cuda.is_available() else "cpu"
        lm_type = (
            face_alignment.LandmarksType.TWO_D
            if landmark_type == "2D"
            else face_alignment.LandmarksType.THREE_D
        )

        print(f"[FaceAlignment] Loading FAN — device={device}, "
              f"type={landmark_type}, flip_input={flip_input} …")

        self._fa = face_alignment.FaceAlignment(
            lm_type,
            device=device,
            flip_input=flip_input,
            models_dir=_MP_MODELS_DIR,
        )
        self._lm_type = landmark_type
        print("[FaceAlignment] Model loaded.")

    def get_landmarks(self, img_rgb: np.ndarray):
        """
        img_rgb: uint8 (H, W, 3) RGB array.
        Returns list of (68, 2) or (68, 3) float32 arrays, one per detected face.
        Returns [] when no face is found.
        """
        result = self._fa.get_landmarks(img_rgb)
        if result is None:
            return []
        # Slice only X, Y for drawing (ignore Z in 3D mode)
        return [lm[:, :2].astype(np.float32) for lm in result]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_fa_backend(landmark_type: str, flip_input: bool) -> _FaceAlignmentBackend:
    global _fa_backend
    if _fa_backend is None:
        _fa_backend = _FaceAlignmentBackend(landmark_type, flip_input)
    return _fa_backend


def _draw_fa_landmarks(
    canvas: Image.Image,
    landmarks_list: list,
    dot_size: int,
    draw_connections: bool,
    dot_color: tuple,
    line_color: tuple,
    line_width: int,
):
    draw = ImageDraw.Draw(canvas)
    r = max(0, dot_size - 1)

    for lms in landmarks_list:
        # Draw connection lines first (underneath dots)
        if draw_connections:
            for (a, b) in _FaceAlignmentBackend.CONNECTIONS:
                if a < len(lms) and b < len(lms):
                    x0, y0 = int(round(lms[a][0])), int(round(lms[a][1]))
                    x1, y1 = int(round(lms[b][0])), int(round(lms[b][1]))
                    draw.line([(x0, y0), (x1, y1)], fill=line_color, width=line_width)

        # Draw landmark dots
        for (x, y) in lms:
            xi, yi = int(round(x)), int(round(y))
            draw.ellipse([xi - r, yi - r, xi + r, yi + r], fill=dot_color)


# ---------------------------------------------------------------------------
# ComfyUI node
# ---------------------------------------------------------------------------

class FaceAlignmentFaceMeshNode:
    CATEGORY = "image/face"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("landmark_image",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "landmark_type": (["2D", "3D"], {
                    "default": "2D",
                }),
                "dot_size": ("INT", {
                    "default": 2,
                    "min": 1,
                    "max": 8,
                    "step": 1,
                    "display": "number",
                }),
                "draw_connections": ("BOOLEAN", {
                    "default": True,
                }),
                "line_width": ("INT", {
                    "default": 1,
                    "min": 1,
                    "max": 5,
                    "step": 1,
                    "display": "number",
                }),
                "dot_color": (["white", "red", "green", "blue", "yellow", "cyan", "magenta"], {
                    "default": "white",
                }),
                "line_color": (["white", "red", "green", "blue", "yellow", "cyan", "magenta"], {
                    "default": "green",
                }),
                "flip_input": ("BOOLEAN", {
                    "default": False,
                }),
                "background": (["black", "original"], {
                    "default": "black",
                }),
            }
        }

    # Simple color map
    _COLOR_MAP = {
        "white":   (255, 255, 255),
        "red":     (255,   0,   0),
        "green":   (  0, 255,   0),
        "blue":    (  0,   0, 255),
        "yellow":  (255, 255,   0),
        "cyan":    (  0, 255, 255),
        "magenta": (255,   0, 255),
    }

    def run(
        self,
        image: torch.Tensor,
        landmark_type: str,
        dot_size: int,
        draw_connections: bool,
        line_width: int,
        dot_color: str,
        line_color: str,
        flip_input: bool,
        background: str,
    ):
        """
        image      : [B, H, W, C] float32 tensor, values in [0, 1], RGB.

        Returns [B, H, W, C] float32 tensor with 68-pt face landmarks.
        When background="black"    → landmarks on black canvas.
        When background="original" → landmarks overlaid on the source image.

        Carry-over: frames with no detection reuse the previous frame's landmarks.
        """
        B, H, W, _ = image.shape
        backend = _get_fa_backend(landmark_type, flip_input)

        dc = self._COLOR_MAP[dot_color]
        lc = self._COLOR_MAP[line_color]

        # Convert entire batch: float32 RGB [0,1] → uint8 RGB [0,255], one GPU→CPU transfer
        imgs_rgb_np: np.ndarray = (
            image
            .mul(255)
            .clamp(0, 255)
            .to(torch.uint8)
            .cpu()
            .numpy()
        )  # shape: (B, H, W, 3), uint8, RGB

        result_frames = []
        prev_landmarks: list = []
        missed = 0

        for i in range(B):
            try:
                current = backend.get_landmarks(imgs_rgb_np[i])
            except Exception as exc:
                print(f"[FaceAlignment] frame {i} error: {exc}")
                current = []

            if current:
                prev_landmarks = current
            else:
                missed += 1
                current = prev_landmarks  # carry-over from last good frame

            # Build canvas
            if background == "original":
                canvas = Image.fromarray(imgs_rgb_np[i], mode="RGB")
            else:
                canvas = Image.new("RGB", (W, H), (0, 0, 0))

            if current:
                _draw_fa_landmarks(
                    canvas, current,
                    dot_size=dot_size,
                    draw_connections=draw_connections,
                    dot_color=dc,
                    line_color=lc,
                    line_width=line_width,
                )

            out = np.array(canvas, dtype=np.float32) / 255.0
            result_frames.append(torch.from_numpy(out))

        if missed:
            print(f"[FaceAlignment] No face in {missed}/{B} frames (used carry-over).")

        return (torch.stack(result_frames),)


NODE_CLASS_MAPPINGS = {
    "FaceAlignment-FaceMesh": FaceAlignmentFaceMeshNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FaceAlignment-FaceMesh": "FaceAlignment-FaceMesh",
}