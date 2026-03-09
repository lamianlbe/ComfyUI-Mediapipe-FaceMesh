import numpy as np
import torch
from PIL import Image, ImageDraw

from ._mp_paths import get_mp_models_dir

_MP_MODELS_DIR = get_mp_models_dir()
_backend = None  # cached after first use


# ---------------------------------------------------------------------------
# Backend: InsightFace buffalo_l (SCRFD detection + 2d106det landmarks)
# ---------------------------------------------------------------------------

class _FaceMeshBackend:
    """
    InsightFace buffalo_l: SCRFD face detection + 2d106det 106-pt landmarks.
    onnxruntime uses CUDAExecutionProvider when available, falls back to CPU.
    """

    def __init__(self, det_size: tuple):
        from insightface.app import FaceAnalysis
        import onnxruntime as ort

        providers = ort.get_available_providers()
        ctx_id = 0 if torch.cuda.is_available() else -1

        print(f"[FaceMesh] Loading buffalo_l — providers={providers}, "
              f"ctx_id={ctx_id}, det_size={det_size} …")

        self._app = FaceAnalysis(name="buffalo_l", root=_MP_MODELS_DIR, providers=providers)
        self._app.prepare(ctx_id=ctx_id, det_size=det_size, det_thresh=0.3)
        print(f"[FaceMesh] Models loaded: {list(self._app.models.keys())}")

    def get_landmarks(self, img_bgr: np.ndarray) -> list:
        """img_bgr: uint8 (H, W, 3) BGR array. Returns list of (106, 2) float32 arrays."""
        faces = self._app.get(img_bgr)
        return [
            face.landmark_2d_106
            for face in faces
            if getattr(face, "landmark_2d_106", None) is not None
        ]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_det_size(h: int, w: int) -> tuple:
    """Round up to nearest multiple of 32 (SCRFD requirement)."""
    def _r32(n):
        return max(32, ((n + 31) // 32) * 32)
    return (_r32(w), _r32(h))


def _get_backend(det_size: tuple) -> _FaceMeshBackend:
    global _backend
    if _backend is None:
        _backend = _FaceMeshBackend(det_size)
    return _backend


def _draw_landmarks(canvas: Image.Image, landmarks_list: list, landmark_size: int):
    draw = ImageDraw.Draw(canvas)
    r = landmark_size - 1  # size 1→0px, 2→1px, 3→2px, 4→3px
    for lms in landmarks_list:
        for (x, y) in lms:
            xi, yi = int(round(x)), int(round(y))
            draw.ellipse([xi - r, yi - r, xi + r, yi + r], fill=(255, 255, 255))


# ---------------------------------------------------------------------------
# ComfyUI node
# ---------------------------------------------------------------------------

class InsightFaceFaceMeshNode:
    CATEGORY = "image/face"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("landmark_image",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "landmark_size": ("INT", {
                    "default": 2,
                    "min": 1,
                    "max": 4,
                    "step": 1,
                    "display": "number",
                }),
            }
        }

    def run(self, image: torch.Tensor, landmark_size: int):
        """
        image : [B, H, W, C] float32 tensor, values in [0, 1], RGB.

        Returns [B, H, W, C] float32 tensor with white 106-pt face landmarks
        on a black background, same spatial size as input.

        Tracking: when a frame has no detections the previous frame's
        landmarks are reused so video sequences don't flicker.
        """
        B, H, W, _ = image.shape
        backend = _get_backend(_make_det_size(H, W))

        # Preprocess the whole batch on GPU in one pass:
        #   float32 RGB [0,1]  →  uint8 BGR [0,255]
        # Then a single GPU→CPU transfer for the entire batch.
        imgs_bgr_np: np.ndarray = (
            image[:, :, :, [2, 1, 0]]   # RGB → BGR (channel index swap on GPU)
            .mul(255)
            .clamp(0, 255)
            .to(torch.uint8)
            .cpu()
            .numpy()                    # one transfer for all B frames
        )                               # shape: (B, H, W, 3), uint8, BGR

        result_frames = []
        prev_landmarks: list = []
        missed = 0

        for i in range(B):
            try:
                current = backend.get_landmarks(imgs_bgr_np[i])
            except Exception as exc:
                print(f"[FaceMesh] frame {i} error: {exc}")
                current = []

            if current:
                prev_landmarks = current
            else:
                missed += 1
                current = prev_landmarks  # carry-over from last good frame

            canvas = Image.new("RGB", (W, H), (0, 0, 0))
            if current:
                _draw_landmarks(canvas, current, landmark_size)

            out = np.array(canvas, dtype=np.float32) / 255.0
            result_frames.append(torch.from_numpy(out))

        if missed:
            print(f"[FaceMesh] No face in {missed}/{B} frames (used carry-over).")

        return (torch.stack(result_frames),)


NODE_CLASS_MAPPINGS = {
    "InsightFace-FaceMesh": InsightFaceFaceMeshNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "InsightFace-FaceMesh": "InsightFace-FaceMesh",
}
