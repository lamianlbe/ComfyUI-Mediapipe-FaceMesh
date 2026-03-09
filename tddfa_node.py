import os
import sys
import types

import numpy as np
import torch
from PIL import Image, ImageDraw

_NODE_DIR = os.path.dirname(os.path.abspath(__file__))
_TDDFA_DIR = os.path.join(_NODE_DIR, "3DDFA_V2")

_backend = None  # cached after first use


# ---------------------------------------------------------------------------
# Pure-numpy NMS shim (replaces Cython cpu_nms that 3DDFA_V2 expects)
# ---------------------------------------------------------------------------

def _py_cpu_nms(dets: np.ndarray, thresh: float) -> np.ndarray:
    """Standard greedy NMS. dets: (N, 5) [x1,y1,x2,y2,score]. Returns keep indices."""
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep: list = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(iou <= thresh)[0] + 1]
    return np.array(keep, dtype=np.intp)


def _py_cpu_soft_nms(dets: np.ndarray, sigma: float = 0.5,
                     Nt: float = 0.3, threshold: float = 0.001,
                     method: int = 1) -> np.ndarray:
    """Soft-NMS. method: 0=hard, 1=linear, 2=gaussian. Modifies dets in-place."""
    dets = dets.copy()
    N = dets.shape[0]
    for i in range(N):
        max_idx = i + np.argmax(dets[i:, 4])
        dets[[i, max_idx]] = dets[[max_idx, i]]
        ix1, iy1, ix2, iy2, iscore = dets[i, :5]
        iarea = (ix2 - ix1 + 1) * (iy2 - iy1 + 1)
        for j in range(i + 1, N):
            xx1 = max(ix1, dets[j, 0])
            yy1 = max(iy1, dets[j, 1])
            xx2 = min(ix2, dets[j, 2])
            yy2 = min(iy2, dets[j, 3])
            w, h = max(0.0, xx2 - xx1 + 1), max(0.0, yy2 - yy1 + 1)
            inter = w * h
            iou = inter / (iarea + (dets[j, 2] - dets[j, 0] + 1) *
                           (dets[j, 3] - dets[j, 1] + 1) - inter)
            if method == 1:
                dets[j, 4] *= (1 - iou) if iou >= Nt else 1.0
            elif method == 2:
                dets[j, 4] *= np.exp(-(iou ** 2) / sigma)
            else:
                dets[j, 4] *= 0.0 if iou >= Nt else 1.0
    keep = np.where(dets[:, 4] >= threshold)[0]
    return dets[keep]


def _inject_nms_shim():
    """Register a pure-Python cpu_nms module so FaceBoxes skips the Cython build."""
    mod = types.ModuleType("FaceBoxes.utils.nms.cpu_nms")
    mod.cpu_nms = _py_cpu_nms
    mod.cpu_soft_nms = _py_cpu_soft_nms
    sys.modules["FaceBoxes.utils.nms.cpu_nms"] = mod


# ---------------------------------------------------------------------------
# Backend: 3DDFA_V2 (FaceBoxes detection + 3DMM landmark reconstruction)
# ---------------------------------------------------------------------------

class _TDDFA_V2_Backend:
    """
    3DDFA_V2: FaceBoxes face detection + MobileNet 3DMM fitting.
    Outputs 2D-projected face landmarks (sparse 68-pt or dense mesh).
    Pure PyTorch — works on CPU, CUDA, and MPS.
    """

    def __init__(self, dense: bool = False):
        if not os.path.isdir(_TDDFA_DIR):
            raise RuntimeError(
                f"[3DDFA_V2] Directory not found: {_TDDFA_DIR}\n"
                "Please clone the repo into this node's directory:\n"
                f"  cd {_NODE_DIR}\n"
                "  git clone https://github.com/cleardusk/3DDFA_V2.git"
            )

        import yaml

        self._dense = dense

        # 3DDFA_V2 uses bare-name imports like `from utils.io import _load`.
        # ComfyUI's environment likely has a different `utils` already cached
        # in sys.modules. We must:
        #   1. Stash conflicting sys.modules entries
        #   2. Put _TDDFA_DIR at the front of sys.path
        #   3. chdir so relative weight/config paths resolve
        #   4. Import 3DDFA_V2 modules
        #   5. Restore the stashed entries (only those not overwritten)

        # --- stash conflicting module names ---
        _conflict = ("utils", "bfm", "TDDFA", "FaceBoxes", "Sim3DR")
        stashed: dict = {}
        for key in list(sys.modules.keys()):
            if any(key == c or key.startswith(c + ".") for c in _conflict):
                stashed[key] = sys.modules.pop(key)

        if _TDDFA_DIR not in sys.path:
            sys.path.insert(0, _TDDFA_DIR)

        # Inject pure-Python NMS before FaceBoxes tries to load the Cython version
        _inject_nms_shim()

        # NumPy 2.0 removed np.long / np.float / np.int / np.bool / np.str;
        # 3DDFA_V2 still uses them. Patch in aliases to keep it working.
        for alias, target in [("long", np.int64), ("float", np.float64),
                              ("int", np.int64), ("bool", np.bool_),
                              ("str", np.str_), ("complex", np.complex128),
                              ("object", np.object_)]:
            if not hasattr(np, alias):
                setattr(np, alias, target)

        prev_cwd = os.getcwd()
        os.chdir(_TDDFA_DIR)
        try:
            cfg_path = os.path.join(_TDDFA_DIR, "configs", "mb1_120x120.yml")
            with open(cfg_path) as f:
                cfg = yaml.load(f, Loader=yaml.SafeLoader)

            from TDDFA import TDDFA
            from FaceBoxes import FaceBoxes

            gpu = torch.cuda.is_available()
            print(f"[3DDFA_V2] Loading FaceBoxes + TDDFA (gpu={gpu}, "
                  f"dense={dense}) …")
            self._tddfa = TDDFA(gpu_mode=gpu, **cfg)
            self._face_boxes = FaceBoxes()
        finally:
            os.chdir(prev_cwd)
            # Restore modules that 3DDFA_V2 didn't replace
            for key, mod in stashed.items():
                if key not in sys.modules:
                    sys.modules[key] = mod

        print("[3DDFA_V2] Models loaded.")

    def get_landmarks(self, img_bgr: np.ndarray) -> list:
        """
        img_bgr : uint8 (H, W, 3) BGR array.
        Returns : list of (N, 2) float32 arrays — 2D landmark coordinates
                  in pixel space, one array per detected face.
        """
        boxes = self._face_boxes(img_bgr)
        if len(boxes) == 0:
            return []

        param_lst, roi_box_lst = self._tddfa(img_bgr, boxes)
        ver_lst = self._tddfa.recon_vers(
            param_lst, roi_box_lst, dense_flag=self._dense
        )

        return [
            ver[:2, :].T.astype(np.float32)   # (3, N) → (N, 2)
            for ver in ver_lst
        ]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_backend(dense: bool) -> _TDDFA_V2_Backend:
    global _backend
    if _backend is None:
        _backend = _TDDFA_V2_Backend(dense=dense)
    return _backend


def _draw_landmarks(canvas: Image.Image, landmarks_list: list, landmark_size: int):
    draw = ImageDraw.Draw(canvas)
    r = landmark_size - 1
    for lms in landmarks_list:
        for (x, y) in lms:
            xi, yi = int(round(x)), int(round(y))
            draw.ellipse([xi - r, yi - r, xi + r, yi + r], fill=(255, 255, 255))


# ---------------------------------------------------------------------------
# ComfyUI node
# ---------------------------------------------------------------------------

class TDDFA_V2_FaceMeshNode:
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
                "dense": ("BOOLEAN", {"default": False}),
            }
        }

    def run(self, image: torch.Tensor, landmark_size: int, dense: bool):
        """
        image : [B, H, W, C] float32 tensor, values in [0, 1], RGB.
        dense : False → 68-pt sparse landmarks; True → dense face mesh.

        Returns [B, H, W, C] float32 tensor with white face landmarks
        on a black background, same spatial size as input.

        Tracking: previous frame's landmarks are reused when detection fails.
        """
        B, H, W, _ = image.shape
        backend = _get_backend(dense)

        # Batch preprocess on GPU: float32 RGB [0,1] → uint8 BGR [0,255]
        imgs_bgr_np: np.ndarray = (
            image[:, :, :, [2, 1, 0]]
            .mul(255)
            .clamp(0, 255)
            .to(torch.uint8)
            .cpu()
            .numpy()
        )

        result_frames = []
        prev_landmarks: list = []
        missed = 0

        for i in range(B):
            try:
                current = backend.get_landmarks(imgs_bgr_np[i])
            except Exception as exc:
                print(f"[3DDFA_V2] frame {i} error: {exc}")
                current = []

            if current:
                prev_landmarks = current
            else:
                missed += 1
                current = prev_landmarks

            canvas = Image.new("RGB", (W, H), (0, 0, 0))
            if current:
                _draw_landmarks(canvas, current, landmark_size)

            out = np.array(canvas, dtype=np.float32) / 255.0
            result_frames.append(torch.from_numpy(out))

        if missed:
            print(f"[3DDFA_V2] No face in {missed}/{B} frames (used carry-over).")

        return (torch.stack(result_frames),)


NODE_CLASS_MAPPINGS = {
    "3DDFA_V2-FaceMesh": TDDFA_V2_FaceMeshNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "3DDFA_V2-FaceMesh": "3DDFA_V2-FaceMesh",
}
