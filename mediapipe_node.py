"""
Mediapipe-FaceMesh — ComfyUI custom node
依赖: pip install mediapipe opencv-python-headless
兼容: mediapipe >= 0.10（已移除 mp.solutions，仅使用 mp.tasks Task API）
"""

import numpy as np

# ── NumPy 2.0 兼容补丁 ──────────────────────────────────────────────────────
_NP2_COMPAT = {
    "bool_":    np.bool_,   "int_":     np.intp,
    "float_":   np.float64, "complex_": np.complex128,
    "object_":  np.object_, "str_":     np.str_,
    "unicode_": np.str_,    "string_":  np.bytes_,
    "bytes_":   np.bytes_,  "int0":     np.intp,
    "uint0":    np.uintp,
}
for _alias, _target in _NP2_COMPAT.items():
    if not hasattr(np, _alias):
        setattr(np, _alias, _target)
del _alias, _target, _NP2_COMPAT
# ────────────────────────────────────────────────────────────────────────────

import cv2
import torch
import urllib.request
import os
from dataclasses import dataclass, field
from typing import Optional

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

from ._mp_paths import get_mp_models_dir


# ---------------------------------------------------------------------------
# 模型下载
# ---------------------------------------------------------------------------

_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
_MODEL_PATH = os.path.join(get_mp_models_dir(), "face_landmarker_v2.task")


def _ensure_model():
    if not os.path.exists(_MODEL_PATH):
        print(f"[MediapipeFaceMesh] Downloading model → {_MODEL_PATH} …")
        urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)


# ---------------------------------------------------------------------------
# ControlNet 配色表（复现 mp.solutions 时代的 DrawingSpec 颜色）
# 注意：原始代码写入 BGR，这里统一用 RGB
# ---------------------------------------------------------------------------

# (R, G, B)
_CN_HEAD       = (10,  200, 10)
_CN_LEFT_EYE   = (10,  200, 180)
_CN_LEFT_BROW  = (10,  220, 180)
_CN_RIGHT_EYE  = (180, 200, 10)
_CN_RIGHT_BROW = (180, 220, 10)
_CN_MOUTH      = (10,  180, 10)
_CN_RIGHT_IRIS = (10,  200, 250)
_CN_LEFT_IRIS  = (250, 200, 10)

_CN_LINE_THICKNESS = 2
_CN_IRIS_HALFWIDTH = 2

# MediaPipe FaceMesh 各区域连线集合（edge = frozenset(a, b)）
# 在新版 API 中没有现成常量，手动定义（与旧版 FACEMESH_* 完全一致）

def _ring(ids: list) -> list:
    """将点序列首尾相连，生成边列表 [(a,b), ...]"""
    return [(ids[i], ids[(i+1) % len(ids)]) for i in range(len(ids))]

def _chain(ids: list) -> list:
    """将点序列依次相连（不闭合）"""
    return [(ids[i], ids[i+1]) for i in range(len(ids)-1)]

# 脸部轮廓
_OVAL_IDS = [10,338,297,332,284,251,389,356,454,323,361,288,
             397,365,379,378,400,377,152,148,176,149,150,136,
             172,58,132,93,234,127,162,21,54,103,67,109]
# 左眼（FACEMESH_LEFT_EYE）
_LEFT_EYE_IDS  = [362,382,381,380,374,373,390,249,263,466,388,387,386,385,384,398]
# 右眼（FACEMESH_RIGHT_EYE）
_RIGHT_EYE_IDS = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]
# 左眉（FACEMESH_LEFT_EYEBROW）
_LEFT_BROW_IDS  = [276,283,282,295,285,300,293,334,296,336]
# 右眉（FACEMESH_RIGHT_EYEBROW）
_RIGHT_BROW_IDS = [46,53,52,65,55,70,63,105,66,107]
# 唇部（FACEMESH_LIPS 外圈+内圈）
_LIPS_OUTER_IDS = [61,185,40,39,37,0,267,269,270,409,291,375,321,405,314,17,84,181,91,146]
_LIPS_INNER_IDS = [78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95]
# 虹膜中心点索引
_RIGHT_IRIS_IDX = 468
_LEFT_IRIS_IDX  = 473

# 连线定义：(边列表, RGB颜色)
_CN_CONNECTIONS: list[tuple[list, tuple]] = [
    (_ring(_OVAL_IDS),       _CN_HEAD),
    (_ring(_LEFT_EYE_IDS),   _CN_LEFT_EYE),
    (_ring(_RIGHT_EYE_IDS),  _CN_RIGHT_EYE),
    (_chain(_LEFT_BROW_IDS),  _CN_LEFT_BROW),
    (_chain(_RIGHT_BROW_IDS), _CN_RIGHT_BROW),
    (_ring(_LIPS_OUTER_IDS), _CN_MOUTH),
    (_ring(_LIPS_INNER_IDS), _CN_MOUTH),
]


# ---------------------------------------------------------------------------
# Dense 模式连线表
# ---------------------------------------------------------------------------

_DENSE_REGIONS = {
    "face_oval":     (_ring(_OVAL_IDS),                    "white"),
    "lips_outer":    (_ring(_LIPS_OUTER_IDS),              "red"),
    "lips_inner":    (_ring(_LIPS_INNER_IDS),              "magenta"),
    "right_eyebrow": (_chain(_RIGHT_BROW_IDS),             "cyan"),
    "left_eyebrow":  (_chain(_LEFT_BROW_IDS),              "cyan"),
    "nose_bridge":   (_chain([168,6,197,195,5,4]),         "yellow"),
    "nose_bottom":   (_chain([4,45,220,115,48,64,98,97,2,
                              326,327,294,278,440,344,275,4]), "yellow"),
    "right_eye":     (_ring(_RIGHT_EYE_IDS),               "green"),
    "left_eye":      (_ring(_LEFT_EYE_IDS),                "green"),
}

_COLOR_MAP = {
    "white":   (255, 255, 255), "red":     (255,  50,  50),
    "green":   ( 50, 220,  50), "blue":    ( 50, 120, 255),
    "yellow":  (255, 230,  30), "cyan":    (  0, 220, 220),
    "magenta": (220,  50, 220), "orange":  (255, 150,  30),
}

# ---------------------------------------------------------------------------
# Wink 优化关键点
# ---------------------------------------------------------------------------

_RIGHT_EYE_UPPER    = [159,158,157,160]
_RIGHT_EYE_LOWER    = [145,144,163,153]
_LEFT_EYE_UPPER     = [386,385,384,387]
_LEFT_EYE_LOWER     = [374,373,390,380]
_RIGHT_EYE_INNER    = 133
_RIGHT_EYE_OUTER_PT = 33
_LEFT_EYE_INNER     = 362
_LEFT_EYE_OUTER_PT  = 263

_BS_BLINK_L = "eyeBlinkLeft"
_BS_BLINK_R = "eyeBlinkRight"


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------

@dataclass
class FrameResult:
    landmarks:   Optional[np.ndarray] = None  # (478, 3) float32 归一化
    blink_left:  float = 0.0
    blink_right: float = 0.0
    valid: bool = False


# ---------------------------------------------------------------------------
# Backend（纯 Task API）
# ---------------------------------------------------------------------------

class _MediapipeFaceMeshBackend:
    def __init__(self):
        _ensure_model()
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=_MODEL_PATH),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            num_faces=4,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self._detector = mp_vision.FaceLandmarker.create_from_options(opts)
        print("[MediapipeFaceMesh] FaceLandmarker (Task API) loaded.")

    def detect(self, img_rgb: np.ndarray) -> list[FrameResult]:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        result   = self._detector.detect(mp_image)
        out = []
        for i, face_lms in enumerate(result.face_landmarks):
            lm = np.array([[p.x, p.y, p.z] for p in face_lms], dtype=np.float32)
            bl = br = 0.0
            if result.face_blendshapes and i < len(result.face_blendshapes):
                bs = {c.category_name: c.score for c in result.face_blendshapes[i]}
                bl = float(bs.get(_BS_BLINK_L, 0.0))
                br = float(bs.get(_BS_BLINK_R, 0.0))
            out.append(FrameResult(landmarks=lm, blink_left=bl, blink_right=br, valid=True))
        return out


_mp_backend: Optional[_MediapipeFaceMeshBackend] = None

def _get_backend() -> _MediapipeFaceMeshBackend:
    global _mp_backend
    if _mp_backend is None:
        _mp_backend = _MediapipeFaceMeshBackend()
    return _mp_backend


# ---------------------------------------------------------------------------
# Wink 修正
# ---------------------------------------------------------------------------

def _apply_wink_correction(
    lm: np.ndarray, score: float,
    upper: list, lower: list,
    inner: int, outer: int,
    threshold: float,
) -> np.ndarray:
    if score < threshold:
        return lm
    lm = lm.copy()
    t  = min((score - threshold) / (1.0 - threshold + 1e-6), 1.0)
    xi, yi = lm[inner, 0], lm[inner, 1]
    xo, yo = lm[outer, 0], lm[outer, 1]
    span = xo - xi + 1e-6
    for idx in upper + lower:
        a  = np.clip((lm[idx, 0] - xi) / span, 0, 1)
        cy = yi + a * (yo - yi)
        lm[idx, 1] += t * (cy - lm[idx, 1])
    return lm


# ---------------------------------------------------------------------------
# 视频平滑
# ---------------------------------------------------------------------------

class _LandmarkSmoother:
    def __init__(self, alpha: float, max_gap: int):
        self.alpha   = alpha
        self.max_gap = max_gap
        self._buf:  Optional[np.ndarray] = None
        self._miss: int = 0

    def update(self, lm: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if lm is not None:
            self._miss = 0
            self._buf  = lm if self._buf is None \
                         else self.alpha * lm + (1.0 - self.alpha) * self._buf
            return self._buf.copy()
        self._miss += 1
        if self._miss > self.max_gap:
            self._buf  = None
            self._miss = 0
            return None
        return self._buf.copy() if self._buf is not None else None


# ---------------------------------------------------------------------------
# 绘制工具
# ---------------------------------------------------------------------------

def _lm_to_px(lm: np.ndarray, W: int, H: int) -> np.ndarray:
    """归一化坐标 → 像素坐标，返回 (N, 2) int32"""
    px = lm[:, :2].copy()
    px[:, 0] *= W
    px[:, 1] *= H
    return px.astype(np.float32)


def _draw_edges(canvas: np.ndarray, px: np.ndarray,
                edges: list, color: tuple, thickness: int):
    for a, b in edges:
        if a >= len(px) or b >= len(px):
            continue
        pt1 = (int(round(px[a, 0])), int(round(px[a, 1])))
        pt2 = (int(round(px[b, 0])), int(round(px[b, 1])))
        cv2.line(canvas, pt1, pt2, color, thickness, cv2.LINE_AA)


def _draw_iris(canvas: np.ndarray, px: np.ndarray,
               idx: int, color: tuple, halfwidth: int):
    if idx >= len(px):
        return
    ix, iy = int(round(px[idx, 0])), int(round(px[idx, 1]))
    canvas[iy-halfwidth:iy+halfwidth, ix-halfwidth:ix+halfwidth] = color


def _render_controlnet(
    canvas: np.ndarray,
    lm_px: np.ndarray,
    show_dots: bool,
    show_connections: bool,
    per_region_color: bool,
    uni_color: tuple,
    dot_size: int,
):
    """
    ControlNet MediaPipe Face 预处理器输出。
    show_connections : True  → 绘制连线（原始 ControlNet 效果）
                       False → 只绘制 landmark 点
    per_region_color : True  → 各区域独立配色
                       False → 全部使用 uni_color
    """
    # 连线区域的点集合（用于 show_connections=False 时确定要画哪些点）
    _CN_REGION_POINT_IDS = [
        (_OVAL_IDS,       _CN_HEAD,       _CN_RIGHT_IRIS),  # 占位，下面单独处理
    ]
    # 按区域定义点集 + 对应颜色（与 _CN_CONNECTIONS 顺序一致）
    _CN_REGION_DOTS: list[tuple[list, tuple]] = [
        (_OVAL_IDS,        _CN_HEAD),
        (_LEFT_EYE_IDS,    _CN_LEFT_EYE),
        (_RIGHT_EYE_IDS,   _CN_RIGHT_EYE),
        (_LEFT_BROW_IDS,   _CN_LEFT_BROW),
        (_RIGHT_BROW_IDS,  _CN_RIGHT_BROW),
        (_LIPS_OUTER_IDS,  _CN_MOUTH),
        (_LIPS_INNER_IDS,  _CN_MOUTH),
    ]

    if show_connections:
        for edges, color in _CN_CONNECTIONS:
            c = color if per_region_color else uni_color
            _draw_edges(canvas, lm_px, edges, c, _CN_LINE_THICKNESS)
    else:
        # 只画点：取各区域涉及的所有点索引（去重）
        r = max(1, dot_size)
        drawn = set()
        for ids, color in _CN_REGION_DOTS:
            c = color if per_region_color else uni_color
            for idx in ids:
                if idx in drawn or idx >= len(lm_px):
                    continue
                drawn.add(idx)
                x, y = int(round(lm_px[idx, 0])), int(round(lm_px[idx, 1]))
                cv2.circle(canvas, (x, y), r, c, -1, cv2.LINE_AA)

    # 瞳孔始终绘制
    iris_r = _CN_RIGHT_IRIS if per_region_color else uni_color
    iris_l = _CN_LEFT_IRIS  if per_region_color else uni_color
    _draw_iris(canvas, lm_px, _RIGHT_IRIS_IDX, iris_r, _CN_IRIS_HALFWIDTH)
    _draw_iris(canvas, lm_px, _LEFT_IRIS_IDX,  iris_l, _CN_IRIS_HALFWIDTH)


def _render_dense(canvas: np.ndarray, lm_px: np.ndarray,
                  dot_size: int, line_width: int,
                  show_dots: bool, show_connections: bool,
                  per_region_color: bool, uni_color: tuple):
    if show_connections:
        for _, (edges, dc) in _DENSE_REGIONS.items():
            color = _COLOR_MAP[dc] if per_region_color else uni_color
            _draw_edges(canvas, lm_px, edges, color, line_width)
    if show_dots:
        r = max(1, dot_size)
        for x, y in lm_px:
            cv2.circle(canvas, (int(round(x)), int(round(y))),
                       r, uni_color, -1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# ComfyUI 节点
# ---------------------------------------------------------------------------

class MediapipeFaceMeshNode:
    CATEGORY = "image/face"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("landmark_image",)
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),

                "landmark_type": (["dense", "controlnet"], {
                    "default": "controlnet",
                    # controlnet : ControlNet MediaPipe Face 预处理器标准输出
                    # dense      : 全部 478 点 + 自定义分区连线
                }),

                # 显示设置（dense 模式有效）
                "show_dots":        ("BOOLEAN", {"default": True}),
                "show_connections": ("BOOLEAN", {"default": True}),
                "dot_size": ("INT", {
                    "default": 2, "min": 1, "max": 8,
                    "step": 1, "display": "number",
                }),
                "line_width": ("INT", {
                    "default": 1, "min": 1, "max": 5,
                    "step": 1, "display": "number",
                }),
                "per_region_color": ("BOOLEAN", {"default": True}),
                "uniform_color": (list(_COLOR_MAP.keys()), {"default": "white"}),

                # 背景（两种模式均有效）
                "background": (["black", "original"], {"default": "black"}),

                # 视频平滑
                "video_smooth": ("BOOLEAN", {"default": True}),
                "smooth_alpha": ("FLOAT", {
                    "default": 0.5, "min": 0.05, "max": 1.0,
                    "step": 0.05, "display": "number",
                }),
                "smooth_max_gap": ("INT", {
                    "default": 8, "min": 1, "max": 30,
                    "step": 1, "display": "number",
                }),

                # Wink 优化
                "wink_correction": ("BOOLEAN", {"default": True}),
                "wink_threshold": ("FLOAT", {
                    "default": 0.35, "min": 0.1, "max": 0.9,
                    "step": 0.05, "display": "number",
                }),
            }
        }

    def run(
        self,
        image: torch.Tensor,
        landmark_type: str,
        show_dots: bool,
        show_connections: bool,
        dot_size: int,
        line_width: int,
        per_region_color: bool,
        uniform_color: str,
        background: str,
        video_smooth: bool,
        smooth_alpha: float,
        smooth_max_gap: int,
        wink_correction: bool,
        wink_threshold: float,
    ):
        B, H, W, _ = image.shape
        backend   = _get_backend()
        uni_color = _COLOR_MAP[uniform_color]

        imgs_rgb_np: np.ndarray = (
            image.mul(255).clamp(0, 255).to(torch.uint8).cpu().numpy()
        )

        smoothers = [
            _LandmarkSmoother(alpha=smooth_alpha, max_gap=smooth_max_gap)
            for _ in range(4)
        ]

        result_frames = []
        prev_results: list[FrameResult] = []
        missed = 0

        for i in range(B):
            try:
                frame_results = backend.detect(imgs_rgb_np[i])
            except Exception as exc:
                print(f"[MediapipeFaceMesh] frame {i} error: {exc}")
                frame_results = []

            if frame_results:
                prev_results = frame_results
            else:
                missed += 1
                frame_results = prev_results

            # ── 平滑 ──
            smoothed: list[FrameResult] = []
            for fi, fr in enumerate(frame_results[:4]):
                sm_lm = smoothers[fi].update(fr.landmarks) \
                        if video_smooth else fr.landmarks
                smoothed.append(FrameResult(
                    landmarks=sm_lm,
                    blink_left=fr.blink_left,
                    blink_right=fr.blink_right,
                    valid=(sm_lm is not None),
                ))

            # ── Wink 修正 ──
            if wink_correction:
                for fr in smoothed:
                    if fr.landmarks is None:
                        continue
                    fr.landmarks = _apply_wink_correction(
                        fr.landmarks, fr.blink_right,
                        _RIGHT_EYE_UPPER, _RIGHT_EYE_LOWER,
                        _RIGHT_EYE_INNER, _RIGHT_EYE_OUTER_PT,
                        wink_threshold,
                    )
                    fr.landmarks = _apply_wink_correction(
                        fr.landmarks, fr.blink_left,
                        _LEFT_EYE_UPPER, _LEFT_EYE_LOWER,
                        _LEFT_EYE_INNER, _LEFT_EYE_OUTER_PT,
                        wink_threshold,
                    )

            # ── 绘制 ──
            if background == "original":
                canvas = imgs_rgb_np[i].copy()
            else:
                canvas = np.zeros((H, W, 3), dtype=np.uint8)

            for fr in smoothed:
                if fr.landmarks is None:
                    continue
                lm_px = _lm_to_px(fr.landmarks, W, H)
                if landmark_type == "controlnet":
                    _render_controlnet(
                        canvas, lm_px,
                        show_dots, show_connections,
                        per_region_color, uni_color, dot_size,
                    )
                else:
                    _render_dense(
                        canvas, lm_px, dot_size, line_width,
                        show_dots, show_connections, per_region_color, uni_color,
                    )

            out = torch.from_numpy(canvas.astype(np.float32) / 255.0)
            result_frames.append(out)

        if missed:
            print(f"[MediapipeFaceMesh] No face in {missed}/{B} frames (carry-over used).")

        return (torch.stack(result_frames),)


# ---------------------------------------------------------------------------
# 注册
# ---------------------------------------------------------------------------

NODE_CLASS_MAPPINGS        = {"Mediapipe-FaceMesh": MediapipeFaceMeshNode}
NODE_DISPLAY_NAME_MAPPINGS = {"Mediapipe-FaceMesh": "Mediapipe-FaceMesh"}