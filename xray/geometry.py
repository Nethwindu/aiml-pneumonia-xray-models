from pathlib import Path

import cv2
import numpy as np

from .config import PipelineConfig
from .integrity import load_grey


def _fallback_box(height: int, width: int, fraction: float) -> tuple[int, int, int, int]:
    crop_w, crop_h = int(width * fraction), int(height * fraction)
    x0, y0 = (width - crop_w) // 2, (height - crop_h) // 2
    return x0, y0, x0 + crop_w, y0 + crop_h


def lung_box(grey: np.ndarray, cfg: PipelineConfig) -> tuple[tuple[int, int, int, int], bool]:
    height, width = grey.shape
    work = cfg.lung_work_size
    small = cv2.GaussianBlur(cv2.resize(grey, (work, work), interpolation=cv2.INTER_AREA), (5, 5), 0)
    margin = int(work * (1 - cfg.lung_center_fraction) / 2)
    center = small[margin : work - margin, margin : work - margin]
    threshold, _ = cv2.threshold(center, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = (small < threshold).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.lung_open_kernel, cfg.lung_open_kernel))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    count, _, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)

    candidates = []
    for i in range(1, count):
        x, y, w, h, area = stats[i]
        touches_border = x == 0 or y == 0 or x + w >= work or y + h >= work
        if touches_border or area < cfg.lung_min_component_fraction * work * work:
            continue
        candidates.append((area, x, y, x + w, y + h))
    if len(candidates) < 2:
        return _fallback_box(height, width, cfg.lung_fallback_crop_fraction), True

    chosen = sorted(candidates, reverse=True)[:2]
    x0 = min(c[1] for c in chosen)
    y0 = min(c[2] for c in chosen)
    x1 = max(c[3] for c in chosen)
    y1 = max(c[4] for c in chosen)
    pad = int(work * cfg.lung_margin_fraction)
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(work, x1 + pad), min(work, y1 + pad)
    if (x1 - x0) < cfg.lung_min_box_width_fraction * work:
        return _fallback_box(height, width, cfg.lung_fallback_crop_fraction), True
    if (x1 - x0) * (y1 - y0) < cfg.lung_min_box_fraction * work * work:
        return _fallback_box(height, width, cfg.lung_fallback_crop_fraction), True

    sx, sy = width / work, height / work
    return (int(x0 * sx), int(y0 * sy), int(np.ceil(x1 * sx)), int(np.ceil(y1 * sy))), False


def letterbox(grey: np.ndarray, size: int) -> np.ndarray:
    height, width = grey.shape
    side = max(height, width)
    canvas = np.zeros((side, side), dtype=np.uint8)
    top, left = (side - height) // 2, (side - width) // 2
    canvas[top : top + height, left : left + width] = grey
    return cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA)


def process_image(args: tuple[str, PipelineConfig]) -> dict:
    path_str, cfg = args
    grey = load_grey(Path(path_str))
    (x0, y0, x1, y1), fallback = lung_box(grey, cfg)
    return {
        "full": letterbox(grey, cfg.image_size),
        "lung": letterbox(grey[y0:y1, x0:x1], cfg.image_size),
        "lung_box": (x0, y0, x1, y1),
        "lung_fallback": fallback,
    }
