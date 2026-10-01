import cv2
import numpy as np

from .config import PipelineConfig


def apply_clahe(images: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip_limit, tileGridSize=(cfg.clahe_tile_grid, cfg.clahe_tile_grid))
    return np.stack([clahe.apply(image) for image in images])


def resize_all(images: np.ndarray, size: int) -> np.ndarray:
    if images.shape[1] == size:
        return np.asarray(images)
    interpolation = cv2.INTER_AREA if size < images.shape[1] else cv2.INTER_LINEAR
    return np.stack([cv2.resize(image, (size, size), interpolation=interpolation) for image in images])


def make_variant(images: np.ndarray, cfg: PipelineConfig, clahe: bool = False, size: int | None = None) -> np.ndarray:
    result = apply_clahe(images, cfg) if clahe else np.asarray(images)
    return resize_all(result, size) if size else result
