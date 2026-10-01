import numpy as np

from .config import PipelineConfig
from .variants import resize_all

FAMILIES = ("pixels", "hog", "texture")
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")
GLCM_DISTANCES = (1, 3, 5)
GLCM_ANGLES = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
LBP_SETTINGS = ((8, 1), (16, 2))
PERCENTILES = (5, 25, 50, 75, 95)


def pixel_features(images: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, list[str]]:
    size = cfg.pixel_feature_size
    small = resize_all(images, size).reshape(len(images), -1).astype(np.float32) / 255.0
    names = [f"px_{r}_{c}" for r in range(size) for c in range(size)]
    return small, names


def hog_features(images: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, list[str]]:
    from skimage.feature import hog

    small = resize_all(images, cfg.hog_size)
    rows = [
        hog(
            image,
            orientations=cfg.hog_orientations,
            pixels_per_cell=(cfg.hog_pixels_per_cell, cfg.hog_pixels_per_cell),
            cells_per_block=(2, 2),
            block_norm="L2-Hys",
            feature_vector=True,
        )
        for image in small
    ]
    matrix = np.asarray(rows, dtype=np.float32)
    return matrix, [f"hog_{i}" for i in range(matrix.shape[1])]


def _intensity_stats(image: np.ndarray) -> list[float]:
    values = image.astype(np.float64).ravel()
    mean, std = values.mean(), values.std()
    z = (values - mean) / std if std > 0 else np.zeros_like(values)
    histogram = np.bincount(image.ravel(), minlength=256).astype(np.float64)
    probabilities = histogram[histogram > 0] / values.size
    entropy = float(-(probabilities * np.log2(probabilities)).sum())
    return [mean, std, float((z**3).mean()), float((z**4).mean() - 3), *np.percentile(values, PERCENTILES), entropy]


def _texture_row(image: np.ndarray, levels: int) -> list[float]:
    from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

    row = _intensity_stats(image)
    for points, radius in LBP_SETTINGS:
        codes = local_binary_pattern(image, points, radius, method="uniform")
        histogram, _ = np.histogram(codes, bins=points + 2, range=(0, points + 2), density=True)
        row.extend(histogram.tolist())
    quantised = (image.astype(np.uint16) * levels // 256).astype(np.uint8)
    matrix = graycomatrix(quantised, GLCM_DISTANCES, GLCM_ANGLES, levels=levels, symmetric=True, normed=True)
    for prop in GLCM_PROPS:
        row.extend(graycoprops(matrix, prop).mean(axis=1).tolist())
    return row


def texture_names() -> list[str]:
    names = ["int_mean", "int_std", "int_skew", "int_kurtosis", *[f"int_p{p}" for p in PERCENTILES], "int_entropy"]
    for points, radius in LBP_SETTINGS:
        names.extend(f"lbp_p{points}r{radius}_bin{b}" for b in range(points + 2))
    for prop in GLCM_PROPS:
        names.extend(f"glcm_{prop.lower()}_d{d}" for d in GLCM_DISTANCES)
    return names


def texture_features(images: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, list[str]]:
    matrix = np.asarray([_texture_row(image, cfg.glcm_levels) for image in images], dtype=np.float32)
    return matrix, texture_names()


EXTRACTORS = {"pixels": pixel_features, "hog": hog_features, "texture": texture_features}


def extract(family: str, images: np.ndarray, cfg: PipelineConfig) -> tuple[np.ndarray, list[str]]:
    if family not in EXTRACTORS:
        raise ValueError(f"unknown feature family {family!r}; choose from {FAMILIES}")
    return EXTRACTORS[family](images, cfg)


def feature_filename(family: str, view: str, clahe: bool) -> str:
    return f"{family}__{view}__{'clahe' if clahe else 'raw'}.npy"
