from dataclasses import asdict, dataclass

SPLITS = ("train", "test", "val")
CLASSES = ("NORMAL", "PNEUMONIA")
LABEL_TO_INT = {"NORMAL": 0, "PNEUMONIA": 1}
VIEWS = ("full", "lung")
TEST_FOLD = -1
SPLIT_KEEP_PRIORITY = {"test": 0, "train": 1, "val": 2}


@dataclass(frozen=True)
class PipelineConfig:
    seed: int = 42
    n_folds: int = 5
    image_size: int = 224

    phash_size: int = 8
    phash_highfreq_factor: int = 4
    near_duplicate_max_distance: int = 4
    near_duplicate_max_pixel_diff: float = 6.0

    min_side: int = 256
    min_aspect: float = 0.5
    max_aspect: float = 2.5
    min_mean_intensity: float = 15.0
    max_mean_intensity: float = 240.0
    min_std_intensity: float = 10.0
    discard_supplied_val: bool = True

    lung_work_size: int = 256
    lung_center_fraction: float = 0.6
    lung_open_kernel: int = 7
    lung_min_component_fraction: float = 0.01
    lung_margin_fraction: float = 0.05
    lung_min_box_fraction: float = 0.2
    lung_min_box_width_fraction: float = 0.5
    lung_fallback_crop_fraction: float = 0.8

    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8

    pixel_feature_size: int = 64
    hog_size: int = 128
    hog_pixels_per_cell: int = 16
    hog_orientations: int = 9
    glcm_levels: int = 32

    fold_ratio_tolerance: float = 0.03

    def to_dict(self) -> dict:
        return asdict(self)
