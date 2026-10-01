import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths
from .config import TEST_FOLD, VIEWS, PipelineConfig
from .features import FAMILIES, extract, feature_filename
from .splits import cv_positions
from .variants import make_variant

MANIFEST_DTYPES = {"rel_path": str, "sha256": str, "phash": str, "group_id": str, "drop_reason": str}


@dataclass
class ProcessedData:
    root: Path
    manifest: pd.DataFrame
    provenance: dict
    cfg: PipelineConfig
    _stores: dict = field(default_factory=dict, repr=False)

    @property
    def labels(self) -> np.ndarray:
        return self.manifest["label_int"].to_numpy(dtype=np.int64)

    @property
    def folds(self) -> np.ndarray:
        return self.manifest["fold"].to_numpy(dtype=np.int64)

    @property
    def pool_idx(self) -> np.ndarray:
        return np.nonzero(self.folds != TEST_FOLD)[0]

    @property
    def test_idx(self) -> np.ndarray:
        return np.nonzero(self.folds == TEST_FOLD)[0]

    def fold_split(self, fold: int) -> tuple[np.ndarray, np.ndarray]:
        pool = self.pool_idx
        pool_folds = self.folds[pool]
        return pool[pool_folds != fold], pool[pool_folds == fold]

    def cv_splits(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return cv_positions(self.folds[self.pool_idx], self.cfg.n_folds)

    def images(self, view: str = "lung", clahe: bool = False, size: int | None = None) -> np.ndarray:
        if view not in VIEWS:
            raise ValueError(f"unknown view {view!r}; choose from {VIEWS}")
        if view not in self._stores:
            self._stores[view] = np.load(self.root / f"images_{view}.npy")
        return make_variant(self._stores[view], self.cfg, clahe=clahe, size=size)

    def features(self, family: str, view: str = "lung", clahe: bool = False) -> tuple[np.ndarray, list[str]]:
        if family not in FAMILIES:
            raise ValueError(f"unknown feature family {family!r}; choose from {FAMILIES}")
        name = feature_filename(family, view, clahe)
        names_file = f"{family}.names.json"
        for directory in (self.root / "features", paths.cache_root() / self.root.name):
            if (directory / name).is_file() and (directory / names_file).is_file():
                return np.load(directory / name), json.loads((directory / names_file).read_text())
        matrix, names = extract(family, self.images(view, clahe), self.cfg)
        if family != "pixels":
            cache = paths.cache_root() / self.root.name
            cache.mkdir(parents=True, exist_ok=True)
            np.save(cache / name, matrix)
            (cache / names_file).write_text(json.dumps(names))
        return matrix, names

    def describe(self) -> pd.DataFrame:
        table = self.manifest.assign(part=np.where(self.folds == TEST_FOLD, "test", "fold " + self.manifest["fold"].astype(str)))
        return table.groupby(["part", "label"]).size().unstack(fill_value=0)


def load(version: str = "v1", root: Path | None = None) -> ProcessedData:
    root = Path(root) if root else paths.processed_root(version)
    full = pd.read_csv(root / paths.MANIFEST_NAME, dtype=MANIFEST_DTYPES, keep_default_na=True)
    kept = full[full["store_index"].notna()].sort_values("store_index").reset_index(drop=True)
    kept["fold"] = kept["fold"].astype(int)
    kept["store_index"] = kept["store_index"].astype(int)
    provenance = json.loads((root / paths.PROVENANCE_NAME).read_text())
    known = PipelineConfig.__dataclass_fields__
    cfg = PipelineConfig(**{k: v for k, v in provenance.get("config", {}).items() if k in known})
    return ProcessedData(root=root, manifest=kept, provenance=provenance, cfg=cfg)
