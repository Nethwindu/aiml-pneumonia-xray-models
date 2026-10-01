import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import TEST_FOLD, PipelineConfig


def assign_folds(frame: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    frame = frame.copy()
    frame["fold"] = pd.array([pd.NA] * len(frame), dtype="Int64")
    kept = frame["drop_reason"].isna()
    frame.loc[kept & (frame["split"] == "test"), "fold"] = TEST_FOLD
    pool = frame[kept & (frame["split"] == "train")]
    splitter = StratifiedGroupKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)
    for fold, (_, held) in enumerate(splitter.split(pool, pool["label_int"], groups=pool["group_id"])):
        frame.loc[pool.index[held], "fold"] = fold
    return frame


def fold_summary(frame: pd.DataFrame) -> pd.DataFrame:
    kept = frame[frame["fold"].notna()]
    table = kept.groupby("fold")["label_int"].agg(total="size", pneumonia="sum")
    table["normal"] = table["total"] - table["pneumonia"]
    table["pneumonia_fraction"] = (table["pneumonia"] / table["total"]).round(4)
    table["groups"] = kept.groupby("fold")["group_id"].nunique()
    return table


def cv_positions(folds: np.ndarray, n_folds: int) -> list[tuple[np.ndarray, np.ndarray]]:
    positions = np.arange(len(folds))
    return [(positions[folds != k], positions[folds == k]) for k in range(n_folds)]
