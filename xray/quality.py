import pandas as pd

from .config import PipelineConfig


def quality_reason(row: pd.Series, cfg: PipelineConfig) -> str | None:
    if not row["readable"]:
        return "unreadable"
    short_side = min(row["width"], row["height"])
    if short_side < cfg.min_side:
        return f"too_small:{short_side}px"
    aspect = row["width"] / row["height"]
    if not cfg.min_aspect <= aspect <= cfg.max_aspect:
        return f"aspect:{aspect:.2f}"
    if row["mean_intensity"] < cfg.min_mean_intensity:
        return f"too_dark:{row['mean_intensity']:.1f}"
    if row["mean_intensity"] > cfg.max_mean_intensity:
        return f"too_bright:{row['mean_intensity']:.1f}"
    if row["std_intensity"] < cfg.min_std_intensity:
        return f"low_contrast:{row['std_intensity']:.1f}"
    return None


def apply_quality(frame: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    frame = frame.copy()
    pending = frame.index[frame["drop_reason"].isna()]
    for idx in pending:
        frame.at[idx, "drop_reason"] = quality_reason(frame.loc[idx], cfg)
    return frame
