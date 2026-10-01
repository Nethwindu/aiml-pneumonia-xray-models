from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from .config import PipelineConfig
from .integrity import load_grey

MAX_TILES = 24


def _grid(n: int, columns: int) -> tuple[plt.Figure, np.ndarray]:
    rows = max(1, int(np.ceil(n / columns)))
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 2.4, rows * 2.6), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    return fig, axes.ravel()


def _save(fig: plt.Figure, path: Path, title: str) -> None:
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def near_duplicate_sheet(pairs: list[tuple[str, str, int]], raw_root: Path, out: Path) -> None:
    near = sorted((p for p in pairs if p[2] > 0), key=lambda p: -p[2])[: MAX_TILES // 2]
    if not near:
        return
    fig, axes = _grid(len(near) * 2, 4)
    for i, (keeper, dropped, distance) in enumerate(near):
        for j, (rel, role) in enumerate(((keeper, "kept"), (dropped, f"dropped d={distance}"))):
            ax = axes[i * 2 + j]
            ax.imshow(load_grey(raw_root / rel), cmap="gray")
            ax.set_title(f"{role}\n{Path(rel).name}", fontsize=6)
    _save(fig, out, "Near-duplicate pairs, largest distance first. Different patients paired = threshold too loose")


def rejects_sheet(frame: pd.DataFrame, raw_root: Path, out: Path) -> None:
    mask = frame["drop_reason"].fillna("").str.match(r"^(too_small|aspect|too_dark|too_bright|low_contrast)")
    rejects = frame[mask].head(MAX_TILES)
    if rejects.empty:
        return
    fig, axes = _grid(len(rejects), 6)
    for ax, (_, row) in zip(axes, rejects.iterrows()):
        ax.imshow(load_grey(raw_root / row["rel_path"]), cmap="gray")
        ax.set_title(f"{row['drop_reason']}\n{Path(row['rel_path']).name}", fontsize=6)
    _save(fig, out, "Quality rejects")


def lung_sheet(frame: pd.DataFrame, raw_root: Path, out: Path, cfg: PipelineConfig, fallback: bool) -> None:
    kept = frame[frame["drop_reason"].isna() & (frame["lung_fallback"] == fallback)]
    sample = kept.sample(min(len(kept), MAX_TILES), random_state=cfg.seed) if len(kept) else kept
    if sample.empty:
        return
    fig, axes = _grid(len(sample), 6)
    for ax, (_, row) in zip(axes, sample.iterrows()):
        ax.imshow(load_grey(raw_root / row["rel_path"]), cmap="gray")
        x0, y0, x1, y1 = (int(row[k]) for k in ("lung_x0", "lung_y0", "lung_x1", "lung_y1"))
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="lime", linewidth=1.2))
        ax.set_title(Path(row["rel_path"]).name, fontsize=6)
    label = "fallback centre crops" if fallback else "detected lung boxes"
    _save(fig, out, f"Lung crop: {label}")


def views_sheet(stores: dict[str, np.ndarray], out: Path, cfg: PipelineConfig) -> None:
    n = next(iter(stores.values())).shape[0]
    picks = np.random.default_rng(cfg.seed).choice(n, size=min(n, 6), replace=False)
    fig, axes = _grid(len(picks) * len(stores), len(stores))
    for i, index in enumerate(picks):
        for j, (view, store) in enumerate(stores.items()):
            ax = axes[i * len(stores) + j]
            ax.imshow(store[index], cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{view} #{index}", fontsize=6)
    _save(fig, out, "Stored views side by side")


def write_all(frame: pd.DataFrame, pairs: list, raw_root: Path, qa_dir: Path, stores: dict, cfg: PipelineConfig) -> None:
    qa_dir.mkdir(parents=True, exist_ok=True)
    near_duplicate_sheet(pairs, raw_root, qa_dir / "near_duplicates.png")
    rejects_sheet(frame, raw_root, qa_dir / "quality_rejects.png")
    lung_sheet(frame, raw_root, qa_dir / "lung_boxes.png", cfg, fallback=False)
    lung_sheet(frame, raw_root, qa_dir / "lung_fallbacks.png", cfg, fallback=True)
    views_sheet(stores, qa_dir / "views.png", cfg)
