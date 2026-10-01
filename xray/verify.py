from pathlib import Path

import numpy as np
import pandas as pd

from .config import TEST_FOLD, VIEWS, PipelineConfig
from .dedup import hashes_to_array, pixel_confirmed_pairs, popcount, thumbs_to_array


def _check(name: str, passed: bool, detail: str) -> dict:
    return {"check": name, "passed": bool(passed), "detail": detail}


def verify_manifest(frame: pd.DataFrame, discovered: int, cfg: PipelineConfig) -> list[dict]:
    results = []
    kept = frame[frame["drop_reason"].isna()]
    dropped = frame[frame["drop_reason"].notna()]
    results.append(
        _check("all_files_accounted", len(kept) + len(dropped) == discovered == len(frame),
               f"kept {len(kept)} + dropped {len(dropped)} vs discovered {discovered}")
    )

    test = kept[kept["fold"] == TEST_FOLD]
    pool = kept[kept["fold"] >= 0]
    results.append(_check("every_kept_row_has_fold", kept["fold"].notna().all() and len(test) + len(pool) == len(kept),
                          f"test {len(test)}, pool {len(pool)}"))

    shared_sha = set(test["sha256"]) & set(pool["sha256"])
    results.append(_check("no_exact_duplicate_test_pool", not shared_sha, f"{len(shared_sha)} shared hashes"))

    if len(test) and len(pool):
        distances = popcount(hashes_to_array(test["phash"])[:, None] ^ hashes_to_array(pool["phash"])[None, :])
        rows, cols = np.nonzero(distances <= cfg.near_duplicate_max_distance)
        test_thumbs, pool_thumbs = thumbs_to_array(test["thumb"]), thumbs_to_array(pool["thumb"])
        candidates = [(int(r), int(c), 0) for r, c in zip(rows, cols)]
        close = len(pixel_confirmed_pairs(candidates, test_thumbs, pool_thumbs, cfg.near_duplicate_max_pixel_diff))
        detail = f"{close} pixel-confirmed of {len(candidates)} hash-close pairs"
    else:
        close, detail = 0, "no test or pool rows"
    results.append(_check("no_near_duplicate_test_pool", close == 0, detail))

    folds_per_group = pool.groupby("group_id")["fold"].nunique()
    leaking = int((folds_per_group > 1).sum())
    results.append(_check("groups_confined_to_one_fold", leaking == 0, f"{leaking} groups span folds"))

    pool_fraction = pool["label_int"].mean() if len(pool) else 0.0
    fold_fractions = pool.groupby("fold")["label_int"].mean()
    worst = float((fold_fractions - pool_fraction).abs().max()) if len(fold_fractions) else 0.0
    results.append(_check("fold_class_balance", worst <= cfg.fold_ratio_tolerance,
                          f"worst fold deviates {worst:.4f} from pool {pool_fraction:.4f}"))
    results.append(_check("expected_fold_count", pool["fold"].nunique() == cfg.n_folds,
                          f"{pool['fold'].nunique()} folds present"))
    return results


def verify_stores(out_dir: Path, n_kept: int, cfg: PipelineConfig) -> list[dict]:
    results = []
    for view in VIEWS:
        store = np.load(out_dir / f"images_{view}.npy", mmap_mode="r")
        shape_ok = store.shape == (n_kept, cfg.image_size, cfg.image_size) and store.dtype == np.uint8
        results.append(_check(f"store_{view}_shape", shape_ok, f"{store.shape} {store.dtype}"))
        constant = int(sum(int(store[i].min() == store[i].max()) for i in range(len(store))))
        results.append(_check(f"store_{view}_no_constant_images", constant == 0, f"{constant} constant images"))
    return results
