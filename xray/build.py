import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import paths, qa
from .config import TEST_FOLD, VIEWS, PipelineConfig
from .dedup import deduplicate
from .discover import discover, stratified_limit
from .features import extract, feature_filename
from .geometry import process_image
from .integrity import inspect_file
from .quality import apply_quality
from .splits import assign_folds, fold_summary
from .variants import make_variant
from .verify import verify_manifest, verify_stores

PRECOMPUTED_FAMILIES = ("hog", "texture")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m xray.build")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--no-features", action="store_true")
    parser.add_argument("--no-qa", action="store_true")
    return parser.parse_args(argv)


def log(message: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def run_parallel(fn, items: list, workers: int, label: str) -> list:
    results = []
    step = max(1, len(items) // 10)
    if workers <= 1:
        iterator = map(fn, items)
        for i, result in enumerate(iterator, 1):
            results.append(result)
            if i % step == 0 or i == len(items):
                log(f"{label}: {i}/{len(items)}")
        return results
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, result in enumerate(pool.map(fn, items, chunksize=16), 1):
            results.append(result)
            if i % step == 0 or i == len(items):
                log(f"{label}: {i}/{len(items)}")
    return results


def inspect_all(frame: pd.DataFrame, raw_root: Path, cfg: PipelineConfig, workers: int) -> pd.DataFrame:
    items = [(str(raw_root / rel), cfg) for rel in frame["rel_path"]]
    inspected = pd.DataFrame(run_parallel(inspect_file, items, workers, "inspect"))
    return pd.concat([frame.reset_index(drop=True), inspected], axis=1)


def plan(frame: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, list]:
    frame = frame.copy()
    frame["drop_reason"] = None
    frame = apply_quality(frame, cfg)
    if cfg.discard_supplied_val:
        pending_val = frame["drop_reason"].isna() & (frame["split"] == "val")
        frame.loc[pending_val, "drop_reason"] = "supplied_val_discarded"
    frame, pairs = deduplicate(frame, cfg)
    frame = assign_folds(frame, cfg)
    return frame, pairs


def summarise(frame: pd.DataFrame) -> dict:
    kept = frame[frame["drop_reason"].isna()]
    reasons = frame["drop_reason"].dropna().str.split(":").str[0].value_counts().to_dict()
    kept_counts = kept.groupby(["split", "label"]).size()
    return {
        "discovered": int(len(frame)),
        "kept": int(len(kept)),
        "dropped": int(frame["drop_reason"].notna().sum()),
        "drop_reasons": {k: int(v) for k, v in reasons.items()},
        "dropped_by_split": {k: int(v) for k, v in frame[frame["drop_reason"].notna()]["split"].value_counts().items()},
        "kept_by_split_label": {f"{s}/{l}": int(v) for (s, l), v in kept_counts.items()},
        "pool_groups": int(kept[kept["fold"] >= 0]["group_id"].nunique()),
        "folds": fold_summary(frame).reset_index().to_dict(orient="records"),
    }


def print_summary(summary: dict) -> None:
    log(f"discovered {summary['discovered']}, kept {summary['kept']}, dropped {summary['dropped']}")
    for reason, count in sorted(summary["drop_reasons"].items(), key=lambda kv: -kv[1]):
        log(f"  drop {reason}: {count}")
    for key, count in summary["kept_by_split_label"].items():
        log(f"  kept {key}: {count}")
    for row in summary["folds"]:
        log(f"  fold {row['fold']}: {row['total']} images, pneumonia {row['pneumonia_fraction']}, groups {row['groups']}")


def materialise(frame: pd.DataFrame, raw_root: Path, cfg: PipelineConfig, workers: int) -> tuple[pd.DataFrame, dict]:
    frame = frame.copy()
    kept_index = frame.index[frame["drop_reason"].isna()]
    kept_index = frame.loc[kept_index].sort_values("rel_path").index
    frame["store_index"] = pd.array([pd.NA] * len(frame), dtype="Int64")
    frame.loc[kept_index, "store_index"] = np.arange(len(kept_index))
    for column in ("lung_x0", "lung_y0", "lung_x1", "lung_y1"):
        frame[column] = np.nan
    frame["lung_fallback"] = pd.array([pd.NA] * len(frame), dtype="boolean")

    size = cfg.image_size
    stores = {view: np.zeros((len(kept_index), size, size), dtype=np.uint8) for view in VIEWS}
    items = [(str(raw_root / frame.at[idx, "rel_path"]), cfg) for idx in kept_index]
    for position, (idx, result) in enumerate(zip(kept_index, run_parallel(process_image, items, workers, "transform"))):
        for view in VIEWS:
            stores[view][position] = result[view]
        x0, y0, x1, y1 = result["lung_box"]
        frame.loc[idx, ["lung_x0", "lung_y0", "lung_x1", "lung_y1"]] = [x0, y0, x1, y1]
        frame.at[idx, "lung_fallback"] = result["lung_fallback"]
    return frame, stores


def _extract_chunk(args: tuple) -> tuple[np.ndarray, list[str]]:
    family, images, cfg = args
    return extract(family, images, cfg)


def build_features(stores: dict, feature_dir: Path, cfg: PipelineConfig, workers: int) -> list[str]:
    feature_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for view, store in stores.items():
        for clahe in (False, True):
            images = make_variant(store, cfg, clahe=clahe)
            chunks = np.array_split(images, max(1, workers * 4))
            for family in PRECOMPUTED_FAMILIES:
                items = [(family, chunk, cfg) for chunk in chunks if len(chunk)]
                parts = run_parallel(_extract_chunk, items, workers, f"features {family}/{view}/clahe={clahe}")
                matrix = np.concatenate([p[0] for p in parts]).astype(np.float32)
                name = feature_filename(family, view, clahe)
                np.save(feature_dir / name, matrix)
                names_path = feature_dir / f"{family}.names.json"
                if not names_path.exists():
                    names_path.write_text(json.dumps(parts[0][1]))
                written.append(name)
    return written


def library_versions() -> dict:
    versions = {"python": platform.python_version()}
    for module in ("numpy", "pandas", "cv2", "sklearn", "PIL", "skimage", "matplotlib"):
        try:
            versions[module] = __import__(module).__version__
        except ImportError:
            versions[module] = None
    return versions


def git_commit() -> str | None:
    head = paths.repo_root() / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref: "):
            return (head.parent / ref[5:]).read_text().strip()
        return ref
    except OSError:
        return None


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = PipelineConfig()
    if args.limit:
        cfg = replace(cfg, fold_ratio_tolerance=0.15)
    started = time.time()

    raw_root = paths.raw_root()
    log(f"raw root: {raw_root}")
    out_dir = args.out or paths.build_output_root(args.version)
    partial_dir = out_dir.with_name(out_dir.name + ".partial")
    if not args.dry_run:
        for existing in (out_dir, partial_dir):
            if existing.exists():
                log(f"refusing to write: {existing} already exists. Choose a new --version or remove it by hand.")
                return 2

    frame = discover(raw_root)
    discovered = len(frame)
    if args.limit:
        frame = stratified_limit(frame, args.limit, cfg.seed)
        discovered = len(frame)
        log(f"limited to {discovered} images for a smoke build")
    log(f"discovered {discovered} images")

    frame = inspect_all(frame, raw_root, cfg, args.workers)
    frame, pairs = plan(frame, cfg)
    summary = summarise(frame)
    print_summary(summary)
    manifest_checks = verify_manifest(frame, discovered, cfg)
    for check in manifest_checks:
        log(f"  {'PASS' if check['passed'] else 'FAIL'} {check['check']}: {check['detail']}")

    if args.dry_run:
        log("dry run: nothing written")
        return 0 if all(c["passed"] for c in manifest_checks) else 1

    partial_dir.mkdir(parents=True)
    frame, stores = materialise(frame, raw_root, cfg, args.workers)
    for view, store in stores.items():
        np.save(partial_dir / f"images_{view}.npy", store)

    features_written = [] if args.no_features else build_features(stores, partial_dir / "features", cfg, args.workers)
    if not args.no_qa:
        log("writing QA sheets")
        qa.write_all(frame, pairs, raw_root, partial_dir / "qa", stores, cfg)

    kept_count = int(frame["drop_reason"].isna().sum())
    del stores
    store_checks = verify_stores(partial_dir, kept_count, cfg)
    checks = manifest_checks + store_checks
    passed = all(c["passed"] for c in checks)

    kept = frame[frame["drop_reason"].isna()]
    summary["lung_fallback_rate"] = float(kept["lung_fallback"].astype(float).mean())
    frame.drop(columns=["thumb"]).to_csv(partial_dir / paths.MANIFEST_NAME, index=False)
    provenance = {
        "version": out_dir.name,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_seconds": round(time.time() - started, 1),
        "command": " ".join(sys.argv),
        "smoke_limit": args.limit,
        "git_commit": git_commit(),
        "raw_root": str(raw_root),
        "config": cfg.to_dict(),
        "libraries": library_versions(),
        "summary": summary,
        "features": features_written,
        "test_fold_value": TEST_FOLD,
        "verification": checks,
        "verification_passed": passed,
    }
    (partial_dir / paths.PROVENANCE_NAME).write_text(json.dumps(provenance, indent=2, default=str))

    for check in store_checks:
        log(f"  {'PASS' if check['passed'] else 'FAIL'} {check['check']}: {check['detail']}")
    if not passed:
        log(f"verification FAILED; output left at {partial_dir} for inspection")
        return 1
    partial_dir.rename(out_dir)
    log(f"done: {out_dir} (lung fallback rate {summary['lung_fallback_rate']:.3f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
