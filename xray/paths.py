import os
import tempfile
from pathlib import Path

RAW_ENV = "XRAY_RAW_ROOT"
PROCESSED_ENV = "XRAY_PROCESSED_ROOT"
KAGGLE_INPUT = Path("/kaggle/input")
KAGGLE_WORKING = Path("/kaggle/working")
MANIFEST_NAME = "manifest.csv"
PROVENANCE_NAME = "provenance.json"


def on_kaggle() -> bool:
    return KAGGLE_INPUT.is_dir()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def writable_root() -> Path:
    return KAGGLE_WORKING if on_kaggle() else repo_root()


def looks_like_raw(path: Path) -> bool:
    return all(
        (path / split / label).is_dir()
        for split in ("train", "test")
        for label in ("NORMAL", "PNEUMONIA")
    )


def looks_like_processed(path: Path) -> bool:
    return (path / MANIFEST_NAME).is_file() and (path / PROVENANCE_NAME).is_file()


def _search_kaggle(predicate, max_depth: int = 5) -> list[Path]:
    found = []
    frontier = [KAGGLE_INPUT]
    for _ in range(max_depth):
        next_frontier = []
        for directory in frontier:
            try:
                children = [c for c in directory.iterdir() if c.is_dir()]
            except OSError:
                continue
            for child in children:
                if "__MACOSX" in child.parts:
                    continue
                if predicate(child):
                    found.append(child)
                else:
                    next_frontier.append(child)
        frontier = next_frontier
    return sorted(found, key=lambda p: (len(p.parts), str(p)))


def raw_root() -> Path:
    override = os.environ.get(RAW_ENV)
    if override:
        path = Path(override)
        if not looks_like_raw(path):
            raise FileNotFoundError(f"{RAW_ENV}={path} does not contain train/ and test/ class folders")
        return path
    local = repo_root() / "data" / "raw"
    if looks_like_raw(local):
        return local
    if on_kaggle():
        candidates = _search_kaggle(looks_like_raw)
        if candidates:
            return candidates[0]
    raise FileNotFoundError(f"raw dataset not found; place it at {local} or set {RAW_ENV}")


def processed_root(version: str = "v1") -> Path:
    override = os.environ.get(PROCESSED_ENV)
    if override:
        path = Path(override)
        if not looks_like_processed(path):
            raise FileNotFoundError(f"{PROCESSED_ENV}={path} is not a processed build")
        return path
    local = writable_root() / "data" / "processed" / version
    if looks_like_processed(local):
        return local
    if on_kaggle():
        candidates = _search_kaggle(looks_like_processed)
        preferred = [c for c in candidates if version in c.name or version in str(c)]
        if preferred or candidates:
            return (preferred or candidates)[0]
    raise FileNotFoundError(f"processed build {version!r} not found; set {PROCESSED_ENV}")


def build_output_root(version: str) -> Path:
    return writable_root() / "data" / "processed" / version


def cache_root() -> Path:
    base = Path(tempfile.gettempdir()) if on_kaggle() else repo_root()
    path = base / "data" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def results_root() -> Path:
    path = writable_root() / "results"
    path.mkdir(parents=True, exist_ok=True)
    return path
