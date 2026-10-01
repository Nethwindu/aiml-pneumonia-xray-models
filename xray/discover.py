import re
from pathlib import Path

import pandas as pd

from .config import CLASSES, LABEL_TO_INT, SPLITS

PATIENT_RE = re.compile(r"person(\d+)", re.IGNORECASE)
NORMAL_STUDY_RE = re.compile(r"^(NORMAL2-)?IM-(\d+)", re.IGNORECASE)
SUBTYPE_RE = re.compile(r"(bacteria|virus)", re.IGNORECASE)
IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png"}


def parse_group_id(name: str, label: str) -> str:
    if label == "PNEUMONIA":
        match = PATIENT_RE.search(name)
        if match:
            return f"person{int(match.group(1))}"
    else:
        match = NORMAL_STUDY_RE.match(name)
        if match:
            prefix = "normal2" if match.group(1) else "normal"
            return f"{prefix}-{int(match.group(2))}"
    return f"file:{name}"


def parse_subtype(name: str, label: str) -> str | None:
    if label != "PNEUMONIA":
        return None
    match = SUBTYPE_RE.search(name)
    return match.group(1).lower() if match else None


def discover(raw_root: Path) -> pd.DataFrame:
    rows = []
    for split in SPLITS:
        for label in CLASSES:
            folder = raw_root / split / label
            if not folder.is_dir():
                continue
            for path in sorted(folder.iterdir()):
                if path.suffix.lower() not in IMAGE_SUFFIXES:
                    continue
                rows.append(
                    {
                        "rel_path": path.relative_to(raw_root).as_posix(),
                        "split": split,
                        "label": label,
                        "label_int": LABEL_TO_INT[label],
                        "subtype": parse_subtype(path.name, label),
                        "group_id": parse_group_id(path.name, label),
                    }
                )
    return pd.DataFrame(rows)


def stratified_limit(frame: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    fraction = min(1.0, limit / len(frame))
    parts = [
        part.sample(n=max(1, round(len(part) * fraction)), random_state=seed)
        for _, part in frame.groupby(["split", "label"])
    ]
    return pd.concat(parts).sort_values("rel_path").reset_index(drop=True)
