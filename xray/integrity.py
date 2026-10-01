import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import PipelineConfig


def load_grey(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return np.asarray(img.convert("L"), dtype=np.uint8)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


THUMB_SIZE = 32


def thumbnail(grey: np.ndarray) -> bytes:
    return cv2.resize(grey, (THUMB_SIZE, THUMB_SIZE), interpolation=cv2.INTER_AREA).tobytes()


def phash(grey: np.ndarray, hash_size: int, highfreq_factor: int) -> int:
    side = hash_size * highfreq_factor
    small = cv2.resize(grey, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:hash_size, :hash_size]
    bits = (low > np.median(low)).flatten()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def inspect_file(args: tuple[str, PipelineConfig]) -> dict:
    path_str, cfg = args
    path = Path(path_str)
    result = {
        "readable": False,
        "sha256": None,
        "phash": None,
        "width": None,
        "height": None,
        "mode": None,
        "mean_intensity": None,
        "std_intensity": None,
        "thumb": None,
    }
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            result["mode"] = img.mode
        grey = load_grey(path)
    except (UnidentifiedImageError, OSError, ValueError):
        return result
    result.update(
        readable=True,
        sha256=sha256_of(path),
        phash=f"{phash(grey, cfg.phash_size, cfg.phash_highfreq_factor):016x}",
        width=int(grey.shape[1]),
        height=int(grey.shape[0]),
        mean_intensity=float(grey.mean()),
        std_intensity=float(grey.std()),
        thumb=thumbnail(grey),
    )
    return result
