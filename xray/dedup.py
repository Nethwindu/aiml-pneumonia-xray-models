import numpy as np
import pandas as pd

from .config import SPLIT_KEEP_PRIORITY, PipelineConfig
from .integrity import THUMB_SIZE


class UnionFind:
    def __init__(self, size: int):
        self.parent = list(range(size))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: int, b: int) -> None:
        root_a, root_b = self.find(a), self.find(b)
        if root_a != root_b:
            self.parent[max(root_a, root_b)] = min(root_a, root_b)


def hashes_to_array(hex_hashes: pd.Series) -> np.ndarray:
    return np.array([int(h, 16) for h in hex_hashes], dtype=np.uint64)


def popcount(values: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(values)
    as_bytes = values.view(np.uint8).reshape(*values.shape, 8)
    return np.unpackbits(as_bytes, axis=-1).sum(axis=-1)


def near_pairs(hashes: np.ndarray, max_distance: int, chunk: int = 256) -> list[tuple[int, int, int]]:
    pairs = []
    for start in range(0, len(hashes), chunk):
        block = hashes[start : start + chunk]
        distances = popcount(block[:, None] ^ hashes[None, :])
        rows, cols = np.nonzero(distances <= max_distance)
        for r, c in zip(rows, cols):
            i = start + int(r)
            if i < int(c):
                pairs.append((i, int(c), int(distances[r, c])))
    return pairs


def pairwise_distance(hex_a: str, hex_b: str) -> int:
    return int(bin(int(hex_a, 16) ^ int(hex_b, 16)).count("1"))


def thumbs_to_array(thumbs: pd.Series, side: int = THUMB_SIZE) -> np.ndarray:
    return np.stack([np.frombuffer(t, dtype=np.uint8).reshape(side, side) for t in thumbs]).astype(np.float32)


def pixel_confirmed_pairs(
    pairs: list[tuple[int, int, int]], thumbs_a: np.ndarray, thumbs_b: np.ndarray, max_diff: float
) -> list[tuple[int, int, int]]:
    return [p for p in pairs if np.abs(thumbs_a[p[0]] - thumbs_b[p[1]]).mean() <= max_diff]


def pixel_confirmed(pairs: list[tuple[int, int, int]], thumbs: np.ndarray, max_diff: float) -> list[tuple[int, int, int]]:
    return pixel_confirmed_pairs(pairs, thumbs, thumbs, max_diff)


def _self_check() -> None:
    rng = np.random.default_rng(0)
    film = rng.integers(0, 255, (THUMB_SIZE, THUMB_SIZE), dtype=np.uint8)
    resaved = np.clip(film.astype(np.int16) + rng.integers(-2, 3, film.shape), 0, 255).astype(np.uint8)
    other = rng.integers(0, 255, (THUMB_SIZE, THUMB_SIZE), dtype=np.uint8)
    thumbs = thumbs_to_array(pd.Series([film.tobytes(), resaved.tobytes(), other.tobytes()]))
    candidates = [(0, 1, 2), (0, 2, 3)]
    confirmed = pixel_confirmed(candidates, thumbs, 6.0)
    assert confirmed == [(0, 1, 2)], confirmed
    print("dedup self-check passed")


def deduplicate(frame: pd.DataFrame, cfg: PipelineConfig) -> tuple[pd.DataFrame, list[tuple[str, str, int]]]:
    frame = frame.copy()
    frame["dup_group"] = pd.NA
    frame["dup_distance"] = pd.NA
    candidates = frame.index[frame["drop_reason"].isna()].to_list()
    if not candidates:
        return frame, []

    sub = frame.loc[candidates]
    uf = UnionFind(len(candidates))
    for _, positions in sub.reset_index(drop=True).groupby("sha256").groups.items():
        positions = list(positions)
        for other in positions[1:]:
            uf.union(positions[0], other)
    near = near_pairs(hashes_to_array(sub["phash"]), cfg.near_duplicate_max_distance)
    near = pixel_confirmed(near, thumbs_to_array(sub["thumb"]), cfg.near_duplicate_max_pixel_diff)
    for i, j, _ in near:
        uf.union(i, j)

    groups: dict[int, list[int]] = {}
    for position in range(len(candidates)):
        groups.setdefault(uf.find(position), []).append(position)

    pair_log = []
    for group_number, positions in enumerate(g for g in groups.values() if len(g) > 1):
        members = [candidates[p] for p in positions]
        frame.loc[members, "dup_group"] = group_number
        if frame.loc[members, "label"].nunique() > 1:
            frame.loc[members, "drop_reason"] = "label_conflict"
            continue
        keeper = min(
            members,
            key=lambda idx: (SPLIT_KEEP_PRIORITY[frame.at[idx, "split"]], frame.at[idx, "rel_path"]),
        )
        keeper_path = frame.at[keeper, "rel_path"]
        frame.at[keeper, "dup_distance"] = 0
        for idx in members:
            if idx == keeper:
                continue
            exact = frame.at[idx, "sha256"] == frame.at[keeper, "sha256"]
            distance = 0 if exact else pairwise_distance(frame.at[idx, "phash"], frame.at[keeper, "phash"])
            kind = "exact_duplicate_of" if exact else "near_duplicate_of"
            frame.at[idx, "drop_reason"] = f"{kind}:{keeper_path}"
            frame.at[idx, "dup_distance"] = distance
            pair_log.append((keeper_path, frame.at[idx, "rel_path"], distance))
    return frame, pair_log


if __name__ == "__main__":
    _self_check()
