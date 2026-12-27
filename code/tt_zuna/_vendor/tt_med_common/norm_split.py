"""Row split of the fused InstanceNorm (no ttnn import, so the host suite tests it).

Each 32-channel tile column of the [1, 1, R, C] input is cut into K parts of contiguous tile rows, one core per
part. The root core merges the parts' statistics with weights w_k = part_rows[k] / R.
"""
from typing import List, Optional, Tuple

# The root's writer passes 2 * K peer coordinates plus 10 fixed runtime args (tt-metal allows 341 per kernel).
MAX_PARTS = 128


def split_rows(rt: int, ct: int, ncores: int, max_parts: Optional[int] = None) -> List[Tuple[int, int]]:
    """Tile-row ranges (r0, n) of the K parts each column is cut into; K = min(ncores // ct, rt, max_parts)."""
    k = max(1, min(ncores // ct, rt, max_parts or MAX_PARTS))
    base, extra = divmod(rt, k)
    parts, r0 = [], 0
    for i in range(k):
        n = base + (1 if i < extra else 0)
        parts.append((r0, n))
        r0 += n
    return parts


def part_rows(parts: List[Tuple[int, int]], rt: int, rows: int) -> List[int]:
    """Valid rows per part: whole tiles, except the part holding tile row rt - 1, which has rows - 32 * (rt - 1)."""
    return [32 * n if r0 + n < rt else 32 * (n - 1) + rows - 32 * (rt - 1) for r0, n in parts]
