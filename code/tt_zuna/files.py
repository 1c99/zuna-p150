"""A write that never leaves a half file under the final name."""
from __future__ import annotations

import os
import time
from pathlib import Path

import torch

PARTIAL = ".partial"


def save_atomic(obj, path) -> None:
    """torch.save to a new file in the same folder, then rename it into place. If the write fails or the process dies,
    the temporary file (`<name>.<time>-<pid>.partial`) stays, for the reader to list and never to load."""
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{time.time_ns()}-{os.getpid()}{PARTIAL}")
    with open(tmp, "xb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def partials(folder) -> list[str]:
    return sorted(p.name for p in Path(folder).glob(f"*{PARTIAL}"))
