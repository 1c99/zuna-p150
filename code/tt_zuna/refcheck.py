"""Checks of the fp32 and bf16 reference manifest beyond refmanifest.verify, which checks only the entries a manifest
lists. `problems` returns one line per problem; an empty list means every listed key is complete and of the layout."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import data, gate, samples
from ._vendor.tt_med_common import refmanifest

MANIFEST = "reference_manifest.v2.json"


def load(root) -> tuple[dict | None, list[str]]:
    """(manifest, []) or (None, [why it cannot be used])."""
    try:
        doc = json.loads((Path(root) / MANIFEST).read_text())
    except (OSError, ValueError) as e:
        return None, [f"{MANIFEST}: cannot be read ({type(e).__name__})"]
    field = _wrong_field(doc)
    if field:
        return None, [f"{MANIFEST}: not a reference manifest (field {field})"]
    return doc, []


def _wrong_field(doc) -> str | None:
    """The first field the checks and the scorers read that is missing or of another type."""
    if not isinstance(doc, dict):
        return "top level"
    if not isinstance(doc.get("host"), dict):
        return "host"
    if not isinstance(doc["host"].get("deviations"), list):  # refmanifest.verify takes a missing list as canonical
        return "host.deviations"
    if not isinstance(doc.get("entries"), list):
        return "entries"
    for i, e in enumerate(doc["entries"]):
        if not isinstance(e, dict):
            return f"entries[{i}]"
        ok = e.get("status") == "ok"
        for k in ("sample", "role", "split", "status") + (("path", "sha256") if ok else ()):
            if not isinstance(e.get(k), str):
                return f"entries[{i}].{k}"
    return None


def problems(doc: dict, root, keys, layout: str, exact: bool, positions_sha256: str | None = None) -> list[str]:
    """`keys` are window keys, `positions_sha256` that of the positions the caller's windows use (template only). With
    `exact` the manifest holds nothing but the entries of `keys`; without it, entries of other windows are ignored."""
    entries = [e for e in doc["entries"] if exact or e["sample"] in keys]
    out = refmanifest.verify({**doc, "entries": entries}, root)
    want = {(k, r, o): f"{k}.{r}.pt" for k in keys for r in refmanifest.ROLES for o in gate.OUTPUTS}
    found: dict = {}
    for e in entries:
        found.setdefault((e["sample"], e["role"], e["split"]), []).append(e)
    for key, path in want.items():
        es = found.get(key, [])
        name = " ".join(key)
        if len(es) != 1:
            out.append(f"{name}: {len(es)} entries, expected 1")
        elif es[0]["status"] != "ok":
            out.append(f"{name}: status {es[0]['status']}")
        elif es[0]["path"] != path:
            out.append(f"{name}: path {es[0]['path']}, expected {path}")
    if exact:
        out += [f"{' '.join(k)}: entry not expected" for k in found if k not in want]
    have = doc.get("layout", "idealised")
    if have != layout:
        out.append(f"layout {have}, expected {layout}")
    if layout == "template":
        if doc.get("elc_sha256") != data.ELC_SHA256:
            out.append(f"elc_sha256 {doc.get('elc_sha256')}, expected {data.ELC_SHA256}")
        if doc.get("positions_sha256") != positions_sha256:
            out.append(f"positions_sha256 {doc.get('positions_sha256')}, expected {positions_sha256}")
    return out


def check_windows(doc: dict, root, wins, layout: str, exact: bool) -> list[str]:
    """`problems` for the windows a caller uses, and every window must have the positions of the first."""
    out = problems(doc, root, [w.key for w in wins], layout, exact, data.positions_sha256(wins[0].pos))
    return out + [f"{w.key}: positions differ from {wins[0].key}" for w in wins if (w.pos != wins[0].pos).any()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tt_zuna.refcheck")
    ap.add_argument("--root", required=True)
    ap.add_argument("--subjects", type=int, nargs="+", default=list(samples.GATE_SUBJECTS))
    ap.add_argument("--exact", action="store_true")
    data.add_layout_args(ap)
    a = ap.parse_args(argv)
    doc, out = load(a.root)
    if doc is not None:
        wins = [samples.window(s, layout=a.layout, elc=a.elc) for s in a.subjects]
        out = check_windows(doc, a.root, wins, a.layout, a.exact)
    for line in out:
        print(line)
    return 1 if out else 0


if __name__ == "__main__":
    sys.exit(main())
