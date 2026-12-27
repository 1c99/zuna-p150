"""Helpers of reproduce.sh (docs/REPRODUCE.md): pinned input files, and the comparison of a re-run with the record.

  python -m tt_zuna.repro inputs --weights DIR --eegmmidb DIR [--subjects gate|dev|all] [--sizes-only]
  python -m tt_zuna.repro check-out --out DIR
  python -m tt_zuna.repro compare --out DIR [--record DIR]

Standard library only, so it runs before torch or ttnn are set up. It downloads nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
RECORD = REPO / "packaging/evidence/p150" / "wavefive-r7-9700x"  # the evidence folder of the recorded runs

# Zyphra/ZUNA1.1 at commit 10b9d6c8285ab808685f079f586bdafe3ad2c9a3: size and sha256 of the two files the runs read
# (m0/weights_sha256.log; the safetensors sha256 is also the LFS id in m0/hub_tree_10b9d6c.json).
WEIGHTS_REVISION = "10b9d6c8285ab808685f079f586bdafe3ad2c9a3"
WEIGHTS = {
    "config.json": (819, "5cbdcd12ab5e3298950836ed23e0eb1d2623ba349cab7baa9c1e08d54beb2de4"),
    "model-00001-of-00001.safetensors": (1528504816,
                                         "295fcddb42ab4623dc1346fba12176798d97ab95389c666907e32cbce23f7f33"),
}
# PhysioNet eegmmidb 1.0.0: size and sha256 of the run R04 file of each subject the scripts read, as listed in the
# dataset's SHA256SUMS.txt (sha256 of that file: 7f5d16957d8ee7bce86cc7ccba0e5994f63f33781607eb3f838392d49311a208).
EDF = {
    1: (2596896, "3d161f88e1c00632585287d2ce584c2bc0f08862438eb255ea8723e00fac693d"),
    2: (2555616, "fcd37831378c411d50c223d97ffbc00949be2271d093f1d8e56bbe7c02bd1539"),
    3: (2596896, "7d0732eea963488a53153835524e55c2b68220b0a0c7c5be99e535a9f5367e7f"),
    4: (2555616, "c9ddf0294961f0b877192a2479802b9c6c88403682a17b5ad679fd6485aa6f59"),
    102: (2555616, "a66ad16f27f36c7fd126e15d47eae464e52c906eb5777c9188f392d0db97169e"),
    103: (2596896, "a4c707cbd94c08bb37718f9c7d03c7259389e4e43e9418f3887de35acfb1125f"),
    104: (2555616, "21f1d57c977b6dd8e9d3e1a5893431cf4bf0a142c850e273cb34f7e0864dedab"),
    105: (2555616, "218e3e8ba2bc171a3c6dd5891e6cd604c8fec4f32fe2d4c274732ef880264180"),
    106: (2596896, "7d7599596aacb4635049041a26635e1e14b6b96437a3304701a2a3d7f7cc8c05"),
    107: (2596896, "7a4eb02e295694a920cc1db2b57bce8024b131dbbd1960310f4c5ac78d614371"),
    108: (2555616, "7c56ee104d1b080834992d79fcfdf9f995965f0a416a66fed454784486d97d40"),
    109: (2555616, "c267b8aa26c70924fc9cb9fc8596b351a83894490bab95325f738d68829aab3e"),
}
DEV = (1, 2, 3, 4)          # samples.DEV_SUBJECTS (a test keeps them equal)
GATE = (102, 103, 104, 105, 106, 107, 108, 109)  # samples.GATE_SUBJECTS


def edf_path(root: Path, subject: int) -> Path:
    return root / f"S{subject:03d}" / f"S{subject:03d}R04.edf"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_file(path: Path, size: int, digest: str, sizes_only: bool) -> str | None:
    """None if `path` has the pinned size (and sha256, unless sizes_only); else what is wrong."""
    if not path.is_file():
        return f"missing {path}"
    if path.stat().st_size != size:
        return f"{path}: {path.stat().st_size} bytes, expected {size}"
    if not sizes_only and sha256(path) != digest:
        return f"{path}: sha256 differs from the pin {digest}"
    return None


def check_inputs(weights: Path, eegmmidb: Path, subjects: tuple[int, ...], sizes_only: bool) -> list[str]:
    files = [(weights / name, *pin) for name, pin in WEIGHTS.items()]
    files += [(edf_path(eegmmidb, s), *EDF[s]) for s in subjects]
    problems = []
    for path, size, digest in files:
        p = check_file(path, size, digest, sizes_only)
        print(("FAIL " + p) if p else f"ok   {path} ({'size' if sizes_only else 'size and sha256'})", flush=True)
        if p:
            problems.append(p)
    return problems


STEPS = ("inputs", "m1", "refs", "device", "gate", "compare")  # reproduce.sh ORDER (a test keeps them equal)


def window_key(subject: int) -> str:
    return f"S{subject:03d}R04@30s"  # samples.Window.key (a test keeps them equal)


def out_paths() -> list[str]:
    """Every path below --out that reproduce.sh or a step writes: the logs (tee), m1_reference.py (--cache dev,
    --out), m3_refs.py (--root cache), m3_device.py (--root cache, --out) and m3_gate.py (--out)."""
    paths = ["reproduce.log", *(f"{s}.log" for s in STEPS), "m1_reference.json", "m3_device.json", "m3_gate.json",
             "dev", "cache", "cache/reference_manifest.v2.json"]
    paths += [f"dev/{window_key(s)}.fp32.pt" for s in DEV]
    paths += [f"cache/{window_key(s)}.{kind}.pt" for s in GATE for kind in ("fp32", "bf16", "device")]
    return paths


# Paths are resolved by the file system and compared by identity (os.path.samefile: device and inode), never as
# strings, so a differently cased spelling on a case-insensitive file system or a symbolic link cannot pass for
# another folder. A '..' in --out is refused before anything else: the system applies it after the link before it,
# text normalisation before. Bind mounts need root and are not covered.

def _raw_problem(out: Path | str) -> str | None:
    s = os.fspath(out)
    if not s:
        return "--out is empty"
    if ".." in s.split("/"):
        return f"--out {s} has a '..' component: give the folder without '..'"
    return None


def _resolve(path: Path | str) -> tuple[Path, Path, tuple[str, ...]]:
    """(A, realpath(A), rest) for a path without '..': A is its nearest existing ancestor, joined to the working
    folder (a dangling link counts as existing), and rest the components below A that do not exist yet."""
    a, rest = Path(os.getcwd(), path), []
    while not os.path.lexists(a):
        rest.insert(0, a.name)
        a = a.parent
    return a, Path(os.path.realpath(a)), tuple(rest)


def _same(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _same_place(a: Path, b: Path) -> bool:
    """a and b name the same place: the realpaths of their nearest existing ancestors are one folder, and the
    components below are equal."""
    _, ra, ta = _resolve(a)
    _, rb, tb = _resolve(b)
    return ta == tb and _same(ra, rb)


def _within(path: Path, folder: Path) -> bool:
    """path is folder or lies below it: identity along the realpath chain of its nearest existing ancestor."""
    _, real, _ = _resolve(path)
    return any(_same(x, folder) for x in (real, *real.parents))


def _git_env() -> dict[str, str]:
    return {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}


def _git_tree(real: Path) -> str | None:
    """The git work tree a resolved folder lies in, or None: a .git entry in it or an ancestor, or git finds one."""
    for x in (real, *real.parents):
        if os.path.lexists(x / ".git"):
            return str(x)
    try:
        r = subprocess.run(["git", "-C", str(real), "rev-parse", "--show-toplevel"], capture_output=True, text=True,
                           env=_git_env())
    except OSError:
        return None
    if r.returncode != 0:
        return None
    return r.stdout.strip() or str(real)


def out_problem(out: Path | str, root: Path = REPO) -> str | None:
    """Why a re-run must not write to `out`, or None (docs/REPRODUCE.md). Refused first: an empty value or one with a
    '..' component. Then two folders are allowed: the default `<clone>/eval/repro` (matched by identity, git-ignored,
    no link on the way, not under packaging/evidence), and a folder whose nearest existing ancestor lies in no git
    work tree. Every output path that already exists below `out` must be a regular file with one link (or, for
    cache/ and dev/, a plain folder): no symbolic link, dangling or not, and no hard link."""
    raw = _raw_problem(out)
    if raw:
        return raw
    root = Path(root)
    a, real, rest = _resolve(out)
    if os.path.islink(a) and not os.path.exists(a):
        return f"--out {out}: {a} is a dangling symbolic link"
    if not real.is_dir():
        return f"--out {out}: {a} is not a folder"
    tree = _git_tree(real)
    if tree is not None:
        default = root / "eval/repro"
        if not _same_place(out, default):
            return (f"--out {out} is inside the git work tree {tree}: use a folder outside every git clone, or leave "
                    "--out out for the default eval/repro")
        if any(os.path.islink(p) for p in (root / "eval", default)):
            return f"--out {out}: eval/ or eval/repro/ of the clone is a symbolic link"
        try:
            ignored = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", "eval/repro"], capture_output=True,
                                     env=_git_env()).returncode == 0
        except OSError:
            ignored = False
        if not ignored:
            return f"--out {out}: eval/repro is not git-ignored in {root}"
        if _within(out, root / "packaging/evidence"):
            return f"--out {out} is under packaging/evidence"
    base = real.joinpath(*rest)
    for rel in out_paths():
        p = base / rel
        if not os.path.lexists(p):
            continue
        if os.path.islink(p):
            return f"{p} is a symbolic link: a step would write through it (remove it, or use a new --out)"
        folder = rel in ("cache", "dev")
        if not (p.is_dir() if folder else p.is_file()):
            return f"{p} is not a plain {'folder' if folder else 'file'}"
        if not folder and p.stat().st_nlink != 1:
            return f"{p} has another hard link: a step would change that file too"
    return None


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


def _num(x: float | None, width: int) -> str:
    """One cell of the compare table. A row with no number (non-finite metric, inconclusive) prints n/a."""
    return f"{'n/a':>{width}s}" if x is None else f"{x:{width}.6g}"


def compare(out: Path | str, record: Path = RECORD) -> int:
    """Print the re-run against the record. 0: the gate verdict equals the recorded one; 4: it does not;
    2: nothing to compare (a file of the re-run is missing, or the re-run's files are the record's own)."""
    raw, out, record = _raw_problem(out), Path(out), Path(record)
    gate_new, gate_old = out / "m3_gate.json", record / "m3/m3_gate.json"
    man_new, man_old = out / "cache/reference_manifest.v2.json", record / "m3/reference_manifest.v2.json"
    m1_new, m1_old = out / "m1_reference.json", record / "m1/m1_reference.json"
    if raw or _within(out, record) or any(
            _same(a, b) for a, b in ((gate_new, gate_old), (man_new, man_old), (m1_new, m1_old))):
        print(f"compare: {out} resolves to the record's own files ({record}); nothing to compare")
        return 2
    if man_new.is_file():
        old = {(e["role"], e["sample"], e["split"]): e["tensor_sha256"] for e in _load(man_old)["entries"]}
        new = {(e["role"], e["sample"], e["split"]): e["tensor_sha256"] for e in _load(man_new)["entries"]}
        same = sum(1 for k, v in new.items() if old.get(k) == v)
        print(f"CPU references: {same} of {len(old)} tensors bit-identical to the record "
              f"({len(new)} in the re-run; reported, not a pass condition)")
    else:
        print(f"CPU references: no {man_new}")
    if not gate_new.is_file():
        print(f"gate: no {gate_new}")
        return 2
    g_new, g_old = _load(gate_new), _load(gate_old)
    rows_old = {r["key"]: r for r in g_old["rows"]}
    print(f"{'row':16s} {'d_device record':>16s} {'d_device re-run':>16s} {'bound re-run':>13s}  verdict re-run")
    for r in g_new["rows"]:
        o = rows_old.get(r["key"], {})
        print(f"{r['key']:16s} {_num(o.get('d_device'), 16)} {_num(r['d_device'], 16)} {_num(r['bound'], 13)}  "
              f"{r['verdict']}")
    print("recon NMSE of the dropped channels (mean), record:", json.dumps(g_old["recon_mean"]))
    print("recon NMSE of the dropped channels (mean), re-run:", json.dumps(g_new["recon_mean"]))
    if g_new.get("manifest_problems"):
        print("manifest problems in the re-run:", g_new["manifest_problems"])
    print(f"VERDICT re-run {g_new['verdict']} | record {g_old['verdict']} (commit {g_old['commit']})")
    if m1_new.is_file():
        a, b = _load(m1_old), _load(m1_new)
        for k in ("mean_nmse_zuna_dropped", "mean_nmse_spline_dropped"):
            print(f"M1 {k}: record {a[k]:.4f} | re-run {b[k]:.4f}")
    return 0 if g_new["verdict"] == g_old["verdict"] else 4


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tt_zuna.repro")
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("inputs", help="check the weight and EEG files against their pins")
    i.add_argument("--weights", type=Path, required=True, help="folder with config.json and the safetensors file")
    i.add_argument("--eegmmidb", type=Path, required=True, help="folder with S001/S001R04.edf ...")
    i.add_argument("--subjects", choices=("gate", "dev", "all"), default="gate")
    i.add_argument("--sizes-only", action="store_true", help="check sizes, read no file (for --dry-run)")
    o = sub.add_parser("check-out", help="refuse an output folder from which a re-run could overwrite a record")
    o.add_argument("--out", required=True, help="as typed: no normalisation before the checks")
    c = sub.add_parser("compare", help="print a re-run next to the recorded evidence")
    c.add_argument("--out", required=True)
    c.add_argument("--record", type=Path, default=RECORD)
    a = ap.parse_args(argv)
    if a.cmd == "inputs":
        subjects = {"gate": GATE, "dev": DEV, "all": DEV + GATE}[a.subjects]
        problems = check_inputs(a.weights, a.eegmmidb, subjects, a.sizes_only)
        print(f"inputs: {len(problems)} problem(s)")
        return 1 if problems else 0
    if a.cmd == "check-out":
        problem = out_problem(a.out)
        print(problem or f"out: ok, {a.out}")
        return 1 if problem else 0
    return compare(a.out, a.record)


if __name__ == "__main__":
    sys.exit(main())
