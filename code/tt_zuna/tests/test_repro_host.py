"""Host tests of reproduce.sh and tt_zuna.repro: the pins equal the recorded evidence, the comparison with the record,
the dry run (which reads no large file and writes nothing), and the guards that keep a re-run off the record."""

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tt_zuna import repro, samples

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "reproduce.sh"


def _record_state() -> list[tuple[str, int, int, str]]:
    return sorted((p.relative_to(repro.RECORD).as_posix(), p.stat().st_size, p.stat().st_mtime_ns,
                   hashlib.sha256(p.read_bytes()).hexdigest()) for p in repro.RECORD.rglob("*") if p.is_file())


@pytest.fixture(autouse=True)
def _record_unchanged():
    """Every test, each refused case included, leaves the committed record's bytes and times as they were."""
    before = _record_state()
    yield
    assert _record_state() == before


def test_pins_equal_the_record():
    log = (repro.RECORD / "m0/weights_sha256.log").read_text()
    for name, (size, digest) in repro.WEIGHTS.items():
        assert re.search(rf"^{digest}  {re.escape(name)}$", log, re.M), name
        assert re.search(rf"^{size}  .*  {re.escape(name)}$", log, re.M), name
    tree = json.loads((repro.RECORD / "m0/hub_tree_10b9d6c.json").read_text())
    lfs = {e["path"]: e["lfs"]["oid"] for e in tree if "lfs" in e}
    assert lfs["model-00001-of-00001.safetensors"] == repro.WEIGHTS["model-00001-of-00001.safetensors"][1]
    assert repro.WEIGHTS_REVISION.startswith("10b9d6c")
    assert repro.DEV == samples.DEV_SUBJECTS and repro.GATE == samples.GATE_SUBJECTS
    assert set(repro.EDF) == set(samples.DEV_SUBJECTS) | set(samples.GATE_SUBJECTS)
    assert all(re.fullmatch("[0-9a-f]{64}", d) and size > 0 for size, d in repro.EDF.values())


def test_check_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(repro, "WEIGHTS", {"config.json": (3, hashlib.sha256(b"abc").hexdigest())})
    monkeypatch.setattr(repro, "EDF", {102: (2, hashlib.sha256(b"xy").hexdigest())})
    (tmp_path / "config.json").write_bytes(b"abc")
    repro.edf_path(tmp_path, 102).parent.mkdir()
    repro.edf_path(tmp_path, 102).write_bytes(b"xz")
    assert repro.check_inputs(tmp_path, tmp_path, (102,), sizes_only=True) == []
    assert len(repro.check_inputs(tmp_path, tmp_path, (102,), sizes_only=False)) == 1
    repro.edf_path(tmp_path, 102).write_bytes(b"x")
    assert len(repro.check_inputs(tmp_path, tmp_path, (102,), sizes_only=True)) == 1


def test_compare_with_the_record(tmp_path, capsys):
    out = tmp_path / "out"
    assert repro.compare(out) == 2
    (out / "cache").mkdir(parents=True)
    shutil.copy(repro.RECORD / "m3/reference_manifest.v2.json", out / "cache")
    shutil.copy(repro.RECORD / "m3/m3_gate.json", out)
    assert repro.compare(out) == 0
    text = capsys.readouterr().out
    assert "64 of 64 tensors bit-identical" in text and "VERDICT re-run PASS | record PASS" in text
    g = json.loads((out / "m3_gate.json").read_text())
    g["verdict"] = "FAIL"
    (out / "m3_gate.json").write_text(json.dumps(g))
    assert repro.compare(out) == 4


def test_compare_reports_a_row_without_numbers(tmp_path, capsys):
    """A non-finite device metric gives a FAIL row with no distance (gates_v2): the table must print, not raise."""
    out = tmp_path / "out"
    out.mkdir()
    g = json.loads((repro.RECORD / "m3/m3_gate.json").read_text())
    g["rows"][0].update(d_device=None, bound=None, verdict="FAIL")
    g["verdict"] = "FAIL"
    (out / "m3_gate.json").write_text(json.dumps(g))
    assert repro.compare(out) == 4
    text = capsys.readouterr().out
    assert "n/a" in text and "VERDICT re-run FAIL | record PASS" in text


def test_compare_refuses_the_record_itself(tmp_path, capsys):
    """The re-run's files must not be the record's own: the same folder, a link to it, or a folder inside it."""
    assert repro.compare(repro.RECORD / "m3") == 2
    assert repro.compare(repro.RECORD) == 2
    assert repro.compare(repro.RECORD / "m1") == 2
    (tmp_path / "link").symlink_to(repro.RECORD / "m3", target_is_directory=True)
    assert repro.compare(tmp_path / "link") == 2
    record = tmp_path / "record"
    shutil.copytree(repro.RECORD / "m3", record / "m3")
    assert repro.compare(record / "m3", record=record) == 2
    assert repro.compare(f"{tmp_path / 'link'}/../m1") == 2  # a '..' after the link
    assert capsys.readouterr().out.count("resolves to the record's own files") == 6
    # resolved by the file system: the '..' applies after the link, so the path lies in the record
    assert repro._within(f"{tmp_path / 'link'}/../m1", repro.RECORD)


_GIT = shutil.which("git") is not None and (REPO / ".git").exists()


def _outside_git(path: Path) -> None:
    if repro._git_tree(Path(os.path.realpath(path))) is not None:
        pytest.skip(f"{path} lies in a git work tree")


@pytest.mark.skipif(not _GIT, reason="needs git and a git clone")
def test_out_problem(tmp_path):
    """Allowed: the default eval/repro, and a folder in no git work tree. Everything else in a clone is refused."""
    _outside_git(tmp_path)
    assert repro.out_problem(tmp_path / "out") is None
    assert repro.out_problem(REPO / "eval/repro") is None
    for bad in (repro.RECORD / "m3", repro.RECORD / "m1", repro.RECORD / "new", REPO, REPO / "docs", REPO / "code",
                REPO / "eval", REPO / "eval/other", REPO / "code/tt_zuna/not_there"):
        assert "inside the git work tree" in (repro.out_problem(bad) or ""), bad
    (tmp_path / "link").symlink_to(repro.RECORD, target_is_directory=True)
    assert "inside the git work tree" in (repro.out_problem(tmp_path / "link" / "m3") or "")
    assert repro.out_problem("") == "--out is empty"
    assert "'..'" in (repro.out_problem(f"{REPO}/eval/x/../repro") or "")


def test_dotdot_after_a_link_is_refused(tmp_path):
    """tmp/L links to the record's m3: L/../m1 is the record's m1 for the system, whatever the text says."""
    link = tmp_path / "L"
    link.symlink_to(repro.RECORD / "m3", target_is_directory=True)
    for bad in (f"{link}/../m1", f"{link}/../m3", f"{link}/..", "../m1"):
        assert "has a '..' component" in (repro.out_problem(bad) or ""), bad
    assert "inside the git work tree" in (repro.out_problem(link / "x") or "")


@pytest.mark.skipif(shutil.which("bash") is None or not _GIT, reason="needs bash, git and a git clone")
def test_dotdot_and_relative_out_from_a_shell_inside_the_link(tmp_path):
    w, e = _fake_inputs(tmp_path)
    link = tmp_path / "L"
    link.symlink_to(repro.RECORD / "m3", target_is_directory=True)
    env = {k: v for k, v in os.environ.items() if k not in ("ZUNA_WEIGHTS", "ZUNA_EEGMMIDB")}
    env.update(PYTHON=sys.executable, PWD=str(link))
    for out, why in (("../m1", "has a '..' component"), ("../m3", "has a '..' component"),
                     ("x", "inside the git work tree"), ("", "--out is empty")):
        for dry in (["--dry-run"], []):
            r = subprocess.run(["bash", str(SCRIPT), *dry, "--steps", "inputs,m1", "--weights", str(w), "--eegmmidb",
                                str(e), "--out", out], capture_output=True, text=True, env=env, cwd=link)
            assert r.returncode == 1 and "STOP: " in r.stdout and why in r.stdout, (out, dry, r.stdout + r.stderr)
    assert not (repro.RECORD / "m3/x").exists()


def test_symlink_and_dangling_symlink_into_the_record(tmp_path):
    _outside_git(tmp_path)
    (tmp_path / "s").symlink_to(repro.RECORD, target_is_directory=True)
    (tmp_path / "d").symlink_to(repro.RECORD / "no_such_folder", target_is_directory=True)
    for bad in (tmp_path / "s", tmp_path / "s/m3", tmp_path / "s/new"):
        assert "inside the git work tree" in (repro.out_problem(bad) or ""), bad
    for bad in (tmp_path / "d", tmp_path / "d/x"):
        assert "dangling symbolic link" in (repro.out_problem(bad) or ""), bad
    (tmp_path / "f").write_text("")
    assert "is not a folder" in (repro.out_problem(tmp_path / "f") or "")


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_out_in_another_clone_is_refused(tmp_path):
    _outside_git(tmp_path)
    other = tmp_path / "other"
    (other / "packaging/evidence/p150/x/m3").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(other)], check=True)
    for bad in (other / "packaging/evidence/p150/x/m3", other / "packaging/evidence/p150/x/m1", other / "eval/repro"):
        assert "inside the git work tree" in (repro.out_problem(bad) or ""), bad


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_default_out_must_be_ignored_and_not_a_link(tmp_path):
    _outside_git(tmp_path)
    clone, bare = tmp_path / "clone", tmp_path / "unignored"
    for c in (clone, bare):
        (c / "packaging/evidence").mkdir(parents=True)
        subprocess.run(["git", "init", "-q", str(c)], check=True)
    (clone / ".gitignore").write_text("eval/\n")
    assert repro.out_problem(clone / "eval/repro", root=clone) is None
    assert "inside the git work tree" in (repro.out_problem(clone / "eval/other", root=clone) or "")
    assert "is not git-ignored" in (repro.out_problem(bare / "eval/repro", root=bare) or "")
    (clone / "eval").symlink_to(clone / "packaging/evidence", target_is_directory=True)
    assert "is a symbolic link" in (repro.out_problem(clone / "eval/repro", root=clone) or "")


def _case_variant(path: Path) -> Path | None:
    """path with the case of its last component swapped, if the file system takes it for the same folder."""
    v = path.with_name(path.name.swapcase())
    return v if v.name != path.name and v.exists() and os.path.samefile(v, path) else None


@pytest.mark.skipif(_case_variant(REPO) is None, reason="case-sensitive file system")
def test_a_differently_cased_path_is_the_same_folder(capsys):
    vrepo = _case_variant(REPO)
    vrecord = vrepo / repro.RECORD.relative_to(REPO)
    for bad in (vrecord / "m1", vrecord / "m3", vrepo / "docs"):
        assert "inside the git work tree" in (repro.out_problem(bad) or ""), bad
    assert repro.out_problem(vrepo / "eval/repro") is None  # the default, spelled otherwise, is still the default
    assert repro.compare(vrecord / "m3") == 2 and repro.compare(vrecord / "m1") == 2
    assert capsys.readouterr().out.count("resolves to the record's own files") == 2


def test_out_paths_match_the_scripts():
    order = re.search(r'^ORDER="([^"]+)"', SCRIPT.read_text(), re.M).group(1).split()
    assert tuple(order) == repro.STEPS
    for s in repro.DEV + repro.GATE:
        assert repro.window_key(s) == samples.Window.key.fget(SimpleNamespace(subject=s))
    scripts = REPO / "code/scripts"
    kinds = set()
    for name in ("m1_reference.py", "m3_refs.py", "m3_device.py", "m3_gate.py"):
        kinds |= set(re.findall(r'f"\{w\.key\}\.(\w+)\.pt"', (scripts / name).read_text()))
    assert kinds == {"fp32", "bf16", "device"}
    assert "reference_manifest.v2.json" in (scripts / "m3_refs.py").read_text()


@pytest.mark.skipif(not _GIT, reason="needs git and a git clone")
def test_out_problem_refuses_links_where_a_step_writes(tmp_path):
    _outside_git(tmp_path)
    out = tmp_path / "out"
    (out / "cache").mkdir(parents=True)
    assert repro.out_problem(out) is None
    gate = out / "m3_gate.json"
    for target in (repro.RECORD / "m3/m3_gate.json", out / "elsewhere.json", repro.RECORD / "m3/no_such.json"):
        gate.symlink_to(target)
        assert "is a symbolic link" in (repro.out_problem(out) or ""), target
        gate.unlink()
    (out / "cache").rmdir()
    (out / "cache").symlink_to(repro.RECORD / "m3", target_is_directory=True)
    assert "is a symbolic link" in (repro.out_problem(out) or "")
    (out / "cache").unlink()
    (out / "cache").mkdir()
    (out / "cache" / f"{repro.window_key(102)}.device.pt").symlink_to(tmp_path / "x.pt")
    assert "is a symbolic link" in (repro.out_problem(out) or "")
    (out / "cache" / f"{repro.window_key(102)}.device.pt").unlink()
    (tmp_path / "other.json").write_text("{}")
    os.link(tmp_path / "other.json", out / "m3_device.json")
    assert "another hard link" in (repro.out_problem(out) or "")
    (out / "m3_device.json").unlink()
    (out / "m3_gate.json").mkdir()
    assert "is not a plain file" in (repro.out_problem(out) or "")
    (out / "m3_gate.json").rmdir()
    assert repro.out_problem(out) is None


@pytest.mark.skipif(shutil.which("bash") is None or not _GIT, reason="needs bash, git and a git clone")
def test_a_planted_link_in_out_stops_the_dry_and_the_real_run(tmp_path):
    _outside_git(tmp_path)
    w, e = _fake_inputs(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    record_gate = repro.RECORD / "m3/m3_gate.json"
    before = (record_gate.read_bytes(), record_gate.stat().st_mtime_ns)
    (out / "m3_gate.json").symlink_to(record_gate)
    r = _dry("--steps", "inputs,gate,compare", "--weights", str(w), "--eegmmidb", str(e), "--out", str(out))
    assert r.returncode == 1 and "is a symbolic link" in r.stdout, r.stdout
    env = {k: v for k, v in os.environ.items() if k not in ("ZUNA_WEIGHTS", "ZUNA_EEGMMIDB")}
    r = subprocess.run(["bash", str(SCRIPT), "--steps", "gate,compare", "--weights", str(w), "--eegmmidb", str(e),
                        "--out", str(out)], capture_output=True, text=True, env={**env, "PYTHON": sys.executable})
    assert r.returncode == 1 and "is a symbolic link" in r.stdout and "nothing run" in r.stderr, r.stdout + r.stderr
    assert (record_gate.read_bytes(), record_gate.stat().st_mtime_ns) == before
    assert sorted(p.name for p in out.iterdir()) == ["m3_gate.json"]


@pytest.mark.skipif(shutil.which("bash") is None or not _GIT, reason="needs bash, git and a git clone")
def test_out_in_the_record_stops_the_dry_and_the_real_run(tmp_path):
    w, e = _fake_inputs(tmp_path)
    before = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in (repro.RECORD / "m3").iterdir())
    (tmp_path / "link").symlink_to(repro.RECORD / "m3", target_is_directory=True)
    for out in (repro.RECORD / "m3", tmp_path / "link"):
        r = _dry("--steps", "inputs,gate,compare", "--weights", str(w), "--eegmmidb", str(e), "--out", str(out))
        assert r.returncode == 1 and "STOP: --out" in r.stdout and "inside the git work tree" in r.stdout, r.stdout
        env = {k: v for k, v in os.environ.items() if k not in ("ZUNA_WEIGHTS", "ZUNA_EEGMMIDB")}
        r = subprocess.run(["bash", str(SCRIPT), "--steps", "compare", "--weights", str(w), "--eegmmidb", str(e),
                            "--out", str(out)], capture_output=True, text=True, env={**env, "PYTHON": sys.executable})
        assert r.returncode == 1 and "STOP: --out" in r.stdout and "nothing run" in r.stderr, r.stdout + r.stderr
    after = sorted((p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in (repro.RECORD / "m3").iterdir())
    assert after == before


def _fake_inputs(root: Path, edf_size_delta: int = 0) -> tuple[Path, Path]:
    """Sparse files of the pinned sizes: the dry run checks sizes only, so nothing large is written or read."""
    w, e = root / "w", root / "e"
    w.mkdir()
    for name, (size, _) in repro.WEIGHTS.items():
        with open(w / name, "wb") as f:
            f.truncate(size)
    for s, (size, _) in repro.EDF.items():
        p = repro.edf_path(e, s)
        p.parent.mkdir(parents=True)
        with open(p, "wb") as f:
            f.truncate(size + edf_size_delta)
    return w, e


def _dry(*args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("ZUNA_WEIGHTS", "ZUNA_EEGMMIDB")}
    env["PYTHON"] = sys.executable
    return subprocess.run(["bash", str(SCRIPT), "--dry-run", *args], capture_output=True, text=True, env=env)


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash and git")
def test_dry_run_prints_the_chain_and_writes_nothing(tmp_path):
    w, e = _fake_inputs(tmp_path)
    out = tmp_path / "out"
    r = _dry("--steps", "inputs,gate,compare", "--weights", str(w), "--eegmmidb", str(e), "--out", str(out))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "[inputs]" in r.stdout and "code/scripts/m3_gate.py" in r.stdout and "[compare]" in r.stdout
    assert "inputs: 0 problem(s)" in r.stdout and not out.exists()


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash and git")
def test_dry_run_stops_on_a_wrong_input_and_on_usage(tmp_path):
    w, e = _fake_inputs(tmp_path, edf_size_delta=1)
    r = _dry("--steps", "inputs,gate", "--weights", str(w), "--eegmmidb", str(e), "--out", str(tmp_path / "o"))
    assert r.returncode == 1 and "STOP: input files" in r.stdout
    assert _dry("--steps", "inputs,nope", "--weights", str(w), "--eegmmidb", str(e)).returncode == 2
    assert _dry("--weights", str(w)).returncode == 2


@pytest.mark.skipif(shutil.which("bash") is None or shutil.which("git") is None, reason="needs bash and git")
def test_gate_without_references_stops_before_running(tmp_path):
    w, e = _fake_inputs(tmp_path)
    out = tmp_path / "out"
    env = {k: v for k, v in os.environ.items() if k not in ("ZUNA_WEIGHTS", "ZUNA_EEGMMIDB")}
    r = subprocess.run(["bash", str(SCRIPT), "--steps", "gate", "--weights", str(w), "--eegmmidb", str(e),
                        "--out", str(out)], capture_output=True, text=True, env={**env, "PYTHON": sys.executable})
    assert r.returncode == 1 and "holds 0 of the 8 fp32 references" in r.stdout and not out.exists()


def test_script_has_no_home_path_and_no_dev_file():
    text = SCRIPT.read_text()
    assert "~" not in text and "$HOME" not in text and "/home/" not in text
    assert not re.search(r"(^|[\s\"'=])dev/", text)
    assert os.access(SCRIPT, os.X_OK)


@pytest.mark.skipif(shutil.which("bash") is None or not _GIT, reason="needs bash, git and a git clone")
def test_every_model_step_runs_the_idealised_layout(tmp_path):
    w, e = _fake_inputs(tmp_path)
    r = subprocess.run(["bash", str(SCRIPT), "--dry-run", "--steps", "inputs,m1,refs,device,gate,compare", "--weights",
                        str(w), "--eegmmidb", str(e), "--out", str(tmp_path / "out")], capture_output=True, text=True)
    lines = {ln.split("]")[0].strip("["): ln for ln in r.stdout.splitlines() if ln.startswith("[")}
    for step in ("m1", "refs", "device", "gate"):
        assert "--layout idealised" in lines[step], r.stdout
