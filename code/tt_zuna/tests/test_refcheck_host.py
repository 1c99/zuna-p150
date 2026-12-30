"""Host tests of the reference checks, the safe device write and the scoring of a stopped or damaged run. Synthetic
EDF files, manifests and tensors; no weights, no real .elc, no card."""

import contextlib
import hashlib
import json
import runpy
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from tt_zuna import data, files, gate, refcheck, reference, samples
from tt_zuna._vendor.tt_med_common import device as tt_device
from tt_zuna._vendor.tt_med_common import metrics, refmanifest

REPO = Path(__file__).resolve().parents[3]
ROWS = ("FC5 FC3 FC1 FCZ FC2 FC4 FC6 C5 C3 C1 CZ C2 C4 C6 CP5 CP3 CP1 CPZ CP2 CP4 CP6 FP1 FPZ FP2 AF7 AF3 AFZ AF4 "
        "AF8 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FT8 T7 T8 T9 T10 TP7 TP8 P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7 PO3 POZ PO4 PO8 "
        "O1 OZ O2 IZ").split()
SUBJECTS = (102, 103, 104)
KEYS = [f"S{s:03d}R04@30s" for s in SUBJECTS]
SHAPES = {"latent": (1, 64), "v_t1": (1, 64), "v_t05": (1, 64), "sample50": (1, 2560, 32)}


def _write_edf(path, seed, sfreq=160, seconds=40):
    rng = np.random.default_rng(seed)
    ns, rec = len(ROWS), sfreq

    def f(v, w):
        return str(v).ljust(w)[:w].encode()

    hdr = (f(0, 8) + f("x", 80) + f("x", 80) + f("01.01.01", 8) + f("00.00.00", 8) + f(256 * (ns + 1), 8)
           + f("EDF+C", 44) + f(seconds, 8) + f(1, 8) + f(ns, 4))
    hdr += b"".join(f(n + "..", 16) for n in ROWS) + b"".join(f("", 80) for _ in ROWS) + b"".join(f("uV", 8) for _ in ROWS)
    for v in (-1000, 1000, -32768, 32767):
        hdr += b"".join(f(v, 8) for _ in ROWS)
    hdr += b"".join(f("", 80) for _ in ROWS) + b"".join(f(rec, 8) for _ in ROWS) + b"".join(f("", 32) for _ in ROWS)
    body = rng.integers(-3000, 3000, size=(seconds, ns, rec)).astype("<i2").tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + body)


@pytest.fixture(scope="module")
def eeg(tmp_path_factory):
    base = tmp_path_factory.mktemp("eeg")
    for s in SUBJECTS:
        _write_edf(base / f"S{s:03d}" / f"S{s:03d}R04.edf", s)
    return base


@pytest.fixture
def env(eeg, monkeypatch):
    monkeypatch.setenv("ZUNA_EEGMMIDB", str(eeg))
    monkeypatch.chdir(REPO)
    return eeg


def _outputs(seed, noise=0.0):
    g, n = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 1000)
    out = {k: torch.randn(s, generator=g) for k, s in SHAPES.items()}
    return {k: v + noise * torch.randn(v.shape, generator=n) for k, v in out.items()} if noise else out


def _refs(root, keys=KEYS, extra=None):
    """A v0.1.0-shaped manifest (no layout) with fp32 and bf16 files for `keys`."""
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    for i, key in enumerate(keys):
        for role, noise in (("fp32", 0.0), ("bf16", 0.01)):
            out = _outputs(i, noise)
            p = root / f"{key}.{role}.pt"
            torch.save(out, p)
            entries += [refmanifest.entry(root, p, role=role, sample=key, split=o, tensor=out[o])
                        for o in gate.OUTPUTS]
    doc = {"schema": refmanifest.SCHEMA, "port": "zuna-p150", "port_commit": "0" * 40, "host": {"deviations": []},
           "entries": entries, **(extra or {})}
    (root / "reference_manifest.v2.json").write_text(json.dumps(doc))
    return doc


def _device(root, keys=KEYS, noise=0.012):
    for key in keys:
        torch.save(_outputs(KEYS.index(key), noise), root / f"{key}.device.pt")


def _script(name, *args):
    """Run code/scripts/<name> in this process; SystemExit propagates."""
    argv, sys.argv = sys.argv, [name, *map(str, args)]
    try:
        return runpy.run_path(str(REPO / "code/scripts" / name), run_name="__main__")
    finally:
        sys.argv = argv


def _gate(root, tmp_path, *args, subjects=SUBJECTS, layout="idealised"):
    out = tmp_path / "gate.json"
    _script("m3_gate.py", "--root", root, "--layout", layout, "--subjects", *subjects, "--out", out, *args)
    return json.loads(out.read_text())


# ---- refcheck.problems ----------------------------------------------------------------------------------------------------
def test_complete_and_v010_shaped_manifests_have_no_problem(tmp_path):
    doc = _refs(tmp_path)
    assert "layout" not in doc
    assert refcheck.problems(doc, tmp_path, KEYS, "idealised", True) == []
    assert refcheck.problems(doc, tmp_path, KEYS[:1], "idealised", False) == []
    assert refcheck.problems(doc, tmp_path, KEYS[:1], "idealised", True)  # the other windows' entries are extra


def test_every_kind_of_problem_is_reported(tmp_path):
    doc = _refs(tmp_path, extra={"layout": "template", "elc_sha256": data.ELC_SHA256, "positions_sha256": "p"})
    ok = lambda d, **kw: refcheck.problems(d, tmp_path, KEYS, "template", True, **{"positions_sha256": "p", **kw})  # noqa: E731
    assert ok(doc) == []
    assert "layout template" in refcheck.problems(doc, tmp_path, KEYS, "idealised", True)[0]
    assert any("elc_sha256" in p for p in ok({**doc, "elc_sha256": "x"}))
    assert any("positions_sha256" in p for p in ok(doc, positions_sha256="q"))
    entries = doc["entries"]
    assert any("0 entries" in p for p in ok({**doc, "entries": entries[1:]}))
    assert any("2 entries" in p for p in ok({**doc, "entries": entries + entries[:1]}))
    bad = [{**entries[0], "status": "not_computable", "reason": "r"}] + entries[1:]
    assert any("status not_computable" in p for p in ok({**doc, "entries": bad}))
    moved = [{**entries[0], "path": "other.pt"}] + entries[1:]
    assert any("expected" in p and "other.pt" in p for p in ok({**doc, "entries": moved}))
    extra = entries + [{**entries[0], "split": "z9"}]
    assert any("not expected" in p for p in ok({**doc, "entries": extra}))
    with open(tmp_path / f"{KEYS[0]}.fp32.pt", "ab") as f:
        f.write(b"x")
    assert any("sha256 differs" in p for p in ok(doc))
    (tmp_path / f"{KEYS[0]}.fp32.pt").unlink()
    assert any("missing" in p for p in ok(doc))


def test_an_unreadable_manifest_is_a_problem(tmp_path):
    doc, out = refcheck.load(tmp_path)
    assert doc is None and "cannot be read" in out[0]


@pytest.mark.parametrize("text", ["null", "{}", "[]", '{"host": {}, "entries": [1]}',
                                  '{"host": {}, "entries": [{"sample": "a", "role": "fp32", "split": "latent", "status": "ok"}]}'])
def test_a_manifest_of_another_shape_is_a_problem(env, tmp_path, monkeypatch, text):
    root = tmp_path / "root"
    _refs(root)
    _device(root)
    (root / "reference_manifest.v2.json").write_text(text)
    doc, out = refcheck.load(root)
    assert doc is None and out[0].startswith("reference_manifest.v2.json: not a reference manifest (field ")
    rep = _gate(root, tmp_path)
    assert rep["verdict"] == "INCONCLUSIVE" and [r["verdict"] for r in rep["rows"]] == ["INCONCLUSIVE"] * 8
    opened = []
    _fake_device(monkeypatch, opened)
    with pytest.raises(SystemExit, match="not a reference manifest"):
        _device_script(root, tmp_path)
    assert opened == []


@pytest.mark.parametrize("host", [{}, {"deviations": None}, {"deviations": 5}, {"deviations": "x"}, {"deviations": {}}])
def test_host_deviations_must_be_a_list(env, tmp_path, host):
    root = tmp_path / "root"
    _refs(root, extra={"host": host})
    _device(root)
    assert refcheck.load(root) == (None, ["reference_manifest.v2.json: not a reference manifest (field host.deviations)"])
    rep = _gate(root, tmp_path)
    assert rep["verdict"] == "INCONCLUSIVE" and "host.deviations" in rep["manifest_problems"][0]


def test_the_v010_recorded_manifest_still_loads():
    record = REPO / "packaging/evidence/p150/wavefive-r7-9700x/m3"
    doc, out = refcheck.load(record)
    assert out == [] and doc["host"]["deviations"] == []


def test_a_later_window_with_other_positions_is_a_problem(env, tmp_path, monkeypatch):
    root = tmp_path / "root"
    _refs(root)
    _device(root)
    real = samples.window

    def swapped(s, *a, **kw):
        w = real(s, *a, **kw)
        if s == SUBJECTS[1]:
            w.pos = w.pos[::-1].copy()
        return w

    monkeypatch.setattr(samples, "window", swapped)
    rep = _gate(root, tmp_path)
    assert rep["verdict"] == "INCONCLUSIVE" and any("positions differ" in p for p in rep["manifest_problems"])
    opened = []
    _fake_device(monkeypatch, opened)
    with pytest.raises(SystemExit, match="positions differ"):
        _device_script(root, tmp_path)
    assert opened == []


# ---- m3_gate.py -----------------------------------------------------------------------------------------------------------
def test_a_complete_run_still_passes(env, tmp_path):
    root = tmp_path / "root"
    _refs(root)
    _device(root)
    rep = _gate(root, tmp_path)
    assert rep["verdict"] == "PASS" and len(rep["rows"]) == 8 and rep["windows_pooled"] == KEYS
    assert set(rep["recon_mean"]) == {"spline", "fp32", "bf16", "device"}


def test_a_missing_device_file_in_a_complete_run_still_fails(env, tmp_path):
    root = tmp_path / "root"
    _refs(root)
    _device(root, KEYS[:2])
    rep = _gate(root, tmp_path)
    assert rep["verdict"] == "FAIL"


def test_a_missing_reference_gives_inconclusive_rows(env, tmp_path):
    root = tmp_path / "root"
    _refs(root)
    _device(root)
    (root / f"{KEYS[1]}.bf16.pt").unlink()
    rep = _gate(root, tmp_path)
    assert rep["verdict"] == "INCONCLUSIVE" and [r["verdict"] for r in rep["rows"]] == ["INCONCLUSIVE"] * 8
    assert any("missing" in p for p in rep["manifest_problems"])


def test_stopped_pools_only_the_device_windows(env, tmp_path):
    root = tmp_path / "root"
    _refs(root)
    _device(root, KEYS[:2])
    rep = _gate(root, tmp_path, "--stopped")
    assert rep["verdict"] == "stopped, incomplete" and rep["windows_pooled"] == KEYS[:2]
    assert rep["windows_without_device_file"] == KEYS[2:]
    assert len(rep["rows"]) == 8 and {r["verdict"] for r in rep["rows"]} == {"within bound"}


def test_one_corrupt_device_file_beside_valid_ones(env, tmp_path):
    root = tmp_path / "root"
    _refs(root)
    _device(root)
    p = root / f"{KEYS[1]}.device.pt"
    p.write_bytes(p.read_bytes()[:200])
    for args in ([], ["--stopped"]):
        rep = _gate(root, tmp_path, *args)
        assert rep["verdict"] == "stopped, incomplete", args
        assert rep["windows_pooled"] == [KEYS[0], KEYS[2]]
        assert len(rep["rows"]) == 8 and {r["verdict"] for r in rep["rows"]} == {"within bound"}
        assert [u.split(":")[0] for u in rep["unreadable_device_files"]] == [p.name]


@pytest.mark.parametrize("bad", [{"latent": None}, {"sample50": "text"}, {"v_t1": torch.zeros(3)}, {"v_t05": ...}])
def test_a_loadable_file_without_the_outputs_is_unreadable(env, tmp_path, bad):
    root = tmp_path / "root"
    _refs(root)
    _device(root)
    out = {**_outputs(1, 0.012), **bad}
    torch.save({k: v for k, v in out.items() if v is not ...}, root / f"{KEYS[1]}.device.pt")
    rep = _gate(root, tmp_path)
    assert rep["verdict"] == "stopped, incomplete" and rep["windows_pooled"] == [KEYS[0], KEYS[2]]
    assert len(rep["rows"]) == 8 and [u.split(":")[0] for u in rep["unreadable_device_files"]] == [f"{KEYS[1]}.device.pt"]


def test_an_output_of_equal_size_and_another_shape_is_unreadable(env, tmp_path, capsys):
    root = tmp_path / "root"
    _refs(root)
    _device(root)
    out = _outputs(1, 0.012)
    out["latent"] = out["latent"].reshape(8, 8)
    torch.save(out, root / f"{KEYS[1]}.device.pt")
    rep = _gate(root, tmp_path)
    assert rep["verdict"] == "stopped, incomplete" and rep["windows_pooled"] == [KEYS[0], KEYS[2]]
    assert len(rep["rows"]) == 8 and {r["verdict"] for r in rep["rows"]} == {"within bound"}
    want = f"{KEYS[1]}.device.pt: ValueError: latent is (8, 8), the reference is (1, 64)"
    assert rep["unreadable_device_files"] == [want] and want in capsys.readouterr().out


def test_an_error_inside_a_metric_stops_without_a_verdict(env, tmp_path, monkeypatch, capsys):
    root = tmp_path / "root"
    _refs(root)
    _device(root)

    def broken(*a):
        raise RuntimeError("bug in our scoring")

    monkeypatch.setattr(metrics, "nrmse", broken)
    with pytest.raises(RuntimeError, match="bug in our scoring"):
        _gate(root, tmp_path)
    assert not (tmp_path / "gate.json").exists() and "VERDICT" not in capsys.readouterr().out


@pytest.mark.parametrize("args", [[], ["--stopped"]])
def test_zero_device_files(env, tmp_path, args):
    root = tmp_path / "root"
    _refs(root)
    rep = _gate(root, tmp_path, *args)
    assert rep["verdict"] == "stopped, incomplete" and rep["rows"] == [] and rep["windows_pooled"] == []


def test_an_empty_subset(env, tmp_path):
    root = tmp_path / "root"
    _refs(root)
    _device(root, KEYS[:1])
    rep = _gate(root, tmp_path, "--stopped", subjects=SUBJECTS[1:])
    assert rep["verdict"] == "stopped, incomplete" and rep["rows"] == [] and rep["windows_pooled"] == []


def test_a_leftover_temporary_file_is_listed_and_not_scored(env, tmp_path):
    root = tmp_path / "root"
    _refs(root)
    _device(root, KEYS[:2])
    left = root / f"{KEYS[2]}.device.pt.1-1.partial"
    torch.save(_outputs(2, 0.012), left)  # even a whole one is not scored
    rep = _gate(root, tmp_path, "--stopped")
    assert rep["partial_files"] == [left.name] and rep["windows_pooled"] == KEYS[:2]
    assert rep["verdict"] == "stopped, incomplete" and left.exists()


def test_stopped_with_attempt_1_folder(env, tmp_path):
    root, faulted = tmp_path / "root", tmp_path / "faulted-1"
    _refs(root)
    faulted.mkdir()
    _device(faulted, KEYS[:1])
    rep = _gate(root, tmp_path, "--stopped", "--device-dir", faulted)
    assert rep["windows_pooled"] == KEYS[:1] and len(rep["rows"]) == 8


# ---- the safe write -------------------------------------------------------------------------------------------------------
def test_save_atomic_keeps_the_partial_file_and_never_the_final_one(tmp_path, monkeypatch):
    final = tmp_path / "a.device.pt"
    files.save_atomic({"x": torch.ones(3)}, final)
    assert torch.load(final)["x"].sum() == 3 and files.partials(tmp_path) == []

    def dies(obj, f):
        f.write(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(torch, "save", dies)
    before = final.read_bytes()
    with pytest.raises(KeyboardInterrupt):
        files.save_atomic({"x": torch.zeros(3)}, final)
    assert final.read_bytes() == before
    with pytest.raises(KeyboardInterrupt):
        files.save_atomic({"x": torch.zeros(3)}, tmp_path / "b.device.pt")
    assert not (tmp_path / "b.device.pt").exists() and len(files.partials(tmp_path)) == 2


class _Fake:
    """Just enough of TtZuna, TracedSampler and ttnn for m3_device.py to run on the host."""

    def __init__(self, *a, **kw):
        self.capture_s = 0.0

    def encode(self, x, tok_idx):
        return torch.zeros(1, 1, 4)

    def host(self, x):
        return x

    def context(self, lat, tok_idx):
        return None

    def up(self, x):
        return x

    def upload_mods(self, x):
        return None

    def velocity(self, z, i, ctx, mods=None):
        return z

    def release(self):
        pass

    def load_noise(self, n):
        self.z = n

    def run(self, keep=()):
        return {k: self.z[0] for k in keep}

    def result(self):
        return self.z[0]


def _fake_device(monkeypatch, opened):
    model_mod, trace_mod, ttnn = (types.ModuleType(n) for n in ("tt_zuna.tt.model", "tt_zuna.tt.trace", "ttnn"))
    model_mod.TtZuna, model_mod.step_table_at = _Fake, lambda model, t: None
    trace_mod.TracedSampler = lambda tt, ctx, L, mode: _Fake()
    ttnn.synchronize_device = lambda device: None
    for name, mod in (("tt_zuna.tt.model", model_mod), ("tt_zuna.tt.trace", trace_mod), ("ttnn", ttnn)):
        monkeypatch.setitem(sys.modules, name, mod)

    @contextlib.contextmanager
    def open_p150(**kw):
        opened.append(kw)
        yield object()

    monkeypatch.setattr(tt_device, "open_p150", open_p150)
    monkeypatch.setattr(reference, "load", lambda *a: None)


def _device_script(root, tmp_path, *args):
    _script("m3_device.py", "--root", root, "--layout", "idealised", "--subjects", *SUBJECTS, "--timing-repeats", 1,
            "--out", tmp_path / "log.json", *args)


def test_m3_device_writes_through_a_temporary_file(env, tmp_path, monkeypatch):
    root = tmp_path / "root"
    _refs(root)
    _fake_device(monkeypatch, [])
    real, n = torch.save, []

    def second_write_dies(obj, f, *a, **kw):
        n.append(1)
        if len(n) == 2:
            (f.write(b"half") if hasattr(f, "write") else Path(f).write_bytes(b"half"))
            raise KeyboardInterrupt
        real(obj, f, *a, **kw)

    monkeypatch.setattr(torch, "save", second_write_dies)
    with pytest.raises(KeyboardInterrupt):
        _device_script(root, tmp_path)
    assert sorted(p.name for p in root.glob("*.device.pt")) == [f"{KEYS[0]}.device.pt"]
    assert len(files.partials(root)) == 1


def test_m3_device_refuses_bad_references_before_the_device(env, tmp_path, monkeypatch):
    root = tmp_path / "root"
    _refs(root, KEYS[:2])
    opened = []
    _fake_device(monkeypatch, opened)
    with pytest.raises(SystemExit, match="STOP: references: .*0 entries"):
        _device_script(root, tmp_path)
    with pytest.raises(SystemExit, match="cannot be read"):
        _device_script(tmp_path / "nothing", tmp_path)
    assert opened == []


def test_m3_device_refuses_a_bad_elc_without_a_traceback(env, tmp_path, monkeypatch):
    opened = []
    _fake_device(monkeypatch, opened)
    (tmp_path / "x.elc").write_text("not the file")
    with pytest.raises(SystemExit, match="STOP: .*sha256"):
        _script("m3_device.py", "--root", tmp_path, "--elc", tmp_path / "x.elc", "--out", tmp_path / "log.json")
    assert opened == []


# ---- m3_refs.py -----------------------------------------------------------------------------------------------------------
def _refs_script(root, *args):
    _script("m3_refs.py", "--root", root, "--subjects", *SUBJECTS, *args)


def test_m3_refs_stops_on_half_a_pair_and_writes_nothing(env, tmp_path):
    (tmp_path / f"{KEYS[0]}.bf16.pt").write_bytes(b"kept")
    with pytest.raises(SystemExit, match="half a reference pair"):
        _refs_script(tmp_path, "--layout", "idealised")
    assert [p.name for p in tmp_path.iterdir()] == [f"{KEYS[0]}.bf16.pt"]
    assert (tmp_path / f"{KEYS[0]}.bf16.pt").read_bytes() == b"kept"


def _cpu_stubs(monkeypatch):
    """m3_refs.py and m1_reference.py up to their model runs, on the host; "template" stands in without an .elc."""
    monkeypatch.setattr(refmanifest, "host_env", lambda: {"deviations": []})
    monkeypatch.setattr(reference, "load", lambda *a: None)
    monkeypatch.setattr(data, "LAYOUTS", {**data.LAYOUTS, "template": lambda names, elc: data._idealised(names, elc)})
    monkeypatch.setattr("subprocess.check_output", lambda *a, **kw: "")


def test_m3_refs_does_not_drop_windows_from_a_manifest(env, tmp_path, monkeypatch):
    _refs(tmp_path)
    _cpu_stubs(monkeypatch)
    before = (tmp_path / "reference_manifest.v2.json").read_bytes()
    with pytest.raises(SystemExit, match=f"also lists {KEYS[1]}, {KEYS[2]}"):
        _script("m3_refs.py", "--root", tmp_path, "--layout", "idealised", "--subjects", SUBJECTS[0])
    assert (tmp_path / "reference_manifest.v2.json").read_bytes() == before


@pytest.mark.parametrize("text, said", [(None, "field host"), ('{"host": {"devi', "cannot be read")])
@pytest.mark.parametrize("pairs", [True, False])
def test_m3_refs_stops_on_a_manifest_it_cannot_read(env, tmp_path, monkeypatch, text, said, pairs):
    """Good entries and a malformed host, or a cut-off file: nothing computed, every file byte for byte as before."""
    doc = _refs(tmp_path)
    (tmp_path / "reference_manifest.v2.json").write_text(text or json.dumps({**doc, "host": "gone"}))
    (tmp_path / "layout.json").write_text('{"layout": "idealised"}')
    if not pairs:
        for p in tmp_path.glob("*.pt"):
            p.unlink()
    _cpu_stubs(monkeypatch)
    computed = []
    monkeypatch.setattr(gate, "cpu_outputs", lambda *a, **kw: computed.append(1) or _outputs(0))
    monkeypatch.setattr(reference, "load", lambda *a: computed.append(1))
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(SystemExit, match=said):
        _script("m3_refs.py", "--root", tmp_path, "--layout", "idealised", "--subjects", SUBJECTS[0])
    assert computed == [] and {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_m1_reference_keeps_the_layouts_dev_caches_apart(env, tmp_path, monkeypatch):
    _cpu_stubs(monkeypatch)
    monkeypatch.setattr(samples, "DEV_SUBJECTS", SUBJECTS[:1])
    monkeypatch.setattr(samples, "GATE_SUBJECTS", ())
    monkeypatch.setattr(gate, "cpu_outputs", lambda model, w: _outputs(0))
    cache = tmp_path / "dev"
    cache.mkdir()
    old = cache / f"{KEYS[0]}.fp32.pt"
    old.write_bytes(b"v0.1.0")
    args = ["--subjects", SUBJECTS[0], "--cache", cache, "--out", tmp_path / "m1.json"]
    _script("m1_reference.py", *args)  # the default layout
    assert old.read_bytes() == b"v0.1.0" and (cache / "template" / old.name).exists()
    _script("m1_reference.py", *args, "--layout", "idealised")
    assert "latent" in torch.load(old)


def test_m3_refs_does_not_reuse_another_layouts_references(env, tmp_path, monkeypatch):
    """A v0.1.0 folder (idealised, no layout field) must not be taken for template references."""
    _refs(tmp_path)
    _cpu_stubs(monkeypatch)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    with pytest.raises(SystemExit, match="use an empty --root"):
        _refs_script(tmp_path, "--layout", "template")
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()} == before
