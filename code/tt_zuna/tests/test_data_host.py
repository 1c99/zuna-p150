"""Host tests of the input pipeline: EDF reading, montage, discretisation, token order, spline baseline."""


import numpy as np
import pytest
import torch

from tt_zuna import data, spline

NAMES = ("FC5 FC3 FC1 FCZ FC2 FC4 FC6 C5 C3 C1 CZ C2 C4 C6 CP5 CP3 CP1 CPZ CP2 CP4 CP6 FP1 FPZ FP2 AF7 AF3 AFZ AF4 "
         "AF8 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FT8 T7 T8 T9 T10 TP7 TP8 P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7 PO3 POZ PO4 PO8 "
         "O1 OZ O2 IZ").split()


def test_montage_on_sphere_and_symmetric():
    pos = data.montage_1010(NAMES)
    assert np.allclose(np.linalg.norm(pos, axis=1), data.HEAD_RADIUS, atol=1e-6)
    p = dict(zip(NAMES, pos))
    for left, right in (("C3", "C4"), ("F3", "F4"), ("FC5", "FC6"), ("PO3", "PO4"), ("AF7", "AF8"), ("T9", "T10")):
        assert np.allclose(p[left] * [-1, 1, 1], p[right], atol=1e-7)
    assert np.allclose(p["CZ"], [0, 0, data.HEAD_RADIUS], atol=1e-7)
    # C3 halfway between T7 and Cz on the coronal great circle: 45 degrees
    assert np.allclose(p["C3"], data.HEAD_RADIUS * np.array([-np.sqrt(0.5), 0, np.sqrt(0.5)]), atol=1e-6)
    assert p["F3"][1] > 0 and p["P3"][1] < 0 and p["F3"][0] < 0
    assert len({tuple(np.round(v, 6)) for v in pos}) == 64


def test_discretize_twelves():
    pos = np.array([[-0.12, 0.0, 0.12], [0.2, -0.3, 0.0119]], dtype=np.float32)
    d = data.discretize(pos)
    assert d.tolist() == [[0, 50, 99], [99, 0, 54]]


def test_tokenize_order_a_roundtrip():
    C, T = 5, 3 * 32
    seg = np.random.default_rng(0).standard_normal((C, T)).astype(np.float32)
    pd = np.arange(C * 3).reshape(C, 3)
    tok, ti, ch, tc = data.tokenize(seg, pd)
    assert tok.shape == (C * 3, 32)
    assert ch.tolist()[:6] == [0, 1, 2, 3, 4, 0] and tc.tolist()[:6] == [0, 0, 0, 0, 0, 1]
    assert np.array_equal(tok[1].numpy(), seg[1, :32]) and np.array_equal(tok[C + 2].numpy(), seg[2, 32:64])
    assert ti[C + 2].tolist() == [6, 7, 8, 1]
    assert np.array_equal(data.untokenize(tok, C), seg)
    m = data.mask_channels(tok, ch, [1])
    assert (m[ch == 1] == 0).all() and torch.equal(m[ch != 1], tok[ch != 1])


def test_normalize_segment():
    x = np.random.default_rng(1).standard_normal((4, 640)) * 50 + 3
    y = data.normalize_segment(x)
    assert np.abs(y).max() <= 1.0
    assert np.allclose((y * 10).std(axis=1), 1.0, atol=0.05)


def _write_edf(path, sigs, sfreq, labels):
    ns, n = len(sigs), sigs[0].size
    rec = int(sfreq)
    nrec = n // rec

    def f(v, w):
        return str(v).ljust(w)[:w].encode()

    hdr = (f(0, 8) + f("x", 80) + f("x", 80) + f("01.01.01", 8) + f("00.00.00", 8) + f(256 * (ns + 1), 8)
           + f("EDF+C", 44) + f(nrec, 8) + f(1, 8) + f(ns, 4))
    hdr += b"".join(f(lab, 16) for lab in labels) + b"".join(f("", 80) for _ in labels)
    hdr += b"".join(f("uV", 8) for _ in labels)
    for v in (-1000, 1000, -32768, 32767):
        hdr += b"".join(f(v, 8) for _ in labels)
    hdr += b"".join(f("", 80) for _ in labels) + b"".join(f(rec, 8) for _ in labels)
    hdr += b"".join(f("", 32) for _ in labels)
    body = b""
    gain = 2000 / 65535
    for r in range(nrec):
        for s in sigs:
            d = np.round((s[r * rec:(r + 1) * rec] + 1000) / gain - 32768).astype("<i2")
            body += d.tobytes()
    path.write_bytes(hdr + body)
    return gain


def test_read_edf(tmp_path):
    t = np.arange(320) / 160
    sigs = [100 * np.sin(2 * np.pi * 5 * t), 50 * np.cos(2 * np.pi * 3 * t)]
    gain = _write_edf(tmp_path / "a.edf", sigs, 160, ["Fc5.", "Cz.."])
    labels, sfreq, x = data.read_edf(tmp_path / "a.edf")
    assert labels == ["Fc5.", "Cz.."] and sfreq == 160 and x.shape == (2, 320)
    assert np.abs(x - np.stack(sigs)).max() <= gain
    assert [data.clean_label(v) for v in labels] == ["FC5", "CZ"]


def test_highpass_removes_drift_keeps_alpha():
    t = np.arange(20 * 256) / 256
    x = np.stack([5.0 + 0.0 * t + np.sin(2 * np.pi * 10 * t)])
    y = data.highpass(x)
    mid = slice(5 * 256, 15 * 256)
    assert abs(y[0, mid].mean()) < 0.05  # Hamming stop band: about -50 dB of a 5.0 offset
    assert np.allclose(y[0, mid], np.sin(2 * np.pi * 10 * t[mid]), atol=0.05)  # DC gain of the design: 0.0048


def test_resample():
    t = np.arange(1600) / 160
    y = data.resample(np.sin(2 * np.pi * 4 * t)[None], 160)
    assert y.shape == (1, 2560)
    t2 = np.arange(2560) / 256
    assert np.allclose(y[0, 100:-100], np.sin(2 * np.pi * 4 * t2[100:-100]), atol=1e-6)


@pytest.mark.parametrize("drop", [[10], [3, 20, 40]])
def test_spline_exact_on_constant_and_smooth(drop):
    pos = data.montage_1010(NAMES)
    const = np.full((64, 4), 2.5)
    assert np.allclose(spline.interpolate(const, pos, drop)[drop], 2.5, atol=1e-6)
    smooth = (pos[:, :1] / data.HEAD_RADIUS) * np.ones((1, 4))  # x coordinate: a first-order spherical harmonic
    out = spline.interpolate(smooth, pos, drop)
    assert np.abs(out[drop] - smooth[drop]).max() < 0.05
