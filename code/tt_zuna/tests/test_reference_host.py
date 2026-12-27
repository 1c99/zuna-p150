"""Host tests of the reference model: structure, parameter count, RoPE forms, registers, the sampler loop."""

import torch

from tt_zuna import rope
from tt_zuna.reference import Encoder, Zuna, ZunaConfig, apply_rotary_emb, freqs_4d, param_count, \
    precompute_freqs_cis, t_schedule


def _model(seed=0):
    torch.manual_seed(seed)
    m = Zuna().eval()
    for p in m.parameters():
        p.data.normal_(0, 0.02)
    m.decoder.t_embedder.weight.normal_(0, 1)
    return m


def test_param_count_matches_checkpoint():
    # the released safetensors holds 382,106,752 values (639 tensors, the t_embedder buffer included)
    m = Zuna()
    assert param_count(m) == 382_106_752
    assert len(m.state_dict()) == 639
    assert ZunaConfig().ffn_hidden == 2816


def test_rope_half_split_equals_interleaved():
    torch.manual_seed(1)
    S, H, hd = 37, 8, 64
    tok_idx = torch.randint(0, 100, (S, 4))
    tok_idx[:, 3] = torch.randint(0, 240, (S,))
    q, k = torch.randn(1, S, H, hd), torch.randn(1, S, H, hd)
    f = freqs_4d(precompute_freqs_cis(16, 256, 10000.0), tok_idx)
    qr, kr = apply_rotary_emb(q, k, f, f)
    p = rope.head_perm()
    cos, sin = rope.cos_sin(tok_idx)
    qh = rope.apply_half(q[..., p].transpose(1, 2), cos, sin)
    kh = rope.apply_half(k[..., p].transpose(1, 2), cos, sin)
    torch.testing.assert_close(qh, qr[..., p].transpose(1, 2), atol=1e-5, rtol=1e-5)
    s_ref = qr.transpose(1, 2) @ kr.transpose(1, 2).transpose(-1, -2)
    torch.testing.assert_close(qh @ kh.transpose(-1, -2), s_ref, atol=1e-4, rtol=1e-4)


def test_permute_qk_rows():
    w = torch.randn(8 * 64, 16)
    x = torch.randn(3, 16)
    y = (x @ w.T).reshape(3, 8, 64)[..., rope.head_perm()]
    torch.testing.assert_close((x @ rope.permute_qk_rows(w, 8).T).reshape(3, 8, 64), y)


def test_register_interleave():
    x = torch.arange(2 * 3 * 4, dtype=torch.float32).reshape(2, 3, 4)
    reg = torch.full((1, 4), -1.0)
    y = Encoder.interleave(x, reg)
    assert y.shape == (2, 6, 4)
    assert (y[:, 0::2] == -1).all() and (y[:, 1::2] == x).all()
    ti = torch.arange(12).reshape(3, 4)
    tii = Encoder.interleave_tok_idx(ti)
    assert (tii[0::2] == ti).all() and (tii[1::2] == ti).all()


def test_sample_loop_is_euler_of_decoder():
    m = _model()
    L = 64
    tokens = 0.1 * torch.randn(1, L, 32)
    tok_idx = torch.randint(0, 60, (L, 4))
    noise = 0.1 * torch.randn(1, L, 32)
    z, kept, lat = m.sample(tokens, tok_idx, noise, steps=3, keep=(1, 3))
    zz = noise
    for t in t_schedule(3):
        zz = zz - (1.0 / 3) * m.decoder(zz, lat, torch.tensor([[[t]]]), tok_idx)
    torch.testing.assert_close(z, zz)
    torch.testing.assert_close(kept[3], z)
    assert t_schedule(50)[0] == 1.0 and abs(t_schedule(50)[-1] - 0.02) < 1e-7


def test_bf16_path_runs_and_tracks_fp32():
    m = _model()
    mb = _model().to(torch.bfloat16)
    L = 48
    tokens = 0.1 * torch.randn(1, L, 32)
    tok_idx = torch.randint(0, 60, (L, 4))
    noise = 0.1 * torch.randn(1, L, 32)
    z, _, lat = m.sample(tokens, tok_idx, noise, steps=2)
    zb, _, latb = mb.sample(tokens.bfloat16(), tok_idx, noise, steps=2)
    assert latb.dtype == torch.bfloat16 and zb.dtype == torch.float32  # z leaves bf16 at the first fp32 Euler step
    pcc = torch.corrcoef(torch.stack([z.flatten(), zb.flatten()]))[0, 1]
    assert pcc > 0.999
