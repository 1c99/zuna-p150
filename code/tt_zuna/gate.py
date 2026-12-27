"""The M3 gate of docs/GATES.md: outputs of one run on one window, the pooled rows, the verdict."""

from __future__ import annotations

import torch

from ._vendor.tt_med_common import gates_v2, metrics, refmanifest

K = gates_v2.K
STEPS = 50
VELOCITY_T = {"v_t1": 1.0, "v_t05": 0.5}
OUTPUTS = ("latent", "v_t1", "v_t05", "sample50")
ROWS = tuple(f"{o}_{m}" for o in OUTPUTS for m in ("pcc", "nrmse"))
KEEP = (1, 25)  # intermediate steps reported, not gated


def velocity_inputs(w) -> dict:
    """z of each velocity probe (fp32)."""
    return {"v_t1": w.noise, "v_t05": 0.5 * w.tokens + 0.5 * w.noise}


@torch.no_grad()
def cpu_outputs(model, w, lat_fp32: torch.Tensor | None = None) -> dict:
    """All outputs of one CPU run (the model's dtype) on window w. The velocity probes use lat_fp32 (the fp32 run's
    latents; None for the fp32 run itself, which uses its own)."""
    dt = next(model.parameters()).dtype
    z, kept, lat = model.sample(w.enc_input.to(dt), w.tok_idx, w.noise.to(dt), steps=STEPS, keep=KEEP)
    cond = lat if lat_fp32 is None else lat_fp32.to(dt)
    out = {"latent": lat, "sample50": z, **{f"z{k}": v for k, v in kept.items()}}
    for name, zin in velocity_inputs(w).items():
        t = torch.tensor([[[VELOCITY_T[name]]]])
        out[name] = model.decoder(zin.to(dt), cond, t, w.tok_idx)
    return {k: v.float() for k, v in out.items()}


def pooled(outs: list[dict], name: str) -> torch.Tensor:
    return torch.cat([o[name].flatten() for o in outs])


def rows(fp32: list[dict], bf16: list[dict], device: list[dict]):
    """The 8 gate rows (gates_v2.Result) from per-window outputs of the three runs, in window order. The reference
    files' manifest is verified by the caller; here each reference is identified by the sha256 of its pooled
    tensor, so a bf16 output identical to fp32 is NO-DATA as the v2 rule says."""
    res = []
    for o in OUTPUTS:
        r = pooled(fp32, o)
        b = pooled(bf16, o)
        rr = gates_v2.Ref("ok", refmanifest.tensor_sha256(r))
        rb = gates_v2.Ref("ok", refmanifest.tensor_sha256(b))
        try:
            d = pooled(device, o)
        except KeyError:
            d = None
        for m, fn in (("pcc", metrics.pcc), ("nrmse", metrics.nrmse)):
            dv = None if d is None or d.numel() != r.numel() else float(fn(r, d))
            res.append(gates_v2.evaluate(gates_v2.Row(f"{o}_{m}", f"{o}_{m}", dv, float(fn(r, b)), rr, rb)))
    return res


def verdict(results) -> str:
    return gates_v2.port_verdict(results)
