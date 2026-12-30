# p150a speed and CPU times

Times of this port on one Tenstorrent Blackhole p150a, what they time and how they were measured, are in
[docs/PERFORMANCE.md](../../../../docs/PERFORMANCE.md). They were measured on 2026-12-24 on a shared, loaded test PC.

The reference records in this repository hold CPU times. They show how long it took to make the references on a loaded PC. They are not a speed comparison.

Those records are [`m1/m1_reference.json`](m1/m1_reference.json), [`m1/m1_reference.log`](m1/m1_reference.log),
[`m3/m3_refs.log`](m3/m3_refs.log) and [`m3/reference_manifest.v2.json`](m3/reference_manifest.v2.json). Section 3 of the frozen
[`docs/GATES.md`](../../../../docs/GATES.md) also holds CPU times: a cost estimate made before the gate, with random input.
The record of the layout check of 2026-12-28,
[`m1/layout_check.json`](m1/layout_check.json), is not a reference run; it holds the CPU time of each window.
The v0.2.0 fresh check added [`v020/v020_refs.a1.log`](v020/v020_refs.a1.log) and
[`v020/reference_manifest.v2.json`](v020/reference_manifest.v2.json), which hold CPU times of its references.
None of these holds a computed speed ratio.

## Files not in this repository

The file below holds CPU timings only. It is kept in the development record.

| file | sha256 |
| --- | --- |
| `m0/cpu_timing.log` | `6d70816fa56a5b4c5df48045f2b0bf0ae77c7278fcc4ec8bf081f2869927d6a3` |
