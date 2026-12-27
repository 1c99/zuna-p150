# Speed on a p150

Measured on 2026-12-24 on one Blackhole p150a in the test PC (AMD Ryzen 7 9700X), tt-metal `18b718f8`, profile
`accurate` at commit `af8a5a1`, batch 1, 2560 tokens (64 channels x 5 s). The card was shared with other jobs.
**Measured on a shared, loaded PC; not a quiet-host figure.** No quiet-host re-measure exists.
Source: [`m3/m3_device.json`](../packaging/evidence/p150/wavefive-r7-9700x/m3/m3_device.json), written by
`code/scripts/m3_device.py`.

| measurement | median | min | max | N | unit |
| --- | --- | --- | --- | --- | --- |
| Encoder call, eager: RoPE tables, upload and 16 layers | 142.2 | 142.1 | 142.3 | 5 | ms |
| 50-step sampler, traced: one step trace replayed 50 times | 6958.5 | 6958.1 | 6959.8 | 5 | ms |
| One sampler step: the median above / 50 | 139.2 | | | | ms |

The five repeats are of one window (S109), after the programs were compiled, with the device synchronised before and
after each call. The sampler time holds no result readback.

## Not measured

- Any of the rows above on a quiet host.
- A whole call from EEG to reconstructed EEG. The rows above leave out host preprocessing, the per-sample cross-attention
  setup, the noise upload, trace capture and the result readback.
- Host preparation time: [GATES.md](GATES.md) section 6 lists it as reported; it was not recorded.
- First-call kernel compile time of the gated profile.
- p90 (five repeats), power, and any other input shape.
- Whether the traced and eager samplers agree bit for bit with the gated profile. They did with the earlier profiles of
  M2 (`m2/`).

The sampler alone takes longer than the 5 s of EEG it covers, so this is not a real-time path.
