"""InstanceNorm + affine + optional residual + optional LeakyReLU as one ttnn.generic_op.

Kernels: kernels/norm_reader.cpp, kernels/norm_compute.cpp, kernels/norm_writer.cpp (JIT-compiled by tt-metal at
the first call for each compile-time configuration). x is [1, 1, R, C] bf16 TILE in DRAM; gamma and beta are
[1, 1, 1, C] TILE in the statistics dtype (bf16 or fp32), which is also the L1 format of the per-column scale and
shift. All arithmetic runs in fp32 DEST on the SFPU.

Work split: each 32-channel tile column is cut into K parts of contiguous tile rows, one core per part, so the
program uses Ct * K cores. Each part computes its own (mean, var) and sends them, with its merge weight n_k / R, as
one row each into the column root's (part 0) packed statistics tiles: PARTS_PER_TILE parts per fp32 tile, row 0
zero. The root merges them (Chan) with a fixed number of elementwise ops and column sums, whatever K is, into scale
and shift and sends those back; then every part writes its rows. K fills the core grid; norm_split.MAX_PARTS caps
it where the root's runtime-arg budget would end. A part whose x fits RESIDENT_BYTES of L1 reads it from DRAM once
and keeps it for all three passes; a larger part streams it three times, BATCH tiles in flight.

Everything of a program except its buffer addresses (core ranges, CBs, semaphores, compile-time and per-core
runtime args) depends only on the shapes, dtypes and options, so it is built once per (device, key) as a _Plan and
reused; the five buffer addresses travel as common runtime args at each call.
"""
import os
import struct
from typing import Optional

import ttnn

from .norm_split import MAX_PARTS, part_rows, split_rows  # noqa: F401

_KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
CB_X, CB_RES, CB_GAMMA, CB_BETA, CB_SCALE, CB_SHIFT, CB_PART, CB_GATHER, CB_SS, CB_MERGE, CB_MEAN, CB_OUT = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 16)
TILE_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096}
PARTS_PER_TILE = 31  # rows 1..31 of a packed statistics tile; row 0 is the zero anchor of the root's column sums
BATCH = 8  # tiles per streamed batch: reads in flight per core; cb_res and cb_out hold two batches
# A part whose x fits this many bytes of L1 is read from DRAM once and kept in cb_x for all three passes; a larger
# part streams x three times through a two-batch cb_x. 1 MB leaves room for the other CBs in the 1.5 MB L1.
RESIDENT_BYTES = 1 << 20
_PLANS = {}


def f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", v))[0]


def _core_ranges(grid, n):
    full_rows, rem = divmod(n, grid.x)
    rects = []
    if full_rows:
        rects.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(grid.x - 1, full_rows - 1)))
    if rem:
        rects.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    return ttnn.CoreRangeSet(rects)


class _Plan:
    """The address-free part of one fused norm program, for tensors of the shapes and dtypes it was built from."""

    def __init__(self, device, x, gamma, beta, residual, out, eps: float, slope: Optional[float], max_parts: Optional[int]):
        rows = x.shape[2]
        pr, pc = x.padded_shape[2], x.padded_shape[3]
        rt, ct = pr // 32, pc // 32
        stats = gamma.dtype
        grid = device.compute_with_storage_grid_size()
        assert ct <= grid.x * grid.y, f"{ct} channel tiles > {grid.x * grid.y} cores"
        parts = split_rows(rt, ct, grid.x * grid.y, max_parts)
        k_parts = len(parts)
        self.crs = crs = _core_ranges(grid, ct * k_parts)

        def cb(idx, dtype, n):
            return ttnn.CBDescriptor(total_size=n * TILE_BYTES[dtype], core_ranges=crs, format_descriptors=[
                ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=TILE_BYTES[dtype])])

        nt = -(-k_parts // PARTS_PER_TILE)
        max_n = max(n for _, n in parts)
        resident = max_n * TILE_BYTES[ttnn.bfloat16] <= RESIDENT_BYTES
        x_depth = -(-max_n // BATCH) * BATCH if resident else 2 * BATCH
        self.cbs = [cb(CB_X, ttnn.bfloat16, x_depth), cb(CB_GAMMA, stats, 1), cb(CB_BETA, stats, 1),
                    cb(CB_SCALE, stats, 1), cb(CB_SHIFT, stats, 1), cb(CB_PART, ttnn.float32, 3),
                    cb(CB_GATHER, ttnn.float32, 3 * nt), cb(CB_MERGE, ttnn.float32, nt), cb(CB_MEAN, ttnn.float32, 1),
                    cb(CB_SS, stats, 2), cb(CB_OUT, ttnn.bfloat16, 2 * BATCH)]
        if residual is not None:
            self.cbs.append(cb(CB_RES, ttnn.bfloat16, 2 * BATCH))
        res = residual if residual is not None else x

        def logical(i):
            return i % grid.x, i // grid.x

        def noc_xy(i):
            c = device.worker_core_from_logical_core(ttnn.CoreCoord(*logical(i)))
            return [c.x, c.y]

        n_rows = part_rows(parts, rt, rows)
        weights = [f32_bits(nr / rows) for nr in n_rows]
        self.r_rt, self.w_rt, self.c_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        for col in range(ct):
            root = col * k_parts
            peers = [v for k in range(k_parts) for v in noc_xy(root + k)]
            for k, (r0, n) in enumerate(parts):
                cx, cy = logical(root + k)
                is_root = int(k == 0)
                last_rows = 32 if r0 + n < rt else rows - 32 * (rt - 1)
                self.r_rt[cx][cy] = [col, r0, n, ct, is_root, k_parts]
                self.w_rt[cx][cy] = [col, r0, n, ct, is_root, k_parts, k, *noc_xy(root)] + peers
                self.c_rt[cx][cy] = [n, last_rows, f32_bits(1.0 / n_rows[k]), is_root, k_parts, f32_bits(eps),
                                     f32_bits(slope or 0.0), weights[k]]
        self.reader_ct = ([CB_X, CB_RES, CB_GAMMA, CB_BETA, CB_GATHER, CB_SS, int(residual is not None),
                           TILE_BYTES[ttnn.bfloat16], TILE_BYTES[stats], TILE_BYTES[ttnn.float32], PARTS_PER_TILE, BATCH,
                           int(resident)]
                          + ttnn.TensorAccessorArgs(x).get_compile_time_args()
                          + ttnn.TensorAccessorArgs(gamma).get_compile_time_args()
                          + ttnn.TensorAccessorArgs(beta).get_compile_time_args()
                          + ttnn.TensorAccessorArgs(res).get_compile_time_args())
        # k_parts is a compile-time arg of the writer only for tt-metal's program cache: its hash covers core ranges,
        # CBs and compile-time args but not the per-core runtime-arg count, and the root writer's is 9 + 2 * K.
        self.writer_ct = ([CB_OUT, CB_PART, CB_GATHER, CB_SCALE, CB_SHIFT, CB_SS, TILE_BYTES[ttnn.bfloat16],
                           TILE_BYTES[ttnn.float32], TILE_BYTES[stats], PARTS_PER_TILE, BATCH, k_parts]
                          + ttnn.TensorAccessorArgs(out).get_compile_time_args())
        self.compute_ct = [CB_X, CB_RES, CB_GAMMA, CB_BETA, CB_SCALE, CB_SHIFT, CB_OUT, CB_PART, CB_GATHER, CB_SS,
                           int(residual is not None), int(slope is not None), PARTS_PER_TILE, CB_MERGE, CB_MEAN, BATCH,
                           int(resident)]
        self.cc = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (CB_GATHER, CB_MERGE, CB_MEAN) + ((CB_GAMMA, CB_BETA, CB_SS) if stats == ttnn.float32 else ()):
            modes[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        self.cc.unpack_to_dest_mode = modes
        self.sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=crs, initial_value=0) for i in (0, 1)]


def fused_instance_norm(x, gamma, beta, eps: float, slope: Optional[float], residual=None, defines=(),
                        max_parts: Optional[int] = None):
    """y = leaky(instance_norm(x) * gamma + beta + residual) over the rows of x, per channel column."""
    assert x.layout == ttnn.TILE_LAYOUT and x.dtype == ttnn.bfloat16, (x.layout, x.dtype)
    shape = list(x.shape)
    assert len(shape) == 4 and shape[0] == shape[1] == 1, shape
    assert beta.dtype == gamma.dtype and gamma.padded_shape[3] == x.padded_shape[3]
    if residual is not None:
        assert residual.dtype == ttnn.bfloat16 and list(residual.padded_shape) == list(x.padded_shape)
    for t in (x, gamma, beta) + ((residual,) if residual is not None else ()):
        # The cached plan's tensor accessor args hold for exactly this storage.
        assert t.layout == ttnn.TILE_LAYOUT and t.memory_config() == ttnn.DRAM_MEMORY_CONFIG, (t.layout, t.memory_config())
    device = x.device()
    out = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    key = (device.id(), tuple(x.padded_shape), shape[2], gamma.dtype, residual is not None, eps, slope, max_parts)
    plan = _PLANS.get(key)
    if plan is None:
        plan = _PLANS[key] = _Plan(device, x, gamma, beta, residual, out, eps, slope, max_parts)
    res = residual if residual is not None else x
    fp = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "norm_reader.cpp"), source_type=fp,
                                   core_ranges=plan.crs, compile_time_args=plan.reader_ct, runtime_args=plan.r_rt,
                                   common_runtime_args=[x.buffer_address(), gamma.buffer_address(), beta.buffer_address(),
                                                        res.buffer_address()],
                                   config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "norm_writer.cpp"), source_type=fp,
                                   core_ranges=plan.crs, compile_time_args=plan.writer_ct, runtime_args=plan.w_rt,
                                   common_runtime_args=[out.buffer_address()], config=ttnn.WriterConfigDescriptor())
    compute = ttnn.KernelDescriptor(kernel_source=os.path.join(_KDIR, "norm_compute.cpp"), source_type=fp,
                                    core_ranges=plan.crs, compile_time_args=plan.compute_ct, runtime_args=plan.c_rt,
                                    config=plan.cc, defines=list(defines))
    inputs = [x, gamma, beta] + ([residual] if residual is not None else [])
    prog = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=plan.sems, cbs=plan.cbs)
    return ttnn.generic_op(inputs + [out], prog)
