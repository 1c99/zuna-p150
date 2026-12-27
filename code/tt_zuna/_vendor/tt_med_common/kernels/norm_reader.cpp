// SPDX-License-Identifier: Apache-2.0
// Fused InstanceNorm reader. Buffer addresses are the common runtime args (they change every call; the per-core
// args do not). x is [1, 1, R, C] TILE interleaved with Ct tile columns. This core owns tile rows
// [r0, r0 + n) of tile column `col` (one part of K), read BATCH tiles in flight per batch. With RESIDENT the part is
// read once into a cb_x that holds all of it and compute takes every pass from there; otherwise it streams twice for
// the statistics and once more for the output pass. The column's root (part 0) also reads gamma and beta, zeroes
// row 0 of the packed statistics tiles in its cb_gather (the anchor of the root's column sums; parts write rows 1 and
// up) and, once all K parts have landed (sem 0 == K), hands them to compute. Every part then waits for the root's
// (scale, shift) in cb_ss (sem 1) and streams the residual, and without RESIDENT its tiles again, for the output.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_res = get_compile_time_arg_val(1);
constexpr uint32_t cb_gamma = get_compile_time_arg_val(2);
constexpr uint32_t cb_beta = get_compile_time_arg_val(3);
constexpr uint32_t cb_gather = get_compile_time_arg_val(4);
constexpr uint32_t cb_ss = get_compile_time_arg_val(5);
constexpr uint32_t HAS_RES = get_compile_time_arg_val(6);
constexpr uint32_t X_BYTES = get_compile_time_arg_val(7);
constexpr uint32_t GB_BYTES = get_compile_time_arg_val(8);
constexpr uint32_t GATHER_BYTES = get_compile_time_arg_val(9);
constexpr uint32_t PPT = get_compile_time_arg_val(10);
constexpr uint32_t BATCH = get_compile_time_arg_val(11);
constexpr uint32_t RESIDENT = get_compile_time_arg_val(12);
constexpr auto x_args = TensorAccessorArgs<13>();
constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
constexpr auto b_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
constexpr auto r_args = TensorAccessorArgs<b_args.next_compile_time_args_offset()>();

template <typename Acc>
FORCE_INLINE void read_one(uint32_t cb, const Acc& acc, uint32_t tile, uint32_t bytes) {
    cb_reserve_back(cb, 1);
    noc_async_read(acc.get_noc_addr(tile), get_write_ptr(cb), bytes);
    noc_async_read_barrier();
    cb_push_back(cb, 1);
}

template <typename Acc>
FORCE_INLINE void issue_reads(uint32_t cb, const Acc& acc, uint32_t first, uint32_t b, uint32_t col, uint32_t Ct) {
    uint32_t dst = get_write_ptr(cb);
    for (uint32_t i = 0; i < b; ++i, dst += X_BYTES) {
        noc_async_read(acc.get_noc_addr((first + i) * Ct + col), dst, X_BYTES);
    }
}

// Tile rows [r0, r0 + n) of column `col` into cb_x (with_x) and the residual into cb_res (with_res) in batches:
// BATCH reads in flight, one barrier per batch. Every push is BATCH pages, the tail padded, so a batch never wraps
// inside a CB whose depth is a multiple of BATCH.
template <bool with_x, bool with_res, typename AccX, typename AccR>
FORCE_INLINE void stream(const AccX& xa, const AccR& ra, uint32_t r0, uint32_t n, uint32_t col, uint32_t Ct) {
    for (uint32_t done = 0; done < n; done += BATCH) {
        const uint32_t b = (n - done < BATCH) ? n - done : BATCH;
        if constexpr (with_x) {
            cb_reserve_back(cb_x, BATCH);
            issue_reads(cb_x, xa, r0 + done, b, col, Ct);
        }
        if constexpr (with_res) {
            cb_reserve_back(cb_res, BATCH);
            issue_reads(cb_res, ra, r0 + done, b, col, Ct);
        }
        noc_async_read_barrier();
        if constexpr (with_x) {
            cb_push_back(cb_x, BATCH);
        }
        if constexpr (with_res) {
            cb_push_back(cb_res, BATCH);
        }
    }
}

FORCE_INLINE void wait_sem(uint32_t sem_id, uint32_t count) {
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_id));
    noc_semaphore_wait(sem, count);
    noc_semaphore_set(sem, 0);
}

// Row 0 of a 32 x 32 fp32 tile is the first 16 words of its faces 0 and 1 (face = 16 x 16 words).
FORCE_INLINE void zero_row0(uint32_t base, uint32_t ntiles) {
    constexpr uint32_t FACE_WORDS = GATHER_BYTES / 16;
    for (uint32_t t = 0; t < ntiles; ++t) {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base + t * GATHER_BYTES);
        for (uint32_t i = 0; i < 16; ++i) {
            p[i] = 0;
            p[FACE_WORDS + i] = 0;
        }
    }
}

void kernel_main() {
    const uint32_t x_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t g_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t b_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t r_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t col = get_arg_val<uint32_t>(0);
    const uint32_t r0 = get_arg_val<uint32_t>(1);
    const uint32_t n = get_arg_val<uint32_t>(2);
    const uint32_t Ct = get_arg_val<uint32_t>(3);
    const uint32_t is_root = get_arg_val<uint32_t>(4);
    const uint32_t K = get_arg_val<uint32_t>(5);
    const auto xa = TensorAccessor(x_args, x_addr, X_BYTES);
    const auto ga = TensorAccessor(g_args, g_addr, GB_BYTES);
    const auto ba = TensorAccessor(b_args, b_addr, GB_BYTES);
    const auto ra = TensorAccessor(r_args, r_addr, X_BYTES);
    stream<true, false>(xa, ra, r0, n, col, Ct);
    if constexpr (!RESIDENT) {
        stream<true, false>(xa, ra, r0, n, col, Ct);
    }
    if (is_root) {
        read_one(cb_gamma, ga, col, GB_BYTES);
        read_one(cb_beta, ba, col, GB_BYTES);
        const uint32_t ntiles = 3 * ((K + PPT - 1) / PPT);
        cb_reserve_back(cb_gather, ntiles);
        zero_row0(get_write_ptr(cb_gather), ntiles);
        wait_sem(0, K);
        cb_push_back(cb_gather, ntiles);
    }
    cb_reserve_back(cb_ss, 2);
    wait_sem(1, 1);
    cb_push_back(cb_ss, 2);
    stream<RESIDENT == 0, HAS_RES != 0>(xa, ra, r0, n, col, Ct);
}
