// SPDX-License-Identifier: Apache-2.0
// Fused InstanceNorm + affine + residual + LeakyReLU for one part (n tile rows) of one tile column, all math in
// fp32 DEST on the SFPU. x arrives in cb_x in batches of BATCH tiles (the tail padded): with RESIDENT the whole part
// stays in cb_x and every pass indexes it, otherwise each pass consumes a fresh stream.
//   pass 1: shifted sum over this part's valid rows (the two-pass statistics LLK skips the padding rows of the
//           column's last tile), mean_k = sum * (1/n_k)
//   pass 2: centred M2, var_k = M2 * (1/n_k); (mean_k, var_k, w_k) go to cb_part for the writer to send to the root
//   root:   the K parts' rows arrive packed in cb_gather, NT = ceil(K / PPT) fp32 tiles per quantity (mean, var, w),
//           part k in row 1 + k % PPT of tile k / PPT, row 0 zero. mean = sum_k w_k mean_k and
//           var = sum_k w_k (var_k + (mean_k - mean)^2) with w_k = n_k / R (Chan merge) are column sums of
//           elementwise products, staged through cb_merge; then scale = rsqrt(var + eps) * gamma,
//           shift = beta - mean * scale, to cb_scale / cb_shift
//   pass 3: (scale, shift) from cb_ss; y = x * scale + shift (row broadcast), + residual, LeakyReLU(slope)
// Defines (negative controls only): FUSED_NORM_SKIP_MEAN drops the mean from the shift; FUSED_NORM_SKIP_BETWEEN
// drops the between-part term (mean_k - mean)^2 from the merged variance.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/compute/welford.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/fill.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/relu.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/sfpu_binary_bcast.h"

constexpr uint32_t cb_x = get_compile_time_arg_val(0);
constexpr uint32_t cb_res = get_compile_time_arg_val(1);
constexpr uint32_t cb_gamma = get_compile_time_arg_val(2);
constexpr uint32_t cb_beta = get_compile_time_arg_val(3);
constexpr uint32_t cb_scale = get_compile_time_arg_val(4);
constexpr uint32_t cb_shift = get_compile_time_arg_val(5);
constexpr uint32_t cb_out = get_compile_time_arg_val(6);
constexpr uint32_t cb_part = get_compile_time_arg_val(7);
constexpr uint32_t cb_gather = get_compile_time_arg_val(8);
constexpr uint32_t cb_ss = get_compile_time_arg_val(9);
constexpr uint32_t HAS_RES = get_compile_time_arg_val(10);
constexpr uint32_t HAS_ACT = get_compile_time_arg_val(11);
constexpr uint32_t PPT = get_compile_time_arg_val(12);
constexpr uint32_t cb_merge = get_compile_time_arg_val(13);
constexpr uint32_t cb_mean = get_compile_time_arg_val(14);
constexpr uint32_t BATCH = get_compile_time_arg_val(15);
constexpr uint32_t RESIDENT = get_compile_time_arg_val(16);
constexpr uint32_t ARG_W = 7;
constexpr uint32_t ONE_BITS = 0x3f800000u, NEG_ONE_BITS = 0xbf800000u;

constexpr uint32_t D_X = 0, D_MEAN = 1, D_VAR = 2, D_AUX = 3;

FORCE_INLINE void load(uint32_t cb, uint32_t dst, uint32_t idx = 0) {
    cb_wait_front(cb, idx + 1);
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, idx, dst);
}

FORCE_INLINE uint32_t batch_len(uint32_t n, uint32_t done) {
    return (n - done < BATCH) ? n - done : BATCH;
}

// The x tiles of the batch starting at `done`: resident parts index the whole part, streams index the batch.
FORCE_INLINE void x_batch_wait(uint32_t done) {
    cb_wait_front(cb_x, RESIDENT ? done + BATCH : BATCH);
}

FORCE_INLINE uint32_t x_index(uint32_t done, uint32_t i) {
    return RESIDENT ? done + i : i;
}

FORCE_INLINE void x_batch_done() {
    if constexpr (!RESIDENT) {
        cb_pop_front(cb_x, BATCH);
    }
}

FORCE_INLINE void stats_pass(uint32_t pass, uint32_t n, uint32_t last_rows) {
    for (uint32_t done = 0; done < n; done += BATCH) {
        const uint32_t b = batch_len(n, done);
        x_batch_wait(done);
        for (uint32_t i = 0; i < b; ++i) {
            copy_tile(cb_x, x_index(done, i), D_X);
            const uint32_t r = done + i;
            const uint32_t rows = (r == n - 1) ? last_rows : 32;
            if (pass == 0) {
                if (r == 0) {
                    two_pass_stats_update_shifted_rows<TwoPassAccumulation::ShiftedSum, TwoPassAnchor::Initialise>(D_X, 0, rows);
                } else {
                    two_pass_stats_update_shifted_rows<TwoPassAccumulation::ShiftedSum>(D_X, 0, rows);
                }
            } else {
                two_pass_stats_update_rows(D_X, 0, rows);
            }
        }
        x_batch_done();
    }
}

// Row 0 of `dst` = the column sums of the NT packed tiles in cb_merge over their valid rows (row 0 and the parts'
// rows). Row 0 is zero, so the two-pass shifted sum anchored on it is a plain fp32 sum; dst + 1 is scratch.
FORCE_INLINE void column_sums(uint32_t NT, uint32_t K, uint32_t dst) {
    cb_wait_front(cb_merge, NT);
    reconfig_data_format_srca(cb_merge);
    copy_init(cb_merge);
    two_pass_stats_init_shifted();
    for (uint32_t t = 0; t < NT; ++t) {
        copy_tile(cb_merge, t, D_X);
        const uint32_t left = K - t * PPT;
        const uint32_t rows = 1 + (left < PPT ? left : PPT);
        if (t == 0) {
            two_pass_stats_update_shifted_rows<TwoPassAccumulation::ShiftedSum, TwoPassAnchor::Initialise>(D_X, 0, rows);
        } else {
            two_pass_stats_update_shifted_rows<TwoPassAccumulation::ShiftedSum>(D_X, 0, rows);
        }
    }
    two_pass_stats_finish_shifted_mean(ONE_BITS);
    two_pass_stats_finalize_to_row<true, true>(dst, ONE_BITS);
    cb_pop_front(cb_merge, NT);
}

FORCE_INLINE void pack_merge_tile(uint32_t t) {
    tile_regs_commit();
    tile_regs_wait();
    pack_tile<true>(D_X, cb_merge, t);
    tile_regs_release();
}

// D_MEAN = sum_k w_k mean_k and D_VAR = sum_k w_k (var_k + (mean_k - mean)^2) from the packed rows in cb_gather;
// the mean waits in cb_mean between the two column sums. Leaves the mean in D_MEAN and the variance in D_VAR, DEST
// acquired.
FORCE_INLINE void merge_parts(uint32_t K) {
    const uint32_t NT = (K + PPT - 1) / PPT;
    cb_wait_front(cb_gather, 3 * NT);
    cb_reserve_back(cb_merge, NT);
    pack_reconfig_data_format(cb_merge);
    for (uint32_t t = 0; t < NT; ++t) {
        tile_regs_acquire();
        load(cb_gather, D_X, t);
        load(cb_gather, D_AUX, 2 * NT + t);
        mul_binary_tile_init();
        mul_binary_tile(D_X, D_AUX, D_X);
        pack_merge_tile(t);
    }
    cb_push_back(cb_merge, NT);
    tile_regs_acquire();
    column_sums(NT, K, D_MEAN);
    tile_regs_commit();
    cb_reserve_back(cb_mean, 1);
    tile_regs_wait();
    pack_reconfig_data_format(cb_mean);
    pack_tile(D_MEAN, cb_mean);
    tile_regs_release();
    cb_push_back(cb_mean, 1);

    cb_reserve_back(cb_merge, NT);
    pack_reconfig_data_format(cb_merge);
    for (uint32_t t = 0; t < NT; ++t) {
        tile_regs_acquire();
        load(cb_mean, D_MEAN);
        load(cb_gather, D_X, t);
        binop_with_scalar_tile_init();
        mul_unary_tile(D_X, NEG_ONE_BITS);
        sfpu_add_bcast_row_init();
        sfpu_add_bcast_row(D_X, D_MEAN);
        mul_binary_tile_init();
        mul_binary_tile(D_X, D_X, D_X);
#ifdef FUSED_NORM_SKIP_BETWEEN
        fill_tile_init();
        fill_tile(D_X, 0.0f);
#endif
        load(cb_gather, D_AUX, NT + t);
        add_binary_tile_init();
        add_binary_tile(D_X, D_AUX, D_X);
        load(cb_gather, D_AUX, 2 * NT + t);
        mul_binary_tile_init();
        mul_binary_tile(D_X, D_AUX, D_X);
        pack_merge_tile(t);
    }
    cb_push_back(cb_merge, NT);
    cb_pop_front(cb_gather, 3 * NT);
    tile_regs_acquire();
    column_sums(NT, K, D_VAR);
    load(cb_mean, D_MEAN);
    cb_pop_front(cb_mean, 1);
}

void kernel_main() {
    const uint32_t n = get_arg_val<uint32_t>(0);
    const uint32_t last_rows = get_arg_val<uint32_t>(1);
    const uint32_t recip_bits = get_arg_val<uint32_t>(2);
    const uint32_t is_root = get_arg_val<uint32_t>(3);
    const uint32_t K = get_arg_val<uint32_t>(4);
    const uint32_t eps_bits = get_arg_val<uint32_t>(5);
    const uint32_t slope_bits = get_arg_val<uint32_t>(6);
    const uint32_t w_bits = get_arg_val<uint32_t>(ARG_W);

    compute_kernel_hw_startup(cb_x, cb_out);
    // copy_init before the statistics init and not inside the passes: the two-pass LLK owns the address modes.
    reconfig_data_format_srca(cb_x);
    copy_init(cb_x);
    tile_regs_acquire();
    fill_tile_init();
    fill_tile(D_MEAN, 0.0f);
    fill_tile(D_VAR, 0.0f);
    two_pass_stats_init_shifted();
    stats_pass(0, n, last_rows);
    two_pass_stats_finish_shifted_mean(recip_bits);
    stats_pass(1, n, last_rows);
    two_pass_stats_finalize_to_row<true, true>(D_MEAN, recip_bits);
    fill_tile_init();
    fill_tile_bitcast(D_AUX, w_bits);
    tile_regs_commit();
    cb_reserve_back(cb_part, 3);
    tile_regs_wait();
    pack_reconfig_data_format(cb_part);
    pack_tile(D_MEAN, cb_part);
    pack_tile(D_VAR, cb_part);
    pack_tile(D_AUX, cb_part);
    tile_regs_release();
    cb_push_back(cb_part, 3);

    if (is_root) {
        merge_parts(K);
        binop_with_scalar_tile_init();
        add_unary_tile(D_VAR, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(D_VAR);
        load(cb_gamma, D_X);
        cb_pop_front(cb_gamma, 1);
        mul_binary_tile_init();
        mul_binary_tile(D_VAR, D_X, D_VAR);
#ifndef FUSED_NORM_SKIP_MEAN
        mul_binary_tile(D_MEAN, D_VAR, D_MEAN);
#else
        fill_tile_init();
        fill_tile(D_MEAN, 0.0f);
#endif
        load(cb_beta, D_X);
        cb_pop_front(cb_beta, 1);
        sub_binary_tile_init();
        sub_binary_tile(D_X, D_MEAN, D_X);
        tile_regs_commit();
        cb_reserve_back(cb_scale, 1);
        cb_reserve_back(cb_shift, 1);
        tile_regs_wait();
        pack_reconfig_data_format(cb_scale);
        pack_tile(D_VAR, cb_scale);
        pack_tile(D_X, cb_shift);
        tile_regs_release();
        cb_push_back(cb_scale, 1);
        cb_push_back(cb_shift, 1);
    }

    pack_reconfig_data_format(cb_out);
    for (uint32_t done = 0; done < n; done += BATCH) {
        const uint32_t b = batch_len(n, done);
        x_batch_wait(done);
        if constexpr (HAS_RES) {
            cb_wait_front(cb_res, BATCH);
        }
        cb_reserve_back(cb_out, BATCH);
        for (uint32_t i = 0; i < b; ++i) {
            tile_regs_acquire();
            load(cb_x, D_X, x_index(done, i));
            load(cb_ss, D_MEAN, 0);
            load(cb_ss, D_VAR, 1);
            sfpu_mul_bcast_row_init();
            sfpu_mul_bcast_row(D_X, D_MEAN);
            sfpu_add_bcast_row_init();
            sfpu_add_bcast_row(D_X, D_VAR);
            if constexpr (HAS_RES) {
                load(cb_res, D_AUX, i);
                add_binary_tile_init();
                add_binary_tile(D_X, D_AUX, D_X);
            }
            if constexpr (HAS_ACT) {
                leaky_relu_tile_init();
                leaky_relu_tile(D_X, slope_bits);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile<true>(D_X, cb_out, i);
            tile_regs_release();
        }
        x_batch_done();
        if constexpr (HAS_RES) {
            cb_pop_front(cb_res, BATCH);
        }
        cb_push_back(cb_out, BATCH);
    }
    if constexpr (RESIDENT) {
        cb_pop_front(cb_x, ((n + BATCH - 1) / BATCH) * BATCH);
    }
    cb_pop_front(cb_ss, 2);
}
