// tests/core/photon_isa_parity_test.cpp - Deduplicated multi-tier 0.000 ULP kernel parity expansion
// covering:
//   Leg A: Exact-dyadic 3-tier cross-contract 0.000 ULP identity (Zen 5 AVX-512 == AVX2 == AVX1 ==
//          Scalar Arith::Generic == ggml-cpu) with runtime-asserted < 2^24 exact-FP32 bound across
//          Gate+Up {16, 17, 18, 21, 22} and Down {20, 6, 42}.
//   Leg B: New fused AVX-512 types {16, 17} + superblock/tile boundaries (nb=1, 16, 17; nt=1, 4,
//          8, 9, 16, 17; odd/singleton spans) + degenerate numeric edges (0.000 ULP within Arith::Avx2).
//   Leg C: Forced-scalar fallback (STRATA_FORCE_ISA=sse) dispatch proof for native_gu_rows and
//          native_down_rows under both STRATA_OWN_CPU_QUANT=ON and OFF.
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx1.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"

#if defined(STRATA_OWN_CPU_QUANT)
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"
#endif

#include "ggml-cpu.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace cpu = strata::kernels::cpu;
#if defined(STRATA_OWN_CPU_QUANT)
namespace sq = strata::quant;
#endif

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                                    \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                       \
            ++g_fail;                                                                                  \
        }                                                                                              \
    } while (0)

constexpr float kSentinel = -777.25f;

// Exact byte-level layouts of ggml's block_q8_K (292 B) and block_q8_0 (34 B).
struct RawQ8K {
    float d;
    int8_t qs[256];
    int16_t bsums[16];
};
static_assert(sizeof(RawQ8K) == 292, "RawQ8K must match block_q8_K");

#pragma pack(push, 1)
struct RawQ80 {
    uint16_t d;
    int8_t qs[32];
};
#pragma pack(pop)
static_assert(sizeof(RawQ80) == 34, "RawQ80 must match block_q8_0");

uint32_t next_rnd(uint32_t& seed) noexcept {
    seed = seed * 1664525u + 1013904223u;
    return seed >> 8;
}

inline float swiglu(float g, float u) noexcept {
    return (g / (1.0f + std::exp(-g))) * u;
}

inline bool bits_equal(float a, float b) noexcept {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

void write_u16_le(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = (uint8_t) (v & 0xffu);
    dst[1] = (uint8_t) (v >> 8);
}

void fill_dyadic_q8k(std::vector<uint8_t>& buf, int n, uint32_t& seed, int& max_abs_q8_out) {
    const int nb = n / 256;
    buf.assign((size_t) nb * sizeof(RawQ8K), 0);
    int max_abs = 0;
    for (int b = 0; b < nb; ++b) {
        RawQ8K blk{};
        blk.d = 1.0f;
        for (int j = 0; j < 256; ++j) {
            const int v = (int) (next_rnd(seed) % 5u) - 2;  // [-2, 2]
            blk.qs[j] = (int8_t) v;
            max_abs = std::max(max_abs, std::abs(v));
        }
        for (int k = 0; k < 16; ++k) {
            int s = 0;
            for (int j = 0; j < 16; ++j) s += (int) blk.qs[k * 16 + j];
            blk.bsums[k] = (int16_t) s;
        }
        std::memcpy(buf.data() + (size_t) b * sizeof(RawQ8K), &blk, sizeof(RawQ8K));
    }
    max_abs_q8_out = max_abs;
}

void fill_dyadic_q80(std::vector<uint8_t>& buf, int n, uint32_t& seed, int& max_abs_q8_out) {
    const int nb = n / 32;
    buf.assign((size_t) nb * sizeof(RawQ80), 0);
    int max_abs = 0;
    for (int b = 0; b < nb; ++b) {
        RawQ80 blk{};
        blk.d = 0x3C00u;  // +1.0 in IEEE 754 FP16
        for (int j = 0; j < 32; ++j) {
            const int v = (int) (next_rnd(seed) % 5u) - 2;  // [-2, 2]
            blk.qs[j] = (int8_t) v;
            max_abs = std::max(max_abs, std::abs(v));
        }
        std::memcpy(buf.data() + (size_t) b * sizeof(RawQ80), &blk, sizeof(RawQ80));
    }
    max_abs_q8_out = max_abs;
}

void fill_saturated_q8k(std::vector<uint8_t>& buf, int n, uint32_t& seed) {
    const int nb = n / 256;
    buf.assign((size_t) nb * sizeof(RawQ8K), 0);
    for (int b = 0; b < nb; ++b) {
        RawQ8K blk{};
        blk.d = 0.015625f;  // 2^-6 exact dyadic scale keeping SwiGLU finite
        for (int j = 0; j < 256; ++j) {
            blk.qs[j] = (int8_t) ((next_rnd(seed) & 1u) ? 127 : -127);
        }
        for (int k = 0; k < 16; ++k) {
            int s = 0;
            for (int j = 0; j < 16; ++j) s += (int) blk.qs[k * 16 + j];
            blk.bsums[k] = (int16_t) s;
        }
        std::memcpy(buf.data() + (size_t) b * sizeof(RawQ8K), &blk, sizeof(RawQ8K));
    }
}

void fill_zero_q8k(std::vector<uint8_t>& buf, int n) {
    const int nb = n / 256;
    buf.assign((size_t) nb * sizeof(RawQ8K), 0);
}

// -----------------------------------------------------------------------------
// Leg A: Exact-Dyadic 3-Tier Cross-Contract 0.000 ULP Identity
// -----------------------------------------------------------------------------
void run_leg_a_exact_dyadic() {
    std::printf("[Leg A] Exact-dyadic 3-tier cross-contract 0.000 ULP identity\n");
    constexpr int gu_types[] = {16, 17, 18, 21, 22};
    constexpr int gu_ns[] = {256, 512, 2560};
    constexpr int down_types[] = {20, 6, 42};
    constexpr int down_ns[] = {64, 640};
    constexpr int rows = 16;
    constexpr int nt = 4;

    const bool avx512 = cpu::cpu_avx512_ok();
    const bool avx2 = cpu::cpu_avx2_ok();
    const bool avx1 = cpu::cpu_avx1_ok();

    // A1: Gate+Up types {16, 17, 18, 21, 22}
    for (const int type : gu_types) {
        const ggml_type_traits_cpu* tr_ggml = ggml_get_type_traits_cpu((ggml_type) type);
        CHECK(tr_ggml != nullptr && tr_ggml->vec_dot != nullptr);
#if defined(STRATA_OWN_CPU_QUANT)
        const sq::DotKernel* k_scalar = sq::dot_kernel((sq::Type) type, sq::Arith::Generic, sq::Isa::Scalar);
        const sq::DotKernel* k_avx2 = avx2 ? sq::dot_kernel((sq::Type) type, sq::Arith::Avx2, sq::Isa::Avx2) : nullptr;
        CHECK(k_scalar != nullptr && k_scalar->fn != nullptr);
        if (avx2) CHECK(k_avx2 != nullptr && k_avx2->fn != nullptr);
#endif

        for (const int n : gu_ns) {
            uint32_t seed = 0xA1000000u ^ ((uint32_t) type * 131u) ^ (uint32_t) n;
            const size_t rb = ggml_row_size((ggml_type) type, n);
            const int nb = n / 256;
            const size_t bb = rb / (size_t) nb;
            const size_t up_off = (size_t) rows * rb;

            std::vector<uint8_t> blob(2 * up_off, 0);
            for (size_t i = 0; i < blob.size(); ++i) blob[i] = (uint8_t) next_rnd(seed);

            // Power-of-two FP16 block scales:
            //   n == 2560 -> {|d| = 1.0} so finest step is 1.0 (unit_mult = 1)
            //   n in {256, 512} -> mixed {|d| in {0.5, 1.0}} so finest step is 0.5 (unit_mult in {1, 2})
            const bool mixed_half = (n < 2560);
            const uint16_t scales_full[2] = {0x3C00u, 0xBC00u};
            const uint16_t scales_mixed[3] = {0x3800u, 0x3C00u, 0xBC00u};

            std::vector<int> row_unit_sum((size_t) (2 * rows), 0);
            for (int r = 0; r < 2 * rows; ++r) {
                int usum = 0;
                for (int k = 0; k < nb; ++k) {
                    const uint16_t d_fp16 = mixed_half
                        ? scales_mixed[(r * 7 + k * 3) % 3]
                        : scales_full[(r + k) & 1];
                    write_u16_le(&blob[(size_t) r * rb + (size_t) k * bb], d_fp16);
                    const int unit_mult = mixed_half ? ((d_fp16 == 0x3800u) ? 1 : 2) : 1;
                    usum += unit_mult;
                }
                row_unit_sum[(size_t) r] = usum;
            }

            std::vector<std::vector<uint8_t>> act(nt);
            const void* ap[nt];
            int max_abs_q8[nt];
            for (int t = 0; t < nt; ++t) {
                fill_dyadic_q8k(act[(size_t) t], n, seed, max_abs_q8[t]);
                ap[t] = act[(size_t) t].data();
            }

            // Runtime-asserted < 2^24 exact-FP32 bound for EVERY (row, token) pair.
            // Max grid byte <= 64, max sub-block scale ls = 31, block size = 256.
            for (int r = 0; r < 2 * rows; ++r) {
                for (int t = 0; t < nt; ++t) {
                    const int64_t max_abs_units =
                        (int64_t) row_unit_sum[(size_t) r] * 256LL * 64LL * 31LL * (int64_t) max_abs_q8[t];
                    CHECK(max_abs_units < (1LL << 24));
                }
            }

            // Compute Scalar Arith::Generic reference and check ggml-cpu + dot_kernel(Avx2).
            std::vector<float> ref_g((size_t) nt * rows, 0.0f);
            std::vector<float> ref_u((size_t) nt * rows, 0.0f);
            std::vector<float> ref_ff((size_t) nt * rows, 0.0f);
            for (int t = 0; t < nt; ++t) {
                for (int r = 0; r < rows; ++r) {
                    const uint8_t* wg = blob.data() + (size_t) r * rb;
                    const uint8_t* wu = blob.data() + up_off + (size_t) r * rb;
                    float g_gg = 0.0f, u_gg = 0.0f;
                    tr_ggml->vec_dot(n, &g_gg, 0, wg, 0, ap[t], 0, 1);
                    tr_ggml->vec_dot(n, &u_gg, 0, wu, 0, ap[t], 0, 1);

#if defined(STRATA_OWN_CPU_QUANT)
                    float g_sc = 0.0f, u_sc = 0.0f;
                    k_scalar->fn(n, &g_sc, wg, ap[t]);
                    k_scalar->fn(n, &u_sc, wu, ap[t]);
                    CHECK(bits_equal(g_sc, g_gg));
                    CHECK(bits_equal(u_sc, u_gg));
                    if (avx2) {
                        float g_a2 = 0.0f, u_a2 = 0.0f;
                        k_avx2->fn(n, &g_a2, wg, ap[t]);
                        k_avx2->fn(n, &u_a2, wu, ap[t]);
                        CHECK(bits_equal(g_sc, g_a2));
                        CHECK(bits_equal(u_sc, u_a2));
                    }
                    ref_g[(size_t) t * rows + r] = g_sc;
                    ref_u[(size_t) t * rows + r] = u_sc;
                    ref_ff[(size_t) t * rows + r] = swiglu(g_sc, u_sc);
#else
                    ref_g[(size_t) t * rows + r] = g_gg;
                    ref_u[(size_t) t * rows + r] = u_gg;
                    ref_ff[(size_t) t * rows + r] = swiglu(g_gg, u_gg);
#endif
                }
            }

            // AVX2 row kernels: iq256x_rows + iq256_gu_rows_exact_one
            if (avx2) {
                std::vector<float> got_g((size_t) nt * rows, kSentinel);
                std::vector<float> got_u((size_t) nt * rows, kSentinel);
                float* gp[nt];
                float* up[nt];
                for (int t = 0; t < nt; ++t) {
                    gp[t] = got_g.data() + (size_t) t * rows;
                    up[t] = got_u.data() + (size_t) t * rows;
                }
                CHECK(cpu::iq256x_supported(type));
                cpu::iq256x_rows(type, blob.data(), rb, n, ap, nt, gp, 0, rows);
                cpu::iq256x_rows(type, blob.data() + up_off, rb, n, ap, nt, up, 0, rows);
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < rows; ++r) {
                        CHECK(bits_equal(got_g[(size_t) t * rows + r], ref_g[(size_t) t * rows + r]));
                        CHECK(bits_equal(got_u[(size_t) t * rows + r], ref_u[(size_t) t * rows + r]));
                    }
                    std::vector<float> got_one(rows, kSentinel);
                    cpu::iq256_gu_rows_exact_one(type, blob.data(), rb, up_off, n, ap[t], got_one.data(), 0, rows);
                    for (int r = 0; r < rows; ++r) {
                        CHECK(bits_equal(got_one[(size_t) r], ref_ff[(size_t) t * rows + r]));
                    }
                }
            }

            // AVX1 row kernel: iq128_gu_rows (types 18, 21, 22)
            if (avx1 && cpu::iq128_supported(type)) {
                std::vector<float> got_ff((size_t) nt * rows, kSentinel);
                float* fp[nt];
                for (int t = 0; t < nt; ++t) fp[t] = got_ff.data() + (size_t) t * rows;
                cpu::iq128_gu_rows(type, blob.data(), rb, up_off, n, ap, nt, fp, 0, rows);
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < rows; ++r) {
                        CHECK(bits_equal(got_ff[(size_t) t * rows + r], ref_ff[(size_t) t * rows + r]));
                    }
                }
            }

            // AVX-512 row kernels: iq512_fused_gu_rows (all 5 types) + iq512_reference_gu_rows (18, 21, 22)
            if (avx512 && cpu::iq512f_supported(type)) {
                std::vector<float> got_ff((size_t) nt * rows, kSentinel);
                float* fp[nt];
                for (int t = 0; t < nt; ++t) fp[t] = got_ff.data() + (size_t) t * rows;
                cpu::iq512_fused_gu_rows(type, blob.data(), rb, up_off, n, ap, nt, fp, 0, rows);
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < rows; ++r) {
                        CHECK(bits_equal(got_ff[(size_t) t * rows + r], ref_ff[(size_t) t * rows + r]));
                    }
                }
                if (type == 18 || type == 21 || type == 22) {
                    std::fill(got_ff.begin(), got_ff.end(), kSentinel);
                    cpu::iq512_reference_gu_rows(type, blob.data(), rb, up_off, n, ap, nt, fp, 0, rows);
                    for (int t = 0; t < nt; ++t) {
                        for (int r = 0; r < rows; ++r) {
                            CHECK(bits_equal(got_ff[(size_t) t * rows + r], ref_ff[(size_t) t * rows + r]));
                        }
                    }
                }
            }
        }
    }

    // A2: Down types {20 (IQ4_NL), 6 (Q5_0), 42 (Q2_0)} at n in {64, 640}
    for (const int type : down_types) {
        const ggml_type_traits_cpu* tr_ggml = ggml_get_type_traits_cpu((ggml_type) type);
        CHECK(tr_ggml != nullptr && tr_ggml->vec_dot != nullptr);
#if defined(STRATA_OWN_CPU_QUANT)
        const sq::DotKernel* k_scalar = sq::dot_kernel((sq::Type) type, sq::Arith::Generic, sq::Isa::Scalar);
        const sq::DotKernel* k_avx2 = avx2 ? sq::dot_kernel((sq::Type) type, sq::Arith::Avx2, sq::Isa::Avx2) : nullptr;
        CHECK(k_scalar != nullptr && k_scalar->fn != nullptr);
        if (avx2) CHECK(k_avx2 != nullptr && k_avx2->fn != nullptr);
#endif
        const int blck = (int) ggml_blck_size((ggml_type) type);
        const int max_w = (type == 20) ? 127 : ((type == 6) ? 16 : 2);

        for (const int n : down_ns) {
            uint32_t seed = 0xA2000000u ^ ((uint32_t) type * 199u) ^ (uint32_t) n;
            const size_t rb = ggml_row_size((ggml_type) type, n);
            const int nb = n / blck;
            const size_t bb = rb / (size_t) nb;

            std::vector<uint8_t> w((size_t) rows * rb, 0);
            for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t) next_rnd(seed);

            const uint16_t scales_mixed[3] = {0x3800u, 0x3C00u, 0xBC00u};
            std::vector<int> row_unit_sum((size_t) rows, 0);
            for (int r = 0; r < rows; ++r) {
                int usum = 0;
                for (int k = 0; k < nb; ++k) {
                    const uint16_t d_fp16 = scales_mixed[(r * 5 + k * 3) % 3];
                    write_u16_le(&w[(size_t) r * rb + (size_t) k * bb], d_fp16);
                    usum += (d_fp16 == 0x3800u) ? 1 : 2;
                }
                row_unit_sum[(size_t) r] = usum;
            }

            std::vector<std::vector<uint8_t>> hq(nt);
            const void* hp[nt];
            int max_abs_q8[nt];
            for (int t = 0; t < nt; ++t) {
                fill_dyadic_q80(hq[(size_t) t], n, seed, max_abs_q8[t]);
                hp[t] = hq[(size_t) t].data();
            }

            // Runtime-asserted < 2^24 exact-FP32 bound for every Down (row, token) pair.
            for (int r = 0; r < rows; ++r) {
                for (int t = 0; t < nt; ++t) {
                    const int64_t max_abs_units =
                        (int64_t) row_unit_sum[(size_t) r] * (int64_t) blck * (int64_t) max_w * (int64_t) max_abs_q8[t];
                    CHECK(max_abs_units < (1LL << 24));
                }
            }

            std::vector<float> ref((size_t) nt * rows, 0.0f);
            for (int t = 0; t < nt; ++t) {
                for (int r = 0; r < rows; ++r) {
                    const uint8_t* wr = w.data() + (size_t) r * rb;
                    float v_gg = 0.0f;
                    tr_ggml->vec_dot(n, &v_gg, 0, wr, 0, hp[t], 0, 1);
#if defined(STRATA_OWN_CPU_QUANT)
                    float v_sc = 0.0f;
                    k_scalar->fn(n, &v_sc, wr, hp[t]);
                    CHECK(bits_equal(v_sc, v_gg));
                    if (avx2) {
                        float v_a2 = 0.0f;
                        k_avx2->fn(n, &v_a2, wr, hp[t]);
                        CHECK(bits_equal(v_sc, v_a2));
                    }
                    ref[(size_t) t * rows + r] = v_sc;
#else
                    ref[(size_t) t * rows + r] = v_gg;
#endif
                }
            }

            if (avx2 && type == 20) {
                std::vector<float> got((size_t) nt * rows, kSentinel);
                float* op[nt];
                for (int t = 0; t < nt; ++t) op[t] = got.data() + (size_t) t * rows;
                cpu::iq4nl_reference_rows(w.data(), rb, n, hp, nt, op, 0, rows);
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < rows; ++r) CHECK(bits_equal(got[(size_t) t * rows + r], ref[(size_t) t * rows + r]));
                }
            }

            if (avx1 && cpu::iq128_down_supported(type)) {
                std::vector<float> got((size_t) nt * rows, kSentinel);
                float* op[nt];
                for (int t = 0; t < nt; ++t) op[t] = got.data() + (size_t) t * rows;
                cpu::iq128_down_rows(type, w.data(), rb, n, hp, nt, op, 0, rows);
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < rows; ++r) CHECK(bits_equal(got[(size_t) t * rows + r], ref[(size_t) t * rows + r]));
                }
            }

            if (avx512 && type == 6) {
                std::vector<float> got((size_t) nt * rows, kSentinel);
                float* op[nt];
                for (int t = 0; t < nt; ++t) op[t] = got.data() + (size_t) t * rows;
                cpu::q50_512_down_rows(w.data(), rb, n, hp, nt, op, 0, rows);
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < rows; ++r) CHECK(bits_equal(got[(size_t) t * rows + r], ref[(size_t) t * rows + r]));
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Leg B: New Fused Types {16, 17}, Superblock/Tile Boundaries & Degenerate Edges
// -----------------------------------------------------------------------------
void run_leg_b_boundaries_and_edges() {
    const bool ggml_avx2 =
#if defined(STRATA_TEST_GGML_WITHOUT_AVX2)
        false;
#else
        (ggml_cpu_has_avx2() != 0 && ggml_cpu_has_fma() != 0);
#endif
    if (!cpu::cpu_avx512_ok() || !cpu::pq::flavour_avx2()) {
        std::printf("[Leg B] SKIPPED (requires cpu_avx512_ok() && pq::flavour_avx2())\n");
        return;
    }
#if !defined(STRATA_OWN_CPU_QUANT)
    if (!ggml_avx2) {
        std::printf("[Leg B] SKIPPED (linked ggml-cpu lacks AVX2/FMA)\n");
        return;
    }
#endif
    if (!ggml_avx2) {
        std::printf("[Leg B] note: linked ggml-cpu lacks AVX2/FMA (STRATA_ISA_FLOOR build); "
                    "verifying iq512_fused_gu_rows against strata::quant Arith::Avx2\n");
    }
    std::printf("[Leg B] Fused types {16,17,18,21,22}, nb={1,16,17}, nt={1,4,8,9,16,17}, spans & degenerate edges\n");

    constexpr int types[] = {16, 17, 18, 21, 22};
    constexpr int ns[] = {256, 4096, 4352};  // nb = 1, 16 (ASM limit), 17 (C++ fallback)
    constexpr int widths[] = {1, 4, 8, 9, 16, 17};
    constexpr int nt_max = 17;
    constexpr int rows = 64;
    constexpr std::pair<int, int> spans[] = {
        {0, 1},
        {1, 2},
        {0, 3},
        {1, 34},
        {31, 64},
    };

    const ggml_type_traits_cpu* q8k_ggml = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    CHECK(q8k_ggml != nullptr && q8k_ggml->from_float != nullptr);

    // B1: Boundary sweep across types, nb={1,16,17}, nt={1,4,8,9,16,17}, spans
    for (const int type : types) {
        CHECK(cpu::iq512f_supported(type));
        const ggml_type_traits_cpu* tr_ggml = ggml_get_type_traits_cpu((ggml_type) type);
        CHECK(tr_ggml != nullptr && tr_ggml->vec_dot != nullptr);
#if defined(STRATA_OWN_CPU_QUANT)
        const sq::DotKernel* k_avx2 = sq::dot_kernel((sq::Type) type, sq::Arith::Avx2);
        CHECK(k_avx2 != nullptr && k_avx2->fn != nullptr);
#endif

        for (const int n : ns) {
            uint32_t seed = 0xB1000000u ^ ((uint32_t) type * 409u) ^ (uint32_t) n;
            const size_t rb = ggml_row_size((ggml_type) type, n);
            const size_t nb = (size_t) n / 256;
            const size_t bb = rb / nb;
            const size_t up_off = (size_t) rows * rb;

            std::vector<uint8_t> blob(2 * up_off, 0);
            for (size_t i = 0; i < blob.size(); ++i) blob[i] = (uint8_t) next_rnd(seed);
            for (int r = 0; r < 2 * rows; ++r) {
                for (size_t k = 0; k < nb; ++k) {
                    const uint16_t d_fp16 = (uint16_t) (0x2c00u + (((unsigned) r * 31u + (unsigned) k * 13u) & 0x07ffu));
                    write_u16_le(&blob[(size_t) r * rb + k * bb], d_fp16);
                }
            }

            const size_t ab = ggml_row_size(GGML_TYPE_Q8_K, n);
            std::vector<std::vector<uint8_t>> act(nt_max, std::vector<uint8_t>(ab));
            const void* ap[nt_max];
            for (int t = 0; t < nt_max; ++t) {
                std::vector<float> x((size_t) n);
                for (int i = 0; i < n; ++i) {
                    x[(size_t) i] = ((float) (next_rnd(seed) % 2001u) - 1000.0f) * 0.001f * (1.0f + 0.0625f * (float) t);
                }
                q8k_ggml->from_float(x.data(), act[(size_t) t].data(), n);
                ap[t] = act[(size_t) t].data();
            }

            std::vector<float> ref((size_t) nt_max * rows, 0.0f);
            for (int t = 0; t < nt_max; ++t) {
                for (int r = 0; r < rows; ++r) {
                    const uint8_t* wg = blob.data() + (size_t) r * rb;
                    const uint8_t* wu = blob.data() + up_off + (size_t) r * rb;
#if defined(STRATA_OWN_CPU_QUANT)
                    float g_a2 = 0.0f, u_a2 = 0.0f;
                    k_avx2->fn(n, &g_a2, wg, ap[t]);
                    k_avx2->fn(n, &u_a2, wu, ap[t]);
                    if (ggml_avx2) {
                        float g_gg = 0.0f, u_gg = 0.0f;
                        tr_ggml->vec_dot(n, &g_gg, 0, wg, 0, ap[t], 0, 1);
                        tr_ggml->vec_dot(n, &u_gg, 0, wu, 0, ap[t], 0, 1);
                        CHECK(bits_equal(g_gg, g_a2));
                        CHECK(bits_equal(u_gg, u_a2));
                    }
                    ref[(size_t) t * rows + r] = swiglu(g_a2, u_a2);
#else
                    float g_gg = 0.0f, u_gg = 0.0f;
                    tr_ggml->vec_dot(n, &g_gg, 0, wg, 0, ap[t], 0, 1);
                    tr_ggml->vec_dot(n, &u_gg, 0, wu, 0, ap[t], 0, 1);
                    ref[(size_t) t * rows + r] = swiglu(g_gg, u_gg);
#endif
                }
            }

            for (const int nt : widths) {
                for (const auto& [r0, r1] : spans) {
                    std::vector<float> got((size_t) nt * rows, kSentinel);
                    float* fp[nt_max];
                    for (int t = 0; t < nt; ++t) fp[t] = got.data() + (size_t) t * rows;
                    cpu::iq512_fused_gu_rows(type, blob.data(), rb, up_off, n, ap, nt, fp, r0, r1);
                    for (int t = 0; t < nt; ++t) {
                        for (int r = 0; r < rows; ++r) {
                            const float actual = got[(size_t) t * rows + r];
                            const float expected = (r >= r0 && r < r1) ? ref[(size_t) t * rows + r] : kSentinel;
                            if (!bits_equal(actual, expected)) {
                                std::fprintf(stderr,
                                             "FAIL Leg B: type=%d n=%d nt=%d span=[%d,%d) t=%d r=%d got=%.9g want=%.9g\n",
                                             type, n, nt, r0, r1, t, r, (double) actual, (double) expected);
                                ++g_fail;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    // B2: Degenerate numeric edges at n in {256, 2560} across all 5 fused types
    constexpr int edge_ns[] = {256, 2560};
    constexpr int edge_rows = 8;
    constexpr int edge_widths[] = {1, 4, 8};
    enum class EdgeCase { ZeroAct, ZeroScale, NegScale, SatAct };
    constexpr EdgeCase edges[] = {EdgeCase::ZeroAct, EdgeCase::ZeroScale, EdgeCase::NegScale, EdgeCase::SatAct};

    for (const int type : types) {
        const ggml_type_traits_cpu* tr_ggml = ggml_get_type_traits_cpu((ggml_type) type);
#if defined(STRATA_OWN_CPU_QUANT)
        const sq::DotKernel* k_avx2 = sq::dot_kernel((sq::Type) type, sq::Arith::Avx2);
#endif
        for (const int n : edge_ns) {
            const size_t rb = ggml_row_size((ggml_type) type, n);
            const size_t nb = (size_t) n / 256;
            const size_t bb = rb / nb;
            const size_t up_off = (size_t) edge_rows * rb;

            for (const EdgeCase ec : edges) {
                uint32_t seed = 0xB2000000u ^ ((uint32_t) type * 73u) ^ (uint32_t) n ^ ((uint32_t) ec * 17u);
                std::vector<uint8_t> blob(2 * up_off, 0);
                for (size_t i = 0; i < blob.size(); ++i) blob[i] = (uint8_t) next_rnd(seed);

                for (int r = 0; r < 2 * edge_rows; ++r) {
                    for (size_t k = 0; k < nb; ++k) {
                        uint16_t d_fp16 = 0x2E00u;
                        if (ec == EdgeCase::ZeroScale) d_fp16 = 0x0000u;
                        else if (ec == EdgeCase::NegScale) d_fp16 = 0xAE66u;  // negative FP16 scale
                        write_u16_le(&blob[(size_t) r * rb + k * bb], d_fp16);
                    }
                }

                const size_t ab = ggml_row_size(GGML_TYPE_Q8_K, n);
                std::vector<std::vector<uint8_t>> act(8, std::vector<uint8_t>(ab));
                const void* ap[8];
                for (int t = 0; t < 8; ++t) {
                    if (ec == EdgeCase::ZeroAct) {
                        fill_zero_q8k(act[(size_t) t], n);
                    } else if (ec == EdgeCase::SatAct) {
                        fill_saturated_q8k(act[(size_t) t], n, seed);
                    } else {
                        std::vector<float> x((size_t) n);
                        for (int i = 0; i < n; ++i) x[(size_t) i] = ((float) (next_rnd(seed) % 2001u) - 1000.0f) * 0.001f;
                        q8k_ggml->from_float(x.data(), act[(size_t) t].data(), n);
                    }
                    ap[t] = act[(size_t) t].data();
                }

                std::vector<float> ref((size_t) 8 * edge_rows, 0.0f);
                for (int t = 0; t < 8; ++t) {
                    for (int r = 0; r < edge_rows; ++r) {
                        const uint8_t* wg = blob.data() + (size_t) r * rb;
                        const uint8_t* wu = blob.data() + up_off + (size_t) r * rb;
#if defined(STRATA_OWN_CPU_QUANT)
                        float g_a2 = 0.0f, u_a2 = 0.0f;
                        k_avx2->fn(n, &g_a2, wg, ap[t]);
                        k_avx2->fn(n, &u_a2, wu, ap[t]);
                        if (ggml_avx2) {
                            float g_gg = 0.0f, u_gg = 0.0f;
                            tr_ggml->vec_dot(n, &g_gg, 0, wg, 0, ap[t], 0, 1);
                            tr_ggml->vec_dot(n, &u_gg, 0, wu, 0, ap[t], 0, 1);
                            CHECK(bits_equal(g_gg, g_a2));
                            CHECK(bits_equal(u_gg, u_a2));
                        }
                        ref[(size_t) t * edge_rows + r] = swiglu(g_a2, u_a2);
#else
                        float g_gg = 0.0f, u_gg = 0.0f;
                        tr_ggml->vec_dot(n, &g_gg, 0, wg, 0, ap[t], 0, 1);
                        tr_ggml->vec_dot(n, &u_gg, 0, wu, 0, ap[t], 0, 1);
                        ref[(size_t) t * edge_rows + r] = swiglu(g_gg, u_gg);
#endif
                    }
                }

                for (const int nt : edge_widths) {
                    std::vector<float> got((size_t) nt * edge_rows, kSentinel);
                    float* fp[8];
                    for (int t = 0; t < nt; ++t) fp[t] = got.data() + (size_t) t * edge_rows;
                    cpu::iq512_fused_gu_rows(type, blob.data(), rb, up_off, n, ap, nt, fp, 0, edge_rows);
                    for (int t = 0; t < nt; ++t) {
                        for (int r = 0; r < edge_rows; ++r) {
                            CHECK(bits_equal(got[(size_t) t * edge_rows + r], ref[(size_t) t * edge_rows + r]));
                        }
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Leg C: Forced-Scalar Fallback (STRATA_FORCE_ISA=sse) Dispatch Proof
// -----------------------------------------------------------------------------
void run_leg_c_forced_scalar() {
    if (cpu::cpu_isa_cap() != 0) {
        std::printf("[Leg C] SKIPPED (runs under STRATA_FORCE_ISA=sse; current cap=%d)\n", cpu::cpu_isa_cap());
        return;
    }
    std::printf("[Leg C] Forced-scalar (STRATA_FORCE_ISA=sse) dispatch proof across {16,17,18,21,22} x {20,6,42}\n");

    // Verify Strata's own ISA probes are capped (ggml-cpu retains its compiled ISA).
    CHECK(!cpu::cpu_avx512_ok());
    CHECK(!cpu::cpu_avx2_ok());
    CHECK(!cpu::cpu_avx1_ok());
    CHECK(!cpu::zen5_iq_asm_supported());
#if defined(STRATA_OWN_CPU_QUANT)
    CHECK(sq::default_arith() == sq::Arith::Generic);
#endif

    constexpr int gu_types[] = {16, 17, 18, 21, 22};
    constexpr int down_types[] = {20, 6, 42};
    constexpr int n_embd = 512;
    constexpr int n_ff = 64;
    constexpr int nt_max = 8;

    const ggml_type_traits_cpu* q8k_ggml = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    const ggml_type_traits_cpu* q80_ggml = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    CHECK(q8k_ggml != nullptr && q8k_ggml->from_float != nullptr);
    CHECK(q80_ggml != nullptr && q80_ggml->from_float != nullptr);

    for (const int gu_type : gu_types) {
        for (const int d_type : down_types) {
            cpu::NativeFmt fmt{};
            std::string err;
            if (!cpu::native_fmt(gu_type, d_type, n_embd, n_ff, fmt, err)) {
                std::fprintf(stderr, "FAIL native_fmt(%d, %d): %s\n", gu_type, d_type, err.c_str());
                ++g_fail;
                continue;
            }

            uint32_t seed = 0xC1000000u ^ ((uint32_t) gu_type * 53u) ^ ((uint32_t) d_type * 97u);
            std::vector<uint8_t> blob(fmt.bytes, 0);
            for (size_t i = 0; i < blob.size(); ++i) blob[i] = (uint8_t) next_rnd(seed);

            const size_t gu_nb = (size_t) n_embd / 256;
            const size_t gu_bb = fmt.gu_row / gu_nb;
            for (int r = 0; r < 2 * n_ff; ++r) {
                for (size_t k = 0; k < gu_nb; ++k) {
                    const uint16_t d_fp16 = (uint16_t) (0x2c00u + (((unsigned) r * 19u + (unsigned) k * 7u) & 0x07ffu));
                    write_u16_le(&blob[(size_t) r * fmt.gu_row + k * gu_bb], d_fp16);
                }
            }
            const int d_blck = (int) ggml_blck_size((ggml_type) d_type);
            const size_t d_nb = (size_t) n_ff / (size_t) d_blck;
            const size_t d_bb = fmt.d_row / d_nb;
            for (int r = 0; r < n_embd; ++r) {
                for (size_t k = 0; k < d_nb; ++k) {
                    const uint16_t d_fp16 = (uint16_t) (0x2c00u + (((unsigned) r * 11u + (unsigned) k * 5u) & 0x07ffu));
                    write_u16_le(&blob[fmt.down_off + (size_t) r * fmt.d_row + k * d_bb], d_fp16);
                }
            }

            std::vector<std::vector<uint8_t>> gu_act(nt_max, std::vector<uint8_t>(fmt.act_bytes));
            std::vector<std::vector<uint8_t>> d_act(nt_max, std::vector<uint8_t>(fmt.h_bytes));
            const void* ap[nt_max];
            const void* hp[nt_max];
            for (int t = 0; t < nt_max; ++t) {
                std::vector<float> x((size_t) n_embd);
                for (int i = 0; i < n_embd; ++i) x[(size_t) i] = ((float) (next_rnd(seed) % 2001u) - 1000.0f) * 0.001f;
                q8k_ggml->from_float(x.data(), gu_act[(size_t) t].data(), n_embd);
                ap[t] = gu_act[(size_t) t].data();

                std::vector<float> h((size_t) n_ff);
                for (int i = 0; i < n_ff; ++i) h[(size_t) i] = ((float) (next_rnd(seed) % 2001u) - 1000.0f) * 0.001f;
                q80_ggml->from_float(h.data(), d_act[(size_t) t].data(), n_ff);
                hp[t] = d_act[(size_t) t].data();
            }

#if defined(STRATA_OWN_CPU_QUANT)
            const sq::DotKernel* k_gu = sq::dot_kernel((sq::Type) gu_type, sq::Arith::Generic, sq::Isa::Scalar);
            const sq::DotKernel* k_d = sq::dot_kernel((sq::Type) d_type, sq::Arith::Generic, sq::Isa::Scalar);
            CHECK(k_gu != nullptr && k_gu->fn != nullptr);
            CHECK(k_d != nullptr && k_d->fn != nullptr);
#else
            const ggml_type_traits_cpu* tr_gu = ggml_get_type_traits_cpu((ggml_type) gu_type);
            const ggml_type_traits_cpu* tr_d = ggml_get_type_traits_cpu((ggml_type) d_type);
            CHECK(tr_gu != nullptr && tr_gu->vec_dot != nullptr);
            CHECK(tr_d != nullptr && tr_d->vec_dot != nullptr);
#endif

            std::vector<float> ref_ff((size_t) nt_max * n_ff, 0.0f);
            std::vector<float> ref_down((size_t) nt_max * n_embd, 0.0f);
            for (int t = 0; t < nt_max; ++t) {
                for (int r = 0; r < n_ff; ++r) {
                    const uint8_t* wg = blob.data() + (size_t) r * fmt.gu_row;
                    const uint8_t* wu = blob.data() + fmt.up_off + (size_t) r * fmt.gu_row;
                    float g = 0.0f, u = 0.0f;
#if defined(STRATA_OWN_CPU_QUANT)
                    k_gu->fn(n_embd, &g, wg, ap[t]);
                    k_gu->fn(n_embd, &u, wu, ap[t]);
#else
                    tr_gu->vec_dot(n_embd, &g, 0, wg, 0, ap[t], 0, 1);
                    tr_gu->vec_dot(n_embd, &u, 0, wu, 0, ap[t], 0, 1);
#endif
                    ref_ff[(size_t) t * n_ff + r] = swiglu(g, u);
                }
                for (int r = 0; r < n_embd; ++r) {
                    const uint8_t* wd = blob.data() + fmt.down_off + (size_t) r * fmt.d_row;
                    float o = 0.0f;
#if defined(STRATA_OWN_CPU_QUANT)
                    k_d->fn(n_ff, &o, wd, hp[t]);
#else
                    tr_d->vec_dot(n_ff, &o, 0, wd, 0, hp[t], 0, 1);
#endif
                    ref_down[(size_t) t * n_embd + r] = o;
                }
            }

            for (int nt = 1; nt <= nt_max; ++nt) {
                std::vector<float> got_ff((size_t) nt * n_ff, kSentinel);
                std::vector<float> got_down((size_t) nt * n_embd, kSentinel);
                float* fp[nt_max];
                float* op[nt_max];
                for (int t = 0; t < nt; ++t) {
                    fp[t] = got_ff.data() + (size_t) t * n_ff;
                    op[t] = got_down.data() + (size_t) t * n_embd;
                }
                cpu::native_gu_rows(fmt, blob.data(), ap, nt, fp, 0, n_ff);
                cpu::native_down_rows(fmt, blob.data(), hp, nt, op, 0, n_embd);
                for (int t = 0; t < nt; ++t) {
                    for (int r = 0; r < n_ff; ++r) {
                        CHECK(bits_equal(got_ff[(size_t) t * n_ff + r], ref_ff[(size_t) t * n_ff + r]));
                    }
                    for (int r = 0; r < n_embd; ++r) {
                        CHECK(bits_equal(got_down[(size_t) t * n_embd + r], ref_down[(size_t) t * n_embd + r]));
                    }
                }
            }
        }
    }
}

}  // namespace

int main() {
    ggml_cpu_init();
    cpu::pq::layer_init();

    const char* force_isa = std::getenv("STRATA_FORCE_ISA");
    const char* no_asm_env = std::getenv("STRATA_NO_ZEN5_ASM");
    const bool no_asm = (no_asm_env != nullptr && no_asm_env[0] != '\0' && std::atoi(no_asm_env) != 0);
    const char* no_vbmi_env = std::getenv("STRATA_NO_IQ512_VBMI");
    const bool no_vbmi = (no_vbmi_env != nullptr && no_vbmi_env[0] != '\0' && std::atoi(no_vbmi_env) != 0);

    std::printf("photon_isa_parity_test: force_isa=%s cap=%d avx512=%d avx2=%d avx1=%d zen5_asm=%d no_asm=%d no_vbmi=%d\n",
                force_isa ? force_isa : "<unset>", cpu::cpu_isa_cap(),
                (int) cpu::cpu_avx512_ok(), (int) cpu::cpu_avx2_ok(), (int) cpu::cpu_avx1_ok(),
                (int) cpu::zen5_iq_asm_supported(), (int) no_asm, (int) no_vbmi);

    if (no_asm) {
        CHECK(!cpu::zen5_iq_asm_supported());
    }
    if (cpu::cpu_isa_cap() == 2) {
        CHECK(!cpu::cpu_avx512_ok());
        CHECK(!cpu::zen5_iq_asm_supported());
    }

    run_leg_a_exact_dyadic();
    run_leg_b_boundaries_and_edges();
    run_leg_c_forced_scalar();

    if (g_fail == 0) {
        std::printf("photon_isa_parity_test: PASS (0.000 ULP)\n");
    } else {
        std::fprintf(stderr, "photon_isa_parity_test: FAIL (%d failures)\n", g_fail);
    }
    return g_fail == 0 ? 0 : 1;
}
