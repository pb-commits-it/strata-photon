// tests/core/zen5_iq_gu_parity_test.cpp - CPU parity test for Zen 5 AVX-512 VBMI 2-plane lattice decoders,
// zen5_iq_gu_2r_nb_nt1_4_asm, and nt=1..8 single-pass fused Gate+Up dispatch (IQ2_S, IQ3_XXS, IQ3_S).
#include "strata/kernels/cpu/expert_layout.hpp"
#include "strata/kernels/cpu/iq_avx512.hpp"
#include "strata/kernels/cpu/native_expert.hpp"
#include "strata/kernels/cpu/pool_quant.hpp"

#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace cpu = strata::kernels::cpu;

static int g_fail = 0;
#define CHECK(cond)                                                                                    \
    do {                                                                                               \
        if (!(cond)) {                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                       \
            ++g_fail;                                                                                  \
        }                                                                                              \
    } while (0)

int main() {
    ggml_cpu_init();
    cpu::pq::layer_init();

    const char* no_asm_env = std::getenv("STRATA_NO_ZEN5_ASM");
    const bool no_asm = (no_asm_env != nullptr && no_asm_env[0] != '\0' && std::atoi(no_asm_env) != 0);
    const char* no_vbmi_env = std::getenv("STRATA_NO_IQ512_VBMI");
    const bool no_vbmi = (no_vbmi_env != nullptr && no_vbmi_env[0] != '\0' && std::atoi(no_vbmi_env) != 0);

    if (no_asm) {
        CHECK(!cpu::zen5_iq_asm_supported());
    }

    if (!cpu::cpu_avx512_ok() || !cpu::iq512f_supported(18)) {
        std::printf("zen5_iq_gu_parity_test: SKIP (CPU lacks AVX-512 VNNI+VBMI+VPOPCNTDQ)\n");
        return g_fail == 0 ? 77 : 1;
    }

#if defined(__x86_64__) && defined(__ELF__)
    if (!no_asm && cpu::cpu_vnni_ok() && cpu::cpu_avx2_ok()) {
        CHECK(cpu::zen5_iq_asm_supported());
    }
#endif

    std::printf("zen5_iq_gu_parity_test: zen5_asm=%d no_asm=%d no_vbmi=%d vbmi_ok=%d\n",
                (int) cpu::zen5_iq_asm_supported(), (int) no_asm, (int) no_vbmi, (int) cpu::cpu_vbmi_ok());

    constexpr int ns[] = {512, 2560};
    constexpr int types[] = {18, 21, 22};   // IQ3_XXS (18), IQ3_S (21), IQ2_S (22)
    constexpr int widths[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    constexpr int nt_max = 12;
    constexpr int rows = 64;                // whole 32-element blocks for down-projection geometry
    constexpr std::pair<int, int> spans[] = {
        {0, rows},
        {1, rows},
        {1, 40},
        {rows - 1, rows},
        {7, 8},
        {2, 19},
    };
    constexpr float kSentinel = -777.25f;

    const ggml_type_traits_cpu* q8k_ggml = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    CHECK(q8k_ggml != nullptr && q8k_ggml->from_float != nullptr);

    for (const int type : types) {
        CHECK(cpu::iq512f_supported(type));
        const ggml_type_traits_cpu* tr_ggml = ggml_get_type_traits_cpu((ggml_type) type);
        const cpu::pq::Tr tr_pq = cpu::pq::traits(type);
        CHECK(tr_ggml != nullptr && tr_ggml->vec_dot != nullptr);
        CHECK(tr_pq.has_dot());

        for (const int n : ns) {
            uint32_t seed = 0x5EED0000u ^ ((uint32_t) type * 977u) ^ (uint32_t) n;
            auto rnd = [&seed]() noexcept -> uint32_t {
                seed = seed * 1664525u + 1013904223u;
                return seed >> 8;
            };

            const size_t rb = ggml_row_size((ggml_type) type, n);
            const size_t nb = (size_t) n / 256;
            const size_t bb = rb / nb;
            const size_t up_off = (size_t) rows * rb;
            const size_t down_rb = ggml_row_size(GGML_TYPE_IQ4_NL, rows);
            // Allocate full expert blob [gate | up | down] so native_gu_rows can also run on it.
            std::vector<uint8_t> blob(2 * up_off + (size_t) n * down_rb, 0);
            for (size_t i = 0; i < 2 * up_off; ++i) {
                blob[i] = (uint8_t) rnd();
            }
            for (int r = 0; r < 2 * rows; ++r) {
                for (size_t k = 0; k < nb; ++k) {
                    uint8_t* d = &blob[(size_t) r * rb + k * bb];
                    const uint16_t d_fp16 = (uint16_t) (0x2c00u + (((unsigned) r * 29u + (unsigned) k * 11u) & 0x07ffu));
                    d[0] = (uint8_t) (d_fp16 & 0xffu);
                    d[1] = (uint8_t) (d_fp16 >> 8);
                }
            }

            const size_t ab = ggml_row_size(GGML_TYPE_Q8_K, n);
            std::vector<std::vector<uint8_t>> act((size_t) nt_max, std::vector<uint8_t>(ab));
            const void* ap[nt_max];
            for (int t = 0; t < nt_max; ++t) {
                std::vector<float> x((size_t) n);
                for (int i = 0; i < n; ++i) {
                    x[(size_t) i] = ((float) (rnd() % 2001) - 1000.0f) * 0.001f * (1.0f + 0.125f * (float) t);
                }
                q8k_ggml->from_float(x.data(), act[(size_t) t].data(), n);
                ap[t] = act[(size_t) t].data();
            }

            std::vector<float> ref((size_t) nt_max * rows, 0.0f);
            for (int t = 0; t < nt_max; ++t) {
                for (int r = 0; r < rows; ++r) {
                    float g = 0.0f, u = 0.0f;
                    tr_ggml->vec_dot(n, &g, 0, blob.data() + (size_t) r * rb, 0, ap[t], 0, 1);
                    tr_ggml->vec_dot(n, &u, 0, blob.data() + up_off + (size_t) r * rb, 0, ap[t], 0, 1);
                    float g_pq = 0.0f, u_pq = 0.0f;
                    tr_pq.dot(n, &g_pq, blob.data() + (size_t) r * rb, ap[t]);
                    tr_pq.dot(n, &u_pq, blob.data() + up_off + (size_t) r * rb, ap[t]);
                    CHECK(std::memcmp(&g, &g_pq, sizeof(float)) == 0);
                    CHECK(std::memcmp(&u, &u_pq, sizeof(float)) == 0);
                    ref[(size_t) t * rows + r] = (g / (1.0f + std::exp(-g))) * u;
                }
            }

            // 1. Direct iq512_fused_gu_rows 0.000 ULP check across widths {1..12} and even/odd/lone spans.
            for (const int nt : widths) {
                for (const auto [r0, r1] : spans) {
                    std::vector<float> got((size_t) nt * rows, kSentinel);
                    float* fp[nt_max];
                    for (int t = 0; t < nt; ++t) {
                        fp[t] = got.data() + (size_t) t * rows;
                    }
                    cpu::iq512_fused_gu_rows(type, blob.data(), rb, up_off, n, ap, nt, fp, r0, r1);
                    for (int t = 0; t < nt; ++t) {
                        for (int r = 0; r < rows; ++r) {
                            const float actual = got[(size_t) t * rows + r];
                            const float expected = (r >= r0 && r < r1) ? ref[(size_t) t * rows + r] : kSentinel;
                            if (std::memcmp(&actual, &expected, sizeof(float)) != 0) {
                                std::fprintf(stderr,
                                             "MISMATCH iq512_fused_gu_rows type=%d n=%d nt=%d span=[%d,%d) t=%d r=%d got=%.9g want=%.9g\n",
                                             type, n, nt, r0, r1, t, r, (double) actual, (double) expected);
                                ++g_fail;
                                break;
                            }
                        }
                    }
                }
            }

            // 2. End-to-end native_gu_rows default dispatch check for nt in {1..8}:
            // must dispatch fused 0.000 ULP path by default on AVX-512 VBMI/Zen 5 (including nt=1 IQ2_S).
            cpu::NativeFmt fmt{};
            std::string err;
            if (!cpu::native_fmt(type, GGML_TYPE_IQ4_NL, n, rows, fmt, err)) {
                std::fprintf(stderr, "FAIL native_fmt: %s\n", err.c_str());
                return 1;
            }
            for (const int nt : {1, 2, 3, 4, 5, 6, 7, 8}) {
                for (const auto [r0, r1] : spans) {
                    std::vector<float> got((size_t) nt * rows, kSentinel);
                    float* fp[nt_max];
                    for (int t = 0; t < nt; ++t) {
                        fp[t] = got.data() + (size_t) t * rows;
                    }
                    cpu::native_gu_rows(fmt, blob.data(), ap, nt, fp, r0, r1);
                    for (int t = 0; t < nt; ++t) {
                        for (int r = r0; r < r1; ++r) {
                            const float actual = got[(size_t) t * rows + r];
                            const float expected = ref[(size_t) t * rows + r];
                            if (std::memcmp(&actual, &expected, sizeof(float)) != 0) {
                                std::fprintf(stderr,
                                             "MISMATCH native_gu_rows type=%d n=%d nt=%d span=[%d,%d) t=%d r=%d got=%.9g want=%.9g\n",
                                             type, n, nt, r0, r1, t, r, (double) actual, (double) expected);
                                ++g_fail;
                                break;
                            }
                        }
                    }
                }
            }
        }
        std::printf("  type %d: 0.000 ULP ok across n={512,2560}, nt=1..12\n", type);
    }

    if (g_fail == 0) {
        std::printf("zen5_iq_gu_parity_test: PASS (0.000 ULP)\n");
    }
    return g_fail == 0 ? 0 : 1;
}
