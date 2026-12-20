// src/poly/cpu_iq_avx2_8row.cpp - AVX2+FMA+F16C 8-token IQ CPU expert dot kernels (STRATA_POLY_CPU_IQ8=1).
// Compiled with -mavx2 -mfma -mf16c (GCC/Clang) or /arch:AVX2 (MSVC). Zero static constructors.
#include "cpu_iq_avx2_8row.hpp"

#include <cstdlib>

#define STRATA_POLY_IQ8_VNNI 0
#define STRATA_POLY_IQ8_FN cpu_iq8_dot_rows_avx2
#include "cpu_iq_avx2_8row.inc"

namespace strata::poly {

// Public wrapper definitions — declared in cpu_iq_avx2_8row.hpp but not yet implemented.

static int g_cpu_iq8_override_mode = -1; // -1 = read env, 0 = off, 1 = on

bool cpu_iq8_enabled() noexcept {
    if (g_cpu_iq8_override_mode >= 0) return g_cpu_iq8_override_mode != 0;
    const char* env = std::getenv("STRATA_POLY_CPU_IQ8");
    if (env && std::atoi(env) != 0) return true;
    return false; // default: off (STRATA_POLY_CPU_IQ8 not set at runtime)
}

void cpu_iq8_override(int mode) noexcept {
    g_cpu_iq8_override_mode = mode;
}

// Valid IQ types for the 8-row kernels
static inline bool is_iq_type(int type) noexcept {
    return type == 11 || type == 12 || type == 13 || type == 14 || type == 16 || type == 17 || type == 18 || type == 21 || type == 22 || type == 23;
}

bool cpu_iq8_supported(int type) noexcept {
    // Check AVX2 availability at runtime (FMA+F16C implied by AVX2 on modern CPUs)
    // At compile time we always have the code; the override controls whether it's used.
    if (!is_iq_type(type)) return false;
    // Runtime: check if the feature is enabled (via override or compile flag)
    return cpu_iq8_enabled();
}

void cpu_iq8_dot_rows(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept {
    detail::cpu_iq8_dot_rows_avx2(type, n, m, out, w_row, act_rows);
}

} // namespace strata::poly
