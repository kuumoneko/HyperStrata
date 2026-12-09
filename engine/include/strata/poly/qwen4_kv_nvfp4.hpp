#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

// NVFP4's attention-cache layout for Qwen4 (sm_89 and later).  A value is 4 bits (two to a byte) and every
// kKvNvfp4Group values share one E4M3 scale byte, so a block of 16 values takes 8 code bytes and 1 scale byte.
// The values a row holds are n_kv_heads * head_dim, padded up to whole groups.  This header is layout only: the
// store and read kernels are not here yet, and Qwen4::alloc_caches() keeps the fp16 path until they are.
inline constexpr int kKvNvfp4Group = 16;         ///< values one E4M3 scale covers
inline constexpr int kKvNvfp4CodesPerGroup = kKvNvfp4Group / 2;   ///< packed nibble bytes, two values each
inline constexpr int kKvNvfp4ScaleBytes = 1;     ///< one E4M3 scale a group

/// An attention cache stored as NVFP4: a row is `blocks * kKvNvfp4CodesPerGroup` packed nibble bytes and
/// `blocks` scale bytes, with `blocks = ceil((n_kv_heads * head_dim) / kKvNvfp4Group)`, row-major.  Values j and
/// j + 1 share byte j / 2 as the low and high nibbles; a group's value is `nibble * e4m3(scale)` times the
/// tensor's own fp32 scale.  A nvfp4 read is active wherever `codes` is not null.  rs: the code bytes from a row
/// to the next where that is not `blocks * kKvNvfp4CodesPerGroup`; 0 is the row's own size.
struct KvNvfp4 {
    const uint8_t* codes = nullptr;
    const uint8_t* scales = nullptr;
    size_t rs = 0;
};

inline constexpr size_t kv_nvfp4_values(int n_kv_heads, int head_dim) {
    return (size_t) n_kv_heads * (size_t) head_dim;
}

/// The groups a row of `values` values takes: the last group is padded with zeros.
inline constexpr size_t kv_nvfp4_blocks(size_t values) {
    return (values + (size_t) kKvNvfp4Group - 1) / (size_t) kKvNvfp4Group;
}

inline constexpr size_t kv_nvfp4_codes_bytes(size_t values) {
    return kv_nvfp4_blocks(values) * (size_t) kKvNvfp4CodesPerGroup;
}

inline constexpr size_t kv_nvfp4_scales_bytes(size_t values) {
    return kv_nvfp4_blocks(values) * (size_t) kKvNvfp4ScaleBytes;
}

/// The bytes one row of a key or value cache takes, codes then scales.
inline constexpr size_t kv_nvfp4_row_bytes(int n_kv_heads, int head_dim) {
    const size_t values = kv_nvfp4_values(n_kv_heads, head_dim);
    return kv_nvfp4_codes_bytes(values) + kv_nvfp4_scales_bytes(values);
}

/// The bytes `rows` rows take, e.g. a ring of the model's context or one layer's whole cache.
inline constexpr size_t kv_nvfp4_slot_bytes(int n_kv_heads, int head_dim, size_t rows) {
    return kv_nvfp4_row_bytes(n_kv_heads, head_dim) * rows;
}

/// A row's scales start after its codes.
inline constexpr size_t kv_nvfp4_scales_offset(int n_kv_heads, int head_dim) {
    return kv_nvfp4_codes_bytes(kv_nvfp4_values(n_kv_heads, head_dim));
}

}  // namespace strata::poly
