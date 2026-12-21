// src/poly/kv_q4_direct.hpp - host-only helpers for the --kv q4_0 --kv-q4-direct (STRATA_KV_Q4_DIRECT) path.
// The gate, layer selection, row sizes and the block_q4_0 pack/unpack live here so the host test can check them
// without a GPU or a model.  Depends only on <cstdint>, <cstddef>, <cstring>.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly { namespace kv_q4 {

inline bool gate(bool requested, bool is_q4_0, int ring, bool basinkv) { return requested && is_q4_0 && ring == 0 && !basinkv; }
/// Every attention layer (dense and QSA) can use direct Q4 when the gate is on: the indexer pool is separate.
inline bool layer(bool direct, int idx_block) { (void) idx_block; return direct; }
constexpr size_t nb_of(int n_kv, int head_dim) { return (size_t) n_kv * (head_dim >> 5); }
constexpr size_t quants_row(int n_kv, int head_dim) { return nb_of(n_kv, head_dim) * 16; }
constexpr size_t scales_row(int n_kv, int head_dim) { return nb_of(n_kv, head_dim) * sizeof(uint16_t); }
constexpr size_t packed_row(int n_kv, int head_dim) { return nb_of(n_kv, head_dim) * 18; }  // block_q4_0 is 18 bytes.

inline void pack_row(const uint8_t* quants, const uint16_t* scales, size_t nb, uint8_t* dst) {
    for (size_t b = 0; b < nb; ++b) {
        std::memcpy(dst + b * 18, scales + b, sizeof(uint16_t));
        std::memcpy(dst + b * 18 + 2, quants + b * 16, 16);
    }
}
inline void unpack_row(const uint8_t* src, size_t nb, uint8_t* quants, uint16_t* scales) {
    for (size_t b = 0; b < nb; ++b) {
        std::memcpy(scales + b, src + b * 18, sizeof(uint16_t));
        std::memcpy(quants + b * 16, src + b * 18 + 2, 16);
    }
}
inline void pack_rows(const uint8_t* quants, const uint16_t* scales, size_t rows, size_t nb, uint8_t* dst) {
    for (size_t r = 0; r < rows; ++r) pack_row(quants + r * nb * 16, scales + r * nb, nb, dst + r * nb * 18);
}
inline void unpack_rows(const uint8_t* src, size_t rows, size_t nb, uint8_t* quants, uint16_t* scales) {
    for (size_t r = 0; r < rows; ++r) unpack_row(src + r * nb * 18, nb, quants + r * nb * 16, scales + r * nb);
}
/// Pack one layer's K or V split planes (rows of nb blocks) into the file's packed block_q4_0 layout and return the
/// destination after those rows, so callers can pack several layers back to back without overwriting earlier rows.
inline uint8_t* pack_layer_rows(const uint8_t* quants, const uint16_t* scales, size_t rows, size_t nb,
                                uint8_t* dst) {
    pack_rows(quants, scales, rows, nb, dst);
    return dst + rows * nb * 18;
}

// A card's K then V rows: the window [first, first + n) of a `count` saved rows.  sk and all as load_card_rows()
// uses them: sk is the byte offset of the first row in the saved block, all the whole block's size.
/// Byte offset into the quants plane for row `first` in a dense layer (nb blocks × 16 bytes per block).
inline size_t quants_off(int64_t first, size_t nb) { return (size_t) first * nb * 16; }
/// Byte offset into the scales plane for row `first` in a dense layer (nb blocks × 2 bytes per block).
inline size_t scales_off(int64_t first, size_t nb) { return (size_t) first * nb * sizeof(uint16_t); }

/// Byte offset of a sub-window starting at `first` within a saved block that starts at `from`.  The `row` stride is
/// the per-row byte width of the cache being saved (`block_q4_0`, Q8 codes, or fp16).
inline size_t window_off(int64_t first, int64_t from, size_t row) {
    return (size_t) (first - from) * row;
}
inline size_t window_all(int64_t count, size_t row) { return (size_t) count * row; }

// The nibble of element i of a row's block b: low nibble for i < 16, high nibble for i >= 16.
inline int nibble(const uint8_t* quants, size_t row, size_t nb, int i) {
    const uint8_t byte = quants[row * nb * 16 + (i / 32) * 16 + (i % 16)];
    return (i % 32) < 16 ? (byte & 0xF) : (byte >> 4);
}

} }  // namespace strata::poly::kv_q4