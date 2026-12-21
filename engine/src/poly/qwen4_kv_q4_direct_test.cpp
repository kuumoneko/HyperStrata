// src/poly/qwen4_kv_q4_direct_test.cpp - host-only unit test for the --kv q4_0 --kv-q4-direct (STRATA_KV_Q4_DIRECT)
// path: the gate, per-layer selection, row sizes, row offsets, pack/unpack layout, and window helpers.
// No GPU, no model; runs anywhere.  Exit 0 when every check passes.

#include "kv_q4_direct.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using namespace strata::poly::kv_q4;

int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++g_fail;
    }
}
void check_eq(size_t a, size_t b, const char* what) { check(a == b, what); }

// Qwen4-35B-like shape: 4 KV heads of 128 values.
constexpr int kNkv = 4, kDim = 128;
constexpr size_t kNb = nb_of(kNkv, kDim);          // 16 blocks a row
constexpr size_t kQrow = quants_row(kNkv, kDim);   // 256 bytes
constexpr size_t kSrow = scales_row(kNkv, kDim);   // 32 bytes
constexpr size_t kProw = packed_row(kNkv, kDim);   // 288 bytes

void test_gate() {
    for (int req = 0; req <= 1; ++req) {
        for (int fmt = 0; fmt < 4; ++fmt) {
            for (int ring = 0; ring <= 1; ++ring) {
                for (int basin = 0; basin <= 1; ++basin) {
                    const bool want = req && fmt == 0 && ring == 0 && !basin;
                    check(gate(req != 0, fmt == 0, ring, basin != 0) == want, "gate matrix");
                }
            }
        }
    }
    check(gate(true, true, 0, false), "flag on");
    check(!gate(false, true, 0, false), "neither on");
}

void test_layer() {
    check(layer(true, 0), "dense layer is direct");
    check(layer(true, 4), "QSA layer is direct");
    check(!layer(false, 0) && !layer(false, 4), "off means no layer is direct");
}

void test_sizes() {
    check_eq(kNb, 16, "nb");
    check_eq(kQrow, 256, "quants row");
    check_eq(kSrow, 32, "scales row");
    check_eq(kProw, 288, "packed row");
    check(kQrow + kSrow == kProw, "quants + scales fill the packed row");
    check(kQrow == (size_t) kNkv * kDim / 2, "quants row is half the width");
}

void test_pack_layout() {
    const size_t nb = 3, rows = 2;
    std::vector<uint8_t> q(rows * nb * 16, 0);
    std::vector<uint16_t> s(rows * nb, 0);
    for (size_t r = 0; r < rows; ++r)
        for (size_t b = 0; b < nb; ++b) {
            q[r * nb * 16 + b * 16] = (uint8_t) (0x10 * r + b);
            s[r * nb + b] = (uint16_t) (0x3000 + r * nb + b);
        }
    std::vector<uint8_t> packed(rows * nb * 18, 0xEE);
    pack_rows(q.data(), s.data(), rows, nb, packed.data());
    for (size_t r = 0; r < rows; ++r)
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* blk = packed.data() + (r * nb + b) * 18;
            check(std::memcmp(blk, &s[r * nb + b], 2) == 0, "block scale bytes");
            check(std::memcmp(blk + 2, q.data() + r * nb * 16 + b * 16, 16) == 0, "block quant bytes");
        }
    std::vector<uint8_t> q2(rows * nb * 16, 0xFF);
    std::vector<uint16_t> s2(rows * nb, 0xFF);
    unpack_rows(packed.data(), rows, nb, q2.data(), s2.data());
    check(q == q2, "round-trip quants");
    check(s == s2, "round-trip scales");
}

void test_pack_layers_dst() {
    // Multi-row, multi-layer pack: each pack_layer_rows() call advances dst by rows * nb * 18 bytes (K then V per
    // layer), matching card_row_bytes() and load_card_rows().  A missed advance would overwrite the previous plane.
    const size_t rows = 3, nb = 2, prow = nb * 18, qrow = nb * 16, srow = nb * 2;
    const size_t layers = 2, per_layer = 2 * rows * prow, total = layers * per_layer;
    std::vector<uint8_t> q(rows * qrow), s(rows * srow);
    for (size_t r = 0; r < rows; ++r)
        for (size_t b = 0; b < nb; ++b) {
            q[r * qrow + b * 16] = (uint8_t) (0x10 + r * nb + b);
            s[r * srow + b * 2] = (uint8_t) (0x20 + r * nb + b);
        }
    std::vector<uint8_t> out(total + 16, 0xEE);
    uint8_t* dst = out.data();
    for (size_t l = 0; l < layers; ++l) {
        dst = pack_layer_rows(q.data(), reinterpret_cast<const uint16_t*>(s.data()), rows, nb, dst);
        dst = pack_layer_rows(q.data(), reinterpret_cast<const uint16_t*>(s.data()), rows, nb, dst);
    }
    check_eq((size_t) (dst - out.data()), total, "multi-layer pack advances dst by rows * nb * 18 per plane");
    for (size_t l = 0; l < layers; ++l)
        for (size_t kv = 0; kv < 2; ++kv) {
            const uint8_t* plane = out.data() + (l * 2 + kv) * rows * prow;
            for (size_t r = 0; r < rows; ++r)
                for (size_t b = 0; b < nb; ++b) {
                    const uint8_t* blk = plane + (r * nb + b) * 18;
                    check(blk[0] == s[r * srow + b * 2] && blk[1] == s[r * srow + b * 2 + 1], "layer plane scale bytes");
                    check(blk[2] == q[r * qrow + b * 16], "layer plane quant bytes");
                }
        }
    for (size_t i = total; i < out.size(); ++i) check(out[i] == 0xEE, "sentinel after last layer untouched");
}

void test_offsets() {
    // quants_off: first * nb * 16.  first=0 → 0, first=10 → 10*16*16 = 25600.
    check_eq(quants_off(0, kNb), (size_t) 0, "quants_off first=0");
    check_eq(quants_off(10, kNb), (size_t) 10 * kNb * 16, "quants_off first=10");
    // scales_off: first * nb * sizeof(uint16_t).  first=0 → 0, first=10 → 10*16*2 = 320.
    check_eq(scales_off(0, kNb), (size_t) 0, "scales_off first=0");
    check_eq(scales_off(10, kNb), (size_t) 10 * kNb * 2, "scales_off first=10");
}

void test_window() {
    check_eq(window_off(5, 2, kProw), 3 * kProw, "window_off mid-block");
    check_eq(window_off(7, 7, kProw), 0, "window_off at the start");
    check_eq(window_off(0, 0, kProw), 0, "window_off from 0");
    check_eq(window_all(10, kProw), 10 * kProw, "window_all");
    check_eq(window_all(0, kProw), 0, "window_all empty");
}

void test_nibble() {
    uint8_t q[16] = {};
    q[0] = 0x21;
    check(nibble(q, 0, 1, 0) == 1, "low nibble");
    check(nibble(q, 0, 1, 16) == 2, "high nibble");
    uint8_t q2[32] = {};
    q2[16] = 0x43;
    check(nibble(q2, 0, 2, 32) == 3, "second block low nibble");
    check(nibble(q2, 0, 2, 48) == 4, "second block high nibble");
}

}  // namespace

int main() {
    test_gate();
    test_layer();
    test_sizes();
    test_pack_layout();
    test_pack_layers_dst();
    test_offsets();
    test_window();
    test_nibble();
    if (g_fail) {
        std::printf("%d checks failed\n", g_fail);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
