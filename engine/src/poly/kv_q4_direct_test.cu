// src/poly/kv_q4_direct_test.cu - GPU test for the --kv q4_0 --kv-q4-direct path.
// Verifies that store_q4() with separate quants+scales planes packs to the same bytes as the packed block_q4_0
// store.  Also verifies that a direct Q4_0 read (attend with Kvq4) matches the dequantized Q8_0 read.
// Qwen4-like shape: 4 KV heads of 128 values (512 values a row).  Exit 0 on pass.

#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::poly;

constexpr int kKvHeads = 4, kDim = 128, kWidth = kKvHeads * kDim;   // 512 values a row
constexpr int kNb = kWidth / 32;                                    // 16 blocks a row
constexpr int kRows = 4;                                          // 4 rows total

int g_fail = 0;
void check(bool ok, const char* what) { if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; } }

float draw(std::mt19937& rng) {
    const double u = (rng() + 0.5) / 4294967296.0, v = (rng() + 0.5) / 4294967296.0;
    return (float) (std::sqrt(-2.0 * std::log(u)) * std::cos(6.283185307179586 * v));
}

template <typename T> T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(T));
    cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
std::vector<float> download(const float* d, size_t n) {
    std::vector<float> v(n);
    cudaMemcpy(v.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost);
    return v;
}

// Test that split-plane store_q4 produces the same bytes as the packed block_q4_0 store.
void test_store_bytes(void* stream) {
    std::mt19937 rng(123456789ULL);
    const size_t row_bytes = kWidth / 2;   // quants: n/2 bytes a row
    const size_t scale_bytes = kNb;        // scales: n/32 fp16 a row

    // Generate random floats for each row.
    std::vector<float> x((size_t) kRows * kWidth);
    for (auto& v : x) v = draw(rng);
    float* dx = upload(x);

    // Split-plane output.
    std::vector<uint8_t> quants((size_t) kRows * row_bytes);
    std::vector<uint16_t> scales((size_t) kRows * scale_bytes);
    uint8_t* dq = upload(quants);
    uint16_t* ds = upload(scales);

    // Packed output.
    std::vector<block_q4_0> packed((size_t) kRows * kNb);
    block_q4_0* dpk = upload(packed);

    // Store both ways.
    store_q4(dx, dq, ds, kWidth, 0, kRows, stream);
    store_q4(dx, dpk, kWidth, 0, kRows, stream);
    cudaDeviceSynchronize();

    // Download split-plane results.
    std::vector<uint8_t> pq(quants.size());
    std::vector<uint16_t> ps(scales.size());
    cudaMemcpy(pq.data(), dq, pq.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(ps.data(), ds, ps.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost);

    // Download packed results.
    std::vector<block_q4_0> pk(packed.size());
    cudaMemcpy(pk.data(), dpk, pk.size() * sizeof(block_q4_0), cudaMemcpyDeviceToHost);

    // Re-pack the split-plane results and compare with the packed result.
    std::vector<uint8_t> repack(pk.size() * sizeof(block_q4_0));
    for (size_t r = 0; r < (size_t) kRows; ++r) {
        for (size_t b = 0; b < kNb; ++b) {
            uint8_t* dst = repack.data() + (r * kNb + b) * 18;
            std::memcpy(dst, &ps[r * kNb + b], sizeof(uint16_t));
            std::memcpy(dst + 2, pq.data() + r * row_bytes + b * 16, 16);
        }
    }
    check(std::memcmp(repack.data(), pk.data(), pk.size() * sizeof(block_q4_0)) == 0,
          "split planes store_q4 packs to same bytes as packed block_q4_0");

    cudaFree(dx); cudaFree(dq); cudaFree(ds); cudaFree(dpk);
}

// Test that a direct Q4_0 read (attend with Kvq4) matches the dequantized Q8_0 read.
void test_attend_parity(void* stream) {
    std::mt19937 rng_k(777777777ULL), rng_v(888888888ULL), rng_q(999999999ULL);
    const size_t n_tokens = (size_t) kRows;
    const size_t n_heads = 4;
    const float scale = 0.125f;

    // Generate random K, V, and Q data (independent for each).
    std::vector<float> kv_k((size_t) kRows * kWidth), kv_v((size_t) kRows * kWidth), q(n_tokens * n_heads * kDim);
    for (auto& v : kv_k) v = draw(rng_k);
    for (auto& v : kv_v) v = draw(rng_v);
    for (auto& v : q) v = draw(rng_q);

    float* dkv_k = upload(kv_k), *dkv_v = upload(kv_v), *dq = upload(q);

    // Split-plane storage: K and V get their own quants+scales planes.
    std::vector<uint8_t> quants_k((size_t) kRows * kWidth / 2), quants_v((size_t) kRows * kWidth / 2);
    std::vector<uint16_t> scales_k((size_t) kRows * kNb), scales_v((size_t) kRows * kNb);
    uint8_t* dqquants_k = upload(quants_k), *dqquants_v = upload(quants_v);
    uint16_t* dscales_k = upload(scales_k), *dscales_v = upload(scales_v);

    // Packed storage (for dequant path).
    std::vector<block_q4_0> packed_k((size_t) kRows * kNb), packed_v((size_t) kRows * kNb);
    block_q4_0* dpk_k = upload(packed_k), *dpk_v = upload(packed_v);

    store_q4(dkv_k, dqquants_k, dscales_k, kWidth, 0, kRows, stream);
    store_q4(dkv_v, dqquants_v, dscales_v, kWidth, 0, kRows, stream);
    store_q4(dkv_k, dpk_k, kWidth, 0, kRows, stream);
    store_q4(dkv_v, dpk_v, kWidth, 0, kRows, stream);
    cudaDeviceSynchronize();

    // Dequant the packed to Q8 codes/scales.
    std::vector<int8_t> codes_k((size_t) kRows * kWidth), codes_v((size_t) kRows * kWidth);
    std::vector<uint16_t> q8scales_k((size_t) kRows * kNb), q8scales_v((size_t) kRows * kNb);
    int8_t* dcodes_k = upload(codes_k), *dcodes_v = upload(codes_v);
    uint16_t* dq8scales_k = upload(q8scales_k), *dq8scales_v = upload(q8scales_v);
    dequant_q4_to_q8(dpk_k, dcodes_k, dq8scales_k, kWidth, kRows, stream);
    dequant_q4_to_q8(dpk_v, dcodes_v, dq8scales_v, kWidth, kRows, stream);
    cudaDeviceSynchronize();

    // Results: direct Q4_0 vs dequantized Q8_0.
    const size_t out_size = n_tokens * n_heads * kDim;
    std::vector<float> out_a(out_size), out_b(out_size);
    float* da = upload(out_a), *db = upload(out_b);

    // Scratch for attend.
    const size_t score_floats = n_tokens * kNb * n_heads * 2;
    std::vector<float> score(score_floats);
    float* dscore = upload(score);

    // Path A: direct Q4_0 read (Kvq4).
    attend(dq, nullptr, nullptr, 0, kRows, dscore, 16, da, kDim, (int) n_heads, kKvHeads, scale, stream,
           0, 0, false, nullptr, 0, score_floats, Kvq8{}, Kvq8{}, nullptr, 0, nullptr,
           Kvq4{dqquants_k, dscales_k, 0}, Kvq4{dqquants_v, dscales_v, 0});

    // Path B: dequantized Q8_0 read (Kvq8).
    attend(dq, nullptr, nullptr, 0, kRows, dscore, 16, db, kDim, (int) n_heads, kKvHeads, scale, stream,
           0, 0, false, nullptr, 0, score_floats, Kvq8{dcodes_k, dq8scales_k, 0},
           Kvq8{dcodes_v, dq8scales_v, 0}, nullptr, 0, nullptr, Kvq4{}, Kvq4{});

    cudaDeviceSynchronize();

    std::vector<float> oa = download(da, out_size), ob = download(db, out_size);
    float mx = 0.f;
    for (size_t i = 0; i < out_size; ++i) mx = std::max(mx, std::fabs(oa[i]));
    float tol = 1e-2f * std::max(1.f, mx);
    bool ok = true;
    for (size_t i = 0; i < out_size && ok; ++i) {
        if (std::fabs(oa[i] - ob[i]) > tol) ok = false;
    }
    check(ok, "direct Q4_0 read matches dequantized Q8_0 read");

    cudaFree(dkv_k); cudaFree(dkv_v); cudaFree(dq);
    cudaFree(dqquants_k); cudaFree(dqquants_v); cudaFree(dscales_k); cudaFree(dscales_v);
    cudaFree(dpk_k); cudaFree(dpk_v);
    cudaFree(dcodes_k); cudaFree(dcodes_v); cudaFree(dq8scales_k); cudaFree(dq8scales_v);
    cudaFree(da); cudaFree(db); cudaFree(dscore);
}

}  // namespace

int main() {
    cudaFree(0);   // verify CUDA is available
    test_store_bytes(nullptr);
    test_attend_parity(nullptr);
    if (g_fail) { std::printf("%d checks failed\n", g_fail); return 1; }
    std::printf("ok\n");
    return 0;
}