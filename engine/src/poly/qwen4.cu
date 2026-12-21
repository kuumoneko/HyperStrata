// src/poly/qwen4.cu - CUDA/HIP kernels for Qwen4 (general.architecture == "qwen4exp").
//
// Reference: llama.cpp src/models/qwen4exp.cpp and src/llama-memory-hybrid-idx.cpp.
// Pure CUDA/HIP C++ (no CUDA-only inline PTX) so CUDA and wave32 HIP build identically.
#define STRATA_Q81_FASTMATH_DIV 1
#include "qwen4_kernels.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int WARP = 32;
constexpr int kQsaChunk = 64;
constexpr int kIdxRawRing = 32;

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }
inline int grid_div(size_t n, int per) { return (int) ((n + (size_t) per - 1) / (size_t) per); }

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// FP32 -> BF16, round to nearest even; a NaN stays a (quiet) NaN
__device__ __forceinline__ uint16_t q4_bf16_rne(float v) {
    const uint32_t u = __float_as_uint(v);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) return (uint16_t) ((u >> 16) | 0x0040u);
    return (uint16_t) ((u + 0x00007fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, WARP));
    return v;
}

__device__ __forceinline__ float block_sum_128(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP - 1);
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    const float tot = part[0] + part[1] + part[2] + part[3];
    __syncthreads();
    return tot;
}

bool q4_device_sm80() {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    static const bool ok = [] {
        int dev = 0, major = 0;
        return cudaGetDevice(&dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               major >= 8;
    }();
    return ok;
#else
    return false;
#endif
}

__device__ __forceinline__ float block_sum_256(float v, float* part) {
    const int tid = threadIdx.x;
    const int lane = tid & (WARP - 1);
    const int warp = tid >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float s = (tid < 8) ? part[tid] : 0.0f;
    if (warp == 0) {
        s = warp_sum(s);
        if (lane == 0) part[0] = s;
    }
    __syncthreads();
    const float tot = part[0];
    __syncthreads();
    return tot;
}

struct QB {   // q8_1 block matching native_quantize_q8_1 (36 bytes)
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

struct Q80B {  // GGUF Q8_0 block (34 bytes, 2-byte aligned)
    half d;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == 34 && alignof(Q80B) == 2 && offsetof(Q80B, qs) == 2, "q8_0 block");

struct Q6KB {  // GGUF Q6_K block (210 bytes, 2-byte aligned)
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
static_assert(sizeof(Q6KB) == 210 && alignof(Q6KB) == 2 && offsetof(Q6KB, qh) == 128 &&
              offsetof(Q6KB, scales) == 192 && offsetof(Q6KB, d) == 208, "q6_k block");

struct Q4KB {  // GGUF Q4_K block (144 bytes, 2-byte aligned)
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(Q4KB) == 144 && offsetof(Q4KB, scales) == 4 && offsetof(Q4KB, qs) == 16, "q4_k block");

struct Q5KB {  // GGUF Q5_K block (176 bytes, 2-byte aligned)
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
static_assert(sizeof(Q5KB) == 176 && offsetof(Q5KB, scales) == 4 &&
              offsetof(Q5KB, qh) == 16 && offsetof(Q5KB, qs) == 48, "q5_k block");

constexpr int kTypeQ8_0_Id = 8;
constexpr int kTypeQ4_K_Id = 12;
constexpr int kTypeQ5_K_Id = 13;
constexpr int kTypeQ6_K_Id = 14;
constexpr int kTypeBF16_Id = 30;

int q4_device_sm_count() {
    static const int mp = [] {
        int dev = 0, val = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 0;
        if (cudaDeviceGetAttribute(&val, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
        return val;
    }();
    return mp;
}

__device__ __forceinline__ void q4_k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

__device__ __forceinline__ float q4_vec_dot_q4k_impl(const int* __restrict__ v, const int* __restrict__ u,
                                                     const uint8_t* __restrict__ sc, const uint8_t* __restrict__ m,
                                                     const half2& dm4, const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0F0F0F0F;
        const int v1i = (v[1] >> (4 * i)) & 0x0F0F0F0F;
        const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1], STRATA_DP4A(v0i, u[2 * i + 0], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 1], STRATA_DP4A(0x01010101, u[2 * i + 0], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float q4_vec_dot_q5k_impl(const int* __restrict__ vl, const int* __restrict__ vh,
                                                     const int* __restrict__ u, const uint8_t* __restrict__ sc,
                                                     const uint8_t* __restrict__ m, const half2& dm5,
                                                     const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0F0F0F0F;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0F0F0F0F;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = STRATA_DP4A(v0i, u[2 * i + 0], STRATA_DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = STRATA_DP4A(0x01010101, u[2 * i + 0], STRATA_DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * sc[i]);
        sumf_m += d8[i] * (dot2 * m[i]);
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__device__ __forceinline__ int load_int_b2(const void* x, int i32) {
    const uint16_t* x16 = reinterpret_cast<const uint16_t*>(x);
    return (int) ((uint32_t) x16[2 * i32 + 0] | ((uint32_t) x16[2 * i32 + 1] << 16));
}

// For 4 packed unsigned 6-bit values in [0, 63], returns 4 packed signed int8 values (v - 32).
// Pure bitwise, 0 borrows, identical on CUDA and HIP, bit-exact with __vsubss4(x, 0x20202020).
__device__ __forceinline__ int sub32_u6x4(int x) {
    const uint32_t u = (uint32_t) x ^ 0x20202020u;
    return (int) (u | ((u & 0x20202020u) * 6u));
}

// Quantizes 32 consecutive values held by a full warp into one Q8_1 block.
__device__ __forceinline__ void q8_put(QB* row_q, int elem_idx, float xi) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    row_q[elem_idx >> 5].qs[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) row_q[elem_idx >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ float* snap_of(float* snap, size_t stride, unsigned snaps, int row) {
    if (!snap || !(snaps & (1u << row))) return nullptr;
    return snap + size_t(__popc(snaps & ((1u << row) - 1u))) * stride;
}

// ---- 1. Fused Gated Residual Kernels ----

template <bool WRITE_PREV, bool QUANT>
__global__ void __launch_bounds__(256)
q4_gr_norm_kernel(float* r, const float* block_out,
                  const float* prev_inject, const float* __restrict__ w_norm,
                  float* xn, QB* xq,
                  int n_embd, int hc, float eps, float* rs) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t row_off = ((size_t) t * hc + c) * n_embd;
    const size_t w_off = (size_t) c * n_embd;
    float* r_row = r + row_off;
    float* xn_row = xn ? (xn + row_off) : nullptr;
    const float* wn = w_norm + w_off;

    float gw = 0.0f;
    const float* bo = nullptr;
    if constexpr (WRITE_PREV) {
        gw = 2.0f * q4_sigmoid(prev_inject[(size_t) t * hc + c] / float(hc));
        bo = block_out + (size_t) t * n_embd;
    }

    float ss = 0.0f;
    if (n_embd <= 2048) {
        // Cache each thread's up-to-8 elements in registers (eliminates the second DRAM read of r_row).
        float cached[8];
        int k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            float v = r_row[i];
            if constexpr (WRITE_PREV) {
                v = fmaf(bo[i], gw, v);
                r_row[i] = v;
            }
            cached[k] = v;
            ss = fmaf(v, v, ss);
        }
        const float total_ss = block_sum_256(ss, part);
        const float inv = rsqrtf(total_ss / float(n_embd) + eps);
        QB* q_base = nullptr;
        if constexpr (QUANT) {
            q_base = xq + ((size_t) t * hc + c) * (n_embd >> 5);
        }
        k = 0;
        for (int i = tid; i < n_embd; i += 256, ++k) {
            const float xi = cached[k] * inv * __ldg(wn + i);
            if (xn_row) xn_row[i] = xi;
            if constexpr (QUANT) q8_put(q_base, i, xi);
        }
        if (rs && tid == 0) rs[b] = inv;
        return;
    }

    for (int i = tid; i < n_embd; i += 256) {
        float v = r_row[i];
        if constexpr (WRITE_PREV) {
            v = fmaf(bo[i], gw, v);
            r_row[i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    const float total_ss = block_sum_256(ss, part);
    const float inv = rsqrtf(total_ss / float(n_embd) + eps);

    QB* q_base = nullptr;
    if constexpr (QUANT) {
        q_base = xq + ((size_t) t * hc + c) * (n_embd >> 5);
    }
    for (int i = tid; i < n_embd; i += 256) {
        const float xi = r_row[i] * inv * __ldg(wn + i);
        if (xn_row) xn_row[i] = xi;
        if constexpr (QUANT) q8_put(q_base, i, xi);
    }

    if (rs && tid == 0) rs[b] = inv;
}

__global__ void __launch_bounds__(256)
q4_gr_write_kernel(float* r, const float* block_out,
                   const float* inject, int n_embd, int hc) {
    pdl_trigger();
    pdl_wait();
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * hc + c] / float(hc));
    float* r_row = r + ((size_t) t * hc + c) * n_embd;
    const float* bo = block_out + (size_t) t * n_embd;
    for (int i = threadIdx.x; i < n_embd; i += 256) {
        r_row[i] = fmaf(bo[i], gw, r_row[i]);
    }
}

template <bool SPLIT, bool QUANT>
__global__ void __launch_bounds__(256)
q4_gr_silu_kernel(const float* __restrict__ in, float* __restrict__ lo, QB* __restrict__ lo_xq,
                  float* __restrict__ inject, int hc_lr, int hc, uint16_t* __restrict__ lob) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const float inv_hc = 1.0f / float(hc);
    const float* src = SPLIT ? (in + (size_t) t * (hc_lr + hc)) : (lo + (size_t) t * hc_lr);
    float* dst = lo + (size_t) t * hc_lr;
    QB* q_dst = QUANT ? (lo_xq + (size_t) t * (hc_lr >> 5)) : nullptr;

    if constexpr (SPLIT) {
        if (tid < hc && inject != nullptr) {
            inject[(size_t) t * hc + tid] = src[hc_lr + tid];
        }
    }
    for (int k0 = 0; k0 < hc_lr; k0 += 256) {
        const int k = k0 + tid;
        if (k < hc_lr) {
            const float v = src[k] * inv_hc;
            const float y = v * q4_sigmoid(v);
            dst[k] = y;
            if (lob) lob[(size_t) t * hc_lr + k] = q4_bf16_rne(y);
            if constexpr (QUANT) q8_put(q_dst, k, y);
        }
    }
}

#if !defined(__HIPCC__)
// Fused BF16 Tensor Core HC up-projection + gate mean for prompt batches (hc=4, PR #735).
template <bool QUANT>
__global__ void __launch_bounds__(256, 2)
q4_gr_up_mean_tc_kernel(const uint16_t* __restrict__ lob, const uint16_t* __restrict__ wup, const float* __restrict__ r,
                        const float* __restrict__ rs, const float* __restrict__ w_norm, float* __restrict__ mixed,
                        QB* __restrict__ mixed_xq, int n, int n_embd, int K) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int H = 4, BM = 128, BD = 32, NC = H * BD, KC = 32, KS = 40;
    constexpr int RQS = 72;
    __shared__ __align__(16) unsigned char sm[2 * (BM + NC) * KS * 2];
    static_assert(2 * 64 * RQS * 4 <= (int) sizeof(sm), "r quarters fit in the main loop's space");
    uint16_t* xs = reinterpret_cast<uint16_t*>(sm);
    uint16_t* ws = reinterpret_cast<uint16_t*>(sm) + 2 * BM * KS;
    float* rq = reinterpret_cast<float*>(sm);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    const int t0 = blockIdx.y * BM, d0 = blockIdx.x * BD;
    auto cp16 = [](void* s, const void* gp, bool ok) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"((uint32_t) __cvta_generic_to_shared(s)),
                     "l"(gp), "r"(ok ? 16 : 0));
    };
    {
        const int tl = tid >> 2, c = tid & 3, t = t0 + (tl >> 3) * 16 + (tl & 7);
        if (t < n) asm volatile("prefetch.global.L2 [%0];" ::"l"(r + ((size_t) t * H + c) * n_embd + d0));
    }
    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    auto issue = [&](int s, int k0) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = tid + i * 256, row = u >> 2, part = u & 3, t = t0 + row;
            cp16(xs + s * BM * KS + row * KS + part * 8, lob + (size_t) (t < n ? t : 0) * K + k0 + part * 8, t < n);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int u = tid + i * 256, col = u >> 2, part = u & 3, c = col / BD, dl = col - c * BD;
            cp16(ws + s * NC * KS + col * KS + part * 8, wup + ((size_t) c * n_embd + d0 + dl) * K + k0 + part * 8, true);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    issue(0, 0);
    int s = 0;
    for (int k0 = 0; k0 < K; k0 += KC) {
        if (k0 + KC < K) {
            issue(s ^ 1, k0 + KC);
            asm volatile("cp.async.wait_group 1;\n" ::);
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::);
        }
        __syncthreads();
        const uint16_t* X = xs + s * BM * KS;
        const uint16_t* W = ws + s * NC * KS;
#pragma unroll
        for (int kk = 0; kk < KC; kk += 16) {
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"((uint32_t) __cvta_generic_to_shared(X + (warp * 16 + (lane & 15)) * KS + kk + (lane >> 4) * 8)));
#pragma unroll
            for (int nt = 0; nt < 16; nt += 2) {
                uint32_t b00, b01, b10, b11;
                const int m = lane >> 3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                             : "r"((uint32_t) __cvta_generic_to_shared(W + ((nt + (m >> 1)) * 8 + (lane & 7)) * KS + kk + (m & 1) * 8)));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                             "{%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
                             "{%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[nt + 1][0]), "+f"(acc[nt + 1][1]), "+f"(acc[nt + 1][2]), "+f"(acc[nt + 1][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
            }
        }
        __syncthreads();
        s ^= 1;
    }

    auto issue_r = [&](int qi) {
        const int ih = qi >> 1, ch = qi & 1;
        float* buf = rq + (qi & 1) * 64 * RQS;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = tid + j * 256, row = u >> 3, part = u & 7, tl = row >> 1, cc = row & 1;
            const int t = t0 + (tl >> 3) * 16 + 8 * ih + (tl & 7);
            cp16(buf + tl * RQS + cc * 32 + part * 4, r + ((size_t) (t < n ? t : 0) * H + ch * 2 + cc) * n_embd + d0 + part * 4, t < n);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };
    issue_r(0);
    issue_r(1);
    const float inv_hc = 1.0f / float(H);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int t = t0 + warp * 16 + g + 8 * i;
        const bool ok = t < n;
        float rsv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ok) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(rs + (size_t) t * H));
            rsv[0] = v.x, rsv[1] = v.y, rsv[2] = v.z, rsv[3] = v.w;
        }
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = 0.0f;
#pragma unroll
        for (int ch = 0; ch < 2; ++ch) {
            const int qi = i * 2 + ch;
            if (qi < 3) asm volatile("cp.async.wait_group 1;\n" ::);
            else asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
            const float* buf = rq + (qi & 1) * 64 * RQS + (warp * 8 + g) * RQS;
#pragma unroll
            for (int dlt = 0; dlt < 4; ++dlt) {
                const int d = d0 + dlt * 8 + 2 * q;
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int c = ch * 2 + cc;
                    const float2 rv = *reinterpret_cast<const float2*>(buf + cc * 32 + dlt * 8 + 2 * q);
                    const float2 wv = __ldg(reinterpret_cast<const float2*>(w_norm + (size_t) c * n_embd + d));
                    a[dlt * 2] = fmaf(rv.x * rsv[c] * wv.x, q4_sigmoid(acc[c * 4 + dlt][i * 2]), a[dlt * 2]);
                    a[dlt * 2 + 1] = fmaf(rv.y * rsv[c] * wv.y, q4_sigmoid(acc[c * 4 + dlt][i * 2 + 1]), a[dlt * 2 + 1]);
                }
            }
            __syncthreads();
            if (qi + 2 < 4) issue_r(qi + 2);
        }
        float y[8];
        float amax = 0.0f;
#pragma unroll
        for (int dlt = 0; dlt < 4; ++dlt) {
            const float v0 = a[dlt * 2] * inv_hc, v1 = a[dlt * 2 + 1] * inv_hc;
            y[dlt * 2] = v0, y[dlt * 2 + 1] = v1;
            if (ok) *reinterpret_cast<float2*>(mixed + (size_t) t * n_embd + d0 + dlt * 8 + 2 * q) = make_float2(v0, v1);
            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
        if constexpr (QUANT) {
            float se[2];
#pragma unroll
            for (int e = 0; e < 2; ++e) se[e] = (y[e] + y[4 + e]) + (y[2 + e] + y[6 + e]);
#pragma unroll
            for (int o = 2; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                se[0] += __shfl_xor_sync(0xffffffffu, se[0], o);
                se[1] += __shfl_xor_sync(0xffffffffu, se[1], o);
            }
            const float sum = se[0] + se[1];
            const float dq = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            uint32_t h[4];
#pragma unroll
            for (int dlt = 0; dlt < 4; ++dlt)
                h[dlt] = (uint32_t) (uint8_t) strata::kernels::q8_1_quant(y[dlt * 2], dq, amax) |
                         ((uint32_t) (uint8_t) strata::kernels::q8_1_quant(y[dlt * 2 + 1], dq, amax) << 8);
            const bool odd = q & 1;
            const uint32_t s0 = __shfl_xor_sync(0xffffffffu, odd ? h[0] : h[2], 1);
            const uint32_t s1 = __shfl_xor_sync(0xffffffffu, odd ? h[1] : h[3], 1);
            if (ok) {
                QB* blk = mixed_xq + (size_t) t * (n_embd >> 5) + (d0 >> 5);
                uint32_t* qw = reinterpret_cast<uint32_t*>(blk->qs);
                const int qp = q >> 1;
                if (!odd) qw[qp] = h[0] | (s0 << 16), qw[2 + qp] = h[1] | (s1 << 16);
                else qw[4 + qp] = s0 | (h[2] << 16), qw[6 + qp] = s1 | (h[3] << 16);
                if (q == 0) blk->ds = strata::kernels::q8_1_ds(dq, sum);
            }
        }
    }
#else
    __trap();
#endif
}
#endif



template <bool QUANT, int HC_FIXED = 0>
__global__ void __launch_bounds__(256)
q4_gr_gate_mean_kernel(const float* __restrict__ xn, const float* __restrict__ gate,
                       float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                       int n_embd, int hc) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H = HC_FIXED > 0 ? HC_FIXED : hc;
    const float inv_hc = 1.0f / float(H);
    const size_t base = (size_t) t * H * n_embd;
    float* out = mixed + (size_t) t * n_embd;
    QB* q_out = QUANT ? (mixed_xq + (size_t) t * (n_embd >> 5)) : nullptr;

    for (int d = tid; d < n_embd; d += 256) {
        float acc = 0.0f;
        if constexpr (HC_FIXED > 0) {
#pragma unroll
            for (int c = 0; c < HC_FIXED; ++c) {
                const size_t idx = base + (size_t) c * n_embd + d;
                acc = fmaf(__ldg(xn + idx), q4_sigmoid(__ldg(gate + idx)), acc);
            }
        } else {
            for (int c = 0; c < H; ++c) {
                const size_t idx = base + (size_t) c * n_embd + d;
                acc = fmaf(__ldg(xn + idx), q4_sigmoid(__ldg(gate + idx)), acc);
            }
        }
        const float y = acc * inv_hc;
        out[d] = y;
        if constexpr (QUANT) q8_put(q_out, d, y);
    }
}

// ---- 2. PLE N-gram Engram Kernels ----

__global__ void __launch_bounds__(256)
q4_ple_gate_norm_kernel(const float* __restrict__ ple_k, const float* __restrict__ ple_v,
                        const float* __restrict__ hidden,
                        const float* __restrict__ w_nk, const float* __restrict__ w_nq,
                        const float* __restrict__ w_nc,
                        float* __restrict__ gated, float* __restrict__ conv_in,
                        int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const size_t row_off = ((size_t) t * hc + c) * n_embd;
    const size_t w_off = (size_t) c * n_embd;
    const float* kr = ple_k + row_off;
    const float* hr = hidden + row_off;
    const float* vr = ple_v + (size_t) t * n_embd;

    float ssk = 0.0f, ssq = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kv = kr[d], hv = hr[d];
        ssk = fmaf(kv, kv, ssk);
        ssq = fmaf(hv, hv, ssq);
    }
    const float inv_k = rsqrtf(block_sum_256(ssk, part) / float(n_embd) + eps);
    const float inv_q = rsqrtf(block_sum_256(ssq, part) / float(n_embd) + eps);

    float dot = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float kn = kr[d] * inv_k * w_nk[w_off + d];
        const float qn = hr[d] * inv_q * w_nq[w_off + d];
        dot = fmaf(kn, qn, dot);
    }
    const float s = block_sum_256(dot, part) / sqrtf(float(n_embd));
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    const float g = q4_sigmoid(sgn * mag);

    float ssg = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float gv = vr[d] * g;
        gated[row_off + d] = gv;
        ssg = fmaf(gv, gv, ssg);
    }
    const float inv_g = rsqrtf(block_sum_256(ssg, part) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        conv_in[row_off + d] = gated[row_off + d] * inv_g * w_nc[w_off + d];
    }
}

__device__ __forceinline__ void ple_conv_res_body(const float* __restrict__ conv_in, const float* __restrict__ gated,
                                                  const float* __restrict__ w_conv, float* __restrict__ hist,
                                                  float* __restrict__ hidden, int channels, int conv_k, int dil,
                                                  int rows, float* __restrict__ snap, size_t stride, unsigned snaps) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int hlen = (conv_k - 1) * dil;   // 9 for conv_k=4, dil=3
    float h[16];
    float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) h[r] = hc_ptr[r];

    const float* wc = w_conv + (size_t) c * conv_k;
    for (int t = 0; t < rows; ++t) {
        const size_t idx = (size_t) t * channels + c;
        const float x_cur = conv_in[idx];
        float sum = 0.0f;
        for (int k = 0; k < conv_k - 1; ++k) {
            sum = fmaf(h[k * dil], wc[k], sum);
        }
        sum = fmaf(x_cur, wc[conv_k - 1], sum);
        const float act = sum * q4_sigmoid(sum);
        hidden[idx] += gated[idx] + act;

        for (int r = 0; r < hlen - 1; ++r) h[r] = h[r + 1];
        h[hlen - 1] = x_cur;
        if (float* sp = snap_of(snap, stride, snaps, t)) {
            float* dst = sp + (size_t) c * hlen;
            for (int r = 0; r < hlen; ++r) dst[r] = h[r];
        }
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

__global__ void __launch_bounds__(256)
q4_ple_conv_res_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                       const float* __restrict__ w_conv, float* __restrict__ hist,
                       float* __restrict__ hidden, int channels, int conv_k, int dil, int rows,
                       float* __restrict__ snap, size_t stride, unsigned snaps) {
    ple_conv_res_body(conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil, rows, snap, stride, snaps);
}

__global__ void __launch_bounds__(256)
q4_ple_conv_res_seqs_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                            const float* __restrict__ w_conv, const SeqStates seqs,
                            float* __restrict__ hidden, int channels, int conv_k, int dil) {
    const int k = blockIdx.y;
    const size_t off = (size_t) seqs.first[k] * channels;
    ple_conv_res_body(conv_in + off, gated + off, w_conv, seqs.state[k], hidden + off,
                      channels, conv_k, dil, seqs.rows[k], seqs.snap[k], 0, seqs.snap[k] ? 1u : 0u);
}

// Parallel prefill variant (rows >= 32, no snapshots): 2D grid (grid(channels, 256), rows).
__global__ void __launch_bounds__(256)
q4_ple_conv_res_batch_kernel(const float* __restrict__ conv_in, const float* __restrict__ gated,
                             const float* __restrict__ w_conv, const float* __restrict__ hist,
                             float* __restrict__ hidden, int channels, int conv_k, int dil) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const int t = blockIdx.y;
    const int hlen = (conv_k - 1) * dil;
    const float* wc = w_conv + (size_t) c * conv_k;
    const float* hc_ptr = hist + (size_t) c * hlen;
    float sum = 0.0f;
    for (int k = 0; k < conv_k; ++k) {
        const int p = t - (conv_k - 1 - k) * dil;
        const float x = (p >= 0) ? conv_in[(size_t) p * channels + c] : hc_ptr[hlen + p];
        sum = fmaf(x, wc[k], sum);
    }
    const size_t idx = (size_t) t * channels + c;
    const float act = sum * q4_sigmoid(sum);
    hidden[idx] += gated[idx] + act;
}

__global__ void __launch_bounds__(256)
q4_ple_hist_update_kernel(const float* __restrict__ conv_in, float* __restrict__ hist,
                          int channels, int hlen, int rows) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float h[16];
    float* hc_ptr = hist + (size_t) c * hlen;
    for (int r = 0; r < hlen; ++r) {
        const int p = rows - hlen + r;
        h[r] = (p >= 0) ? conv_in[(size_t) p * channels + c] : hc_ptr[rows + r];
    }
    for (int r = 0; r < hlen; ++r) hc_ptr[r] = h[r];
}

// ---- 3. QSA Indexer & Sparse GQA Attention Kernels ----

__device__ __forceinline__ void pool_and_rope_block(
        const float* __restrict__ raw_cur, const float* __restrict__ raw_ring,
        const float* __restrict__ w_k_norm, float* __restrict__ dst_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long p_end, long long p0, long long turn_first, const int32_t* block_axis3,
        float eps, float* s_vec, float* s_part) {
    const int d = threadIdx.x;
    float sum = 0.0f;
    for (int k = 0; k < idx_block; ++k) {
        const long long pk = p_end - (idx_block - 1 - k);
        const float* src = (pk >= p0)
            ? (raw_cur + (size_t) (pk - p0) * idx_dim)
            : (raw_ring + (size_t) (pk & (kIdxRawRing - 1)) * idx_dim);
        sum += src[d];
    }
    const float m = sum * (1.0f / float(idx_block));
    float ss = m * m;
    const int lane = d & 31, warp = d >> 5;
    ss = warp_sum(ss);
    if (lane == 0) s_part[warp] = ss;
    __syncthreads();
    const int n_warps = idx_dim >> 5;
    float total_ss = 0.0f;
    for (int w = 0; w < n_warps; ++w) total_ss += s_part[w];
    const float inv = rsqrtf(total_ss / float(idx_dim) + eps);
    s_vec[d] = m * inv * w_k_norm[d];
    __syncthreads();

    const int half = n_rot >> 1;
    if (d < half) {
        const float rp = block_axis3 ? float(block_axis3[(d % sections) % 3]) : float(turn_first);
        const float theta = rp * powf(theta_scale, float(d));
        const float c = cosf(theta), s = sinf(theta);
        const float x0 = s_vec[d], x1 = s_vec[d + half];
        dst_pool[d] = x0 * c - x1 * s;
        dst_pool[d + half] = x0 * s + x1 * c;
    } else if (d >= n_rot) {
        dst_pool[d] = s_vec[d];
    }
}

// Small batch (rows <= kIdxRawRing - idx_block): pools completed blocks and writes raw keys to ring in one race-free launch.
__global__ void q4_idx_store_pool_small_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        float* __restrict__ idx_raw_ring, float* __restrict__ idx_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const long long* __restrict__ at,
        const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const int d = threadIdx.x;
    const long long p0 = at ? at[0] : pos;
    const long long t0 = at ? at[1] : turn0;
    const long long p = p0 + t;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = t0 + t - (idx_block - 1);
        const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
        pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim,
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, ax, eps, s_vec, s_part);
    }
    idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
}

// Large batch (rows > 12): step 1 pools completed blocks without writing ring; step 2 saves tail to ring.
__global__ void q4_idx_pool_only_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const float* __restrict__ idx_raw_ring, float* __restrict__ idx_pool,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
        long long pos, long long turn0, float eps, const int32_t* __restrict__ block_axes) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int t = blockIdx.x;
    const long long p = pos + t;
    if (p % idx_block != idx_block - 1) return;
    const long long b = p / idx_block;
    const long long turn_first = turn0 + t - (idx_block - 1);
    const int32_t* ax = block_axes ? (block_axes + (size_t) t * 3) : nullptr;
    pool_and_rope_block(idx_kraw, idx_raw_ring, w_k_norm, idx_pool + (size_t) b * idx_dim,
                        idx_dim, idx_block, n_rot, theta_scale, sections,
                        p, pos, turn_first, ax, eps, s_vec, s_part);
}

__global__ void q4_idx_save_tail_kernel(
        const float* __restrict__ idx_kraw, float* __restrict__ idx_raw_ring,
        int idx_dim, int idx_block, long long pos, int rows) {
    const int d = threadIdx.x;
    const int keep = rows < (idx_block - 1) ? rows : (idx_block - 1);
    const int first = rows - keep;
    for (int t = first; t < rows; ++t) {
        const long long p = pos + t;
        idx_raw_ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) t * idx_dim + d];
    }
}

__global__ void q4_idx_store_pool_seqs_kernel(
        const float* __restrict__ idx_kraw, const float* __restrict__ w_k_norm,
        const Q4IdxSeqs seqs, const long long* __restrict__ at,
        int idx_dim, int idx_block, int n_rot, float theta_scale, int sections, float eps) {
    __shared__ float s_vec[256];
    __shared__ float s_part[8];
    const int r = blockIdx.x;
    const int d = threadIdx.x;
    const long long p = at[2 * r];
    const long long trn = at[2 * r + 1];
    float* ring = seqs.raw_ring[r];
    // A sequence in step() has 1 row, or 2 consecutive rows (r-1 and r) with --batch-mtp.
    const bool prev_same = (r > 0 && seqs.raw_ring[r - 1] == ring);
    const long long p0 = prev_same ? at[2 * (r - 1)] : p;
    const float* raw_cur = idx_kraw + (size_t) (prev_same ? (r - 1) : r) * idx_dim;

    if (p % idx_block == idx_block - 1) {
        const long long b = p / idx_block;
        const long long turn_first = trn - (idx_block - 1);
        pool_and_rope_block(raw_cur, ring, w_k_norm, seqs.pool[r] + (size_t) b * idx_dim,
                            idx_dim, idx_block, n_rot, theta_scale, sections,
                            p, p0, turn_first, nullptr, eps, s_vec, s_part);
    }
    ring[(size_t) (p & (kIdxRawRing - 1)) * idx_dim + d] = idx_kraw[(size_t) r * idx_dim + d];
}

// Warp-per-block indexer scoring: score[t, b] = (1/sqrt(idx_dim)) * sum_h relu(q[t, h] . pool[b]).
__global__ void __launch_bounds__(256)
q4_qsa_score_kernel(const float* __restrict__ idx_q, const float* __restrict__ idx_pool,
                    float* __restrict__ score, int score_stride, int max_blocks,
                    int idx_heads, int idx_dim, int idx_block, long long pos,
                    const long long* __restrict__ at) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + warp;
    const int t = blockIdx.y;
    if (b >= max_blocks) return;

    const long long p = (at ? at[0] : pos) + t;
    const long long nv = (p + 1) / idx_block;
    if (b >= nv) {
        if (lane == 0) score[(size_t) t * score_stride + b] = -INFINITY;
        return;
    }

    const float* kb = idx_pool + (size_t) b * idx_dim;
    const float* qt = idx_q + (size_t) t * idx_heads * idx_dim;
    const float inv_sqrt_d = rsqrtf(float(idx_dim));

    float total = 0.0f;
    if (idx_dim == 128) {
        const float4 k4 = *reinterpret_cast<const float4*>(kb + lane * 4);
        for (int h = 0; h < idx_heads; ++h) {
            const float4 q4 = *reinterpret_cast<const float4*>(qt + h * 128 + lane * 4);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    } else {
        for (int h = 0; h < idx_heads; ++h) {
            const float* qh = qt + (size_t) h * idx_dim;
            float d = 0.0f;
            for (int i = lane; i < idx_dim; i += WARP) d = fmaf(kb[i], qh[i], d);
            d = warp_sum(d);
            total += (d > 0.0f ? d : 0.0f);
        }
    }
    if (lane == 0) score[(size_t) t * score_stride + b] = total * inv_sqrt_d;
}

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// 4-pass 8-bit radix top-k over complete blocks [0, nv), emitting selected cells in ascending order + tail cells.
__global__ void __launch_bounds__(256)
q4_qsa_topk_kernel(const float* __restrict__ score, int score_stride,
                   int32_t* __restrict__ sel_ids, int sel_cap, int32_t* __restrict__ sel_count,
                   int top_blocks, int idx_block, long long pos, const long long* __restrict__ at) {
    __shared__ int hist[256];
    __shared__ int s_a[256], s_b[256];
    __shared__ int s_digit, s_above;

    const int qi = blockIdx.x;
    const int tid = threadIdx.x;
    const long long p = (at ? at[0] : pos) + qi;
    const int n_kv = (int) (p + 1);
    const int nv = n_kv / idx_block;
    const int n_tail = n_kv - nv * idx_block;
    int32_t* out = sel_ids + (size_t) qi * sel_cap;

    if (nv <= top_blocks) {
        if (tid == 0) sel_count[qi] = n_kv;
        for (int j = tid; j < n_kv; j += 256) out[j] = j;
        return;
    }

    const float* sc = score + (size_t) qi * score_stride;
    const int per = (nv + 255) / 256;
    const int b0 = tid * per;
    const int b1 = (b0 + per < nv) ? (b0 + per) : nv;

    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t hi_mask = (shift == 24) ? 0u : (0xffffffffu << (shift + 8));
        for (int b = b0; b < b1; ++b) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= top_blocks) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }

    const uint32_t thr = prefix;
    const int eq_budget = top_blocks - above;
    int gt = 0, eq = 0;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = order_key(sc[b]);
        if (k > thr) ++gt;
        else if (k == thr) ++eq;
    }
    s_a[tid] = gt;
    s_b[tid] = eq;
    __syncthreads();
    if (tid == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < 256; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag;
            s_b[i] = ae;
            ag += g;
            ae += e;
        }
    }
    __syncthreads();
    int my_eq = eq_budget - s_b[tid];
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel_blocks = gt + my_eq;
    __syncthreads();
    s_a[tid] = sel_blocks;
    __syncthreads();
    if (tid == 0) {
        int a = 0;
        for (int i = 0; i < 256; ++i) {
            const int c = s_a[i];
            s_a[i] = a;
            a += c;
        }
    }
    __syncthreads();
    int wpos = s_a[tid] * idx_block;
    int eq_left = my_eq;
    for (int b = b0; b < b1; ++b) {
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        } else if (k == thr && eq_left > 0) {
            --eq_left;
            for (int c = 0; c < idx_block; ++c) out[wpos++] = b * idx_block + c;
        }
    }
    if (tid < n_tail) {
        out[top_blocks * idx_block + tid] = nv * idx_block + tid;
    }
    if (tid == 0) sel_count[qi] = top_blocks * idx_block + n_tail;
}

// Sparse GQA KV loaders (FP16, Q8_0 or direct Q4_0).
template <int MODE>
__device__ __forceinline__ void load_k8(const uint16_t* keys, Kvq8 kq8, Kvq4 kq4, size_t row, int kvh, int n_kv,
                                        int dim, int d0, float* out8) {
    if constexpr (MODE == 1) {
        const size_t cs = kq8.rs ? kq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t* cp = kq8.codes + row * cs + (size_t) kvh * dim + d0;
        const float sc = __half2float(__ushort_as_half(kq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d0 >> 5)]));
        const uint2 raw = *reinterpret_cast<const uint2*>(cp);
        const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = float(b[j]) * sc;
    } else if constexpr (MODE == 2) {
        const size_t rs = kq4.rs ? kq4.rs : (size_t) n_kv * dim;
        const size_t ss = rs >> 5;
        const int blk = d0 >> 5, p = d0 & 31;
        const uint8_t* qp = kq4.quants + row * (rs >> 1) + (size_t) kvh * (dim >> 1) + (size_t) blk * 16 + (p & 15);
        const float sc =
            __half2float(__ushort_as_half(kq4.scales[row * ss + (size_t) kvh * (dim >> 5) + blk]));
        const uint2 raw = *reinterpret_cast<const uint2*>(qp);
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&raw);
        const bool hi = p >= 16;
#pragma unroll
        for (int j = 0; j < 8; ++j) out8[j] = float((hi ? (b[j] >> 4) : (b[j] & 0xF)) - 8) * sc;
    } else {
        const uint16_t* kp = keys + row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d0;
        const uint4 raw = *reinterpret_cast<const uint4*>(kp);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out8[2 * j] = f.x;
            out8[2 * j + 1] = f.y;
        }
    }
}

template <int MODE>
__device__ __forceinline__ float load_v1(const uint16_t* vals, Kvq8 vq8, Kvq4 vq4, size_t row, int kvh, int n_kv,
                                         int dim, int d) {
    if constexpr (MODE == 1) {
        const size_t cs = vq8.rs ? vq8.rs : (size_t) n_kv * dim;
        const size_t ss = cs >> 5;
        const int8_t code = vq8.codes[row * cs + (size_t) kvh * dim + d];
        const float sc = __half2float(__ushort_as_half(vq8.scales[row * ss + (size_t) kvh * (dim >> 5) + (d >> 5)]));
        return float(code) * sc;
    } else if constexpr (MODE == 2) {
        const size_t rs = vq4.rs ? vq4.rs : (size_t) n_kv * dim;
        const size_t ss = rs >> 5;
        const int blk = d >> 5, p = d & 31;
        const uint8_t byte =
            vq4.quants[row * (rs >> 1) + (size_t) kvh * (dim >> 1) + (size_t) blk * 16 + (p & 15)];
        const float sc =
            __half2float(__ushort_as_half(vq4.scales[row * ss + (size_t) kvh * (dim >> 5) + blk]));
        return float(((p < 16) ? (byte & 0xF) : (byte >> 4)) - 8) * sc;
    } else {
        return __half2float(__ushort_as_half(vals[row * (size_t) (n_kv * dim) + (size_t) kvh * dim + d]));
    }
}

// Split-K chunked sparse GQA decode kernel: grid = (n_chunks, n_kv, rows), block = 256.
template <int MODE, int G_MAX>
__global__ void __launch_bounds__(256)
q4_qsa_attend_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8, Kvq4 kq4, Kvq4 vq4,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                           int n_chunks, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ __align__(16) float spt[kQsaChunk][G_MAX];
    __shared__ int scell[kQsaChunk];

    const int chunk = blockIdx.x;
    const int kvh = blockIdx.y;
    const int qi = blockIdx.z;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];
    const int c0 = chunk * kQsaChunk;
    const int n_here = min(kQsaChunk, n_ids - c0);

    const size_t ml_base = ((size_t) qi * n_head + (size_t) kvh * G) * n_chunks + chunk;
    if (n_here <= 0) {
        if (tid < G) {
            part_m[ml_base + (size_t) tid * n_chunks] = -FLT_MAX;
            part_l[ml_base + (size_t) tid * n_chunks] = 0.0f;
        }
        return;
    }

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < kQsaChunk) {
        int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
        if (cell >= 0 && ring > 0) cell %= ring;
        scell[tid] = cell;
    }
    __syncthreads();

    // Phase 1: scores (8 warps across cells; 32 lanes read 8 consecutive dims = 256 dims coalesced).
    for (int c = warp; c < n_here; c += 8) {
        const size_t row = (size_t) scell[c];
        float dot[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
        for (int d0 = lane * 8; d0 < dim; d0 += 256) {
            float k8[8];
            load_k8<MODE>(keys, kq8, kq4, row, kvh, n_kv, dim, d0, k8);
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
        }
        for (int h = 0; h < G; ++h) {
            const float s = warp_sum(dot[h]);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();

    // Phase 2: chunk softmax (1 warp per query head), writing transposed spt[c][h] for float4 broadcast in Phase 3.
    for (int h = warp; h < G; h += 8) {
        const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
        const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
        const float m = warp_max(fmaxf(s0, s1));
        const float w0 = (lane < n_here) ? expf(s0 - m) : 0.0f;
        const float w1 = (lane + 32 < n_here) ? expf(s1 - m) : 0.0f;
        const float l = warp_sum(w0 + w1);
        if (lane < n_here) spt[lane][h] = w0;
        if (lane + 32 < n_here) spt[lane + 32][h] = w1;
        if (lane == 0) {
            part_m[ml_base + (size_t) h * n_chunks] = m;
            part_l[ml_base + (size_t) h * n_chunks] = l;
        }
    }
    __syncthreads();

    // Phase 3: weighted V sum (1 thread per output dim d, float4 broadcast of probabilities across heads).
    if (tid < dim) {
        float acc[G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;
        for (int c = 0; c < n_here; ++c) {
            const float v = load_v1<MODE>(vals, vq8, vq4, (size_t) scell[c], kvh, n_kv, dim, tid);
            if ((G & 3) == 0) {
                const float4* p4 = reinterpret_cast<const float4*>(&spt[c][0]);
#pragma unroll
                for (int g4 = 0; g4 < G_MAX / 4; ++g4) {
                    if (g4 * 4 < G) {
                        const float4 w = p4[g4];
                        acc[g4 * 4 + 0] = fmaf(w.x, v, acc[g4 * 4 + 0]);
                        acc[g4 * 4 + 1] = fmaf(w.y, v, acc[g4 * 4 + 1]);
                        acc[g4 * 4 + 2] = fmaf(w.z, v, acc[g4 * 4 + 2]);
                        acc[g4 * 4 + 3] = fmaf(w.w, v, acc[g4 * 4 + 3]);
                    }
                }
            } else {
                for (int h = 0; h < G; ++h) acc[h] = fmaf(spt[c][h], v, acc[h]);
            }
        }
        for (int h = 0; h < G; ++h) {
            const size_t slot = ((size_t) qi * n_head + (size_t) kvh * G + h) * n_chunks + chunk;
            part_acc[slot * dim + tid] = acc[h];
        }
    }
}

// Merge partial chunks: grid = (n_head, rows), block = 256.
__global__ void __launch_bounds__(256)
q4_qsa_merge_kernel(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                    const float* __restrict__ part_l, float* __restrict__ out,
                    int n_chunks, int dim, int n_head) {
    const int h = blockIdx.x;
    const int qi = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= dim) return;
    const size_t base = ((size_t) qi * n_head + h) * n_chunks;

    float m_max = -FLT_MAX;
    for (int k = 0; k < n_chunks; ++k) {
        const float mk = part_m[base + k];
        if (mk > m_max) m_max = mk;
    }
    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int k = 0; k < n_chunks; ++k) {
        const float lk = part_l[base + k];
        if (lk > 0.0f) {
            const float alpha = expf(part_m[base + k] - m_max);
            l_sum = fmaf(lk, alpha, l_sum);
            acc = fmaf(part_acc[(base + k) * dim + d], alpha, acc);
        }
    }
    out[((size_t) qi * n_head + h) * dim + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

// Single-pass batched sparse GQA kernel for prefill (rows > 16): grid = (n_kv, rows), block = 256.
template <int MODE, int G_MAX>
__global__ void __launch_bounds__(256)
q4_qsa_attend_batch_kernel(const float* __restrict__ q, const uint16_t* __restrict__ keys,
                           const uint16_t* __restrict__ vals, Kvq8 kq8, Kvq8 vq8, Kvq4 kq4, Kvq4 vq4,
                           const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                           float* __restrict__ out, int dim, int n_head, int n_kv, float scale, int ring) {
    __shared__ __align__(16) float sq[G_MAX][256];
    __shared__ float sp[G_MAX][kQsaChunk];
    __shared__ int scell[kQsaChunk];
    __shared__ float s_m[G_MAX];
    __shared__ float s_l[G_MAX];
    __shared__ float s_alpha[G_MAX];

    const int kvh = blockIdx.x;
    const int qi = blockIdx.y;
    const int G = n_head / n_kv;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_ids = sel_count[qi];

    const float* q_base = q + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
    for (int i = tid; i < G * dim; i += 256) {
        sq[i / dim][i % dim] = q_base[i];
    }
    if (tid < G) {
        s_m[tid] = -FLT_MAX;
        s_l[tid] = 0.0f;
    }
    __syncthreads();

    float acc[G_MAX];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) acc[h] = 0.0f;

    for (int c0 = 0; c0 < n_ids; c0 += kQsaChunk) {
        const int n_here = min(kQsaChunk, n_ids - c0);
        if (tid < kQsaChunk) {
            int cell = (tid < n_here) ? sel_ids[(size_t) qi * sel_cap + c0 + tid] : -1;
            if (cell >= 0 && ring > 0) cell %= ring;
            scell[tid] = cell;
        }
        __syncthreads();

        for (int c = warp; c < n_here; c += 8) {
            const size_t row = (size_t) scell[c];
            float dot[G_MAX];
#pragma unroll
            for (int h = 0; h < G_MAX; ++h) dot[h] = 0.0f;
            for (int d0 = lane * 8; d0 < dim; d0 += 256) {
                float k8[8];
                load_k8<MODE>(keys, kq8, kq4, row, kvh, n_kv, dim, d0, k8);
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][d0]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][d0 + 4]);
                    dot[h] += k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
            }
            for (int h = 0; h < G; ++h) {
                const float s = warp_sum(dot[h]);
                if (lane == 0) sp[h][c] = s * scale;
            }
        }
        __syncthreads();

        for (int h = warp; h < G; h += 8) {
            const float s0 = (lane < n_here) ? sp[h][lane] : -FLT_MAX;
            const float s1 = (lane + 32 < n_here) ? sp[h][lane + 32] : -FLT_MAX;
            const float m_chunk = warp_max(fmaxf(s0, s1));
            const float m_old = s_m[h];
            const float m_new = fmaxf(m_old, m_chunk);
            const float alpha = (m_old > -FLT_MAX * 0.5f) ? expf(m_old - m_new) : 0.0f;
            const float w0 = (lane < n_here) ? expf(s0 - m_new) : 0.0f;
            const float w1 = (lane + 32 < n_here) ? expf(s1 - m_new) : 0.0f;
            const float l_chunk = warp_sum(w0 + w1);
            if (lane < n_here) sp[h][lane] = w0;
            if (lane + 32 < n_here) sp[h][lane + 32] = w1;
            if (lane == 0) {
                s_alpha[h] = alpha;
                s_m[h] = m_new;
                s_l[h] = fmaf(s_l[h], alpha, l_chunk);
            }
        }
        __syncthreads();

        if (tid < dim) {
            for (int h = 0; h < G; ++h) acc[h] *= s_alpha[h];
            for (int c = 0; c < n_here; ++c) {
                const float v = load_v1<MODE>(vals, vq8, vq4, (size_t) scell[c], kvh, n_kv, dim, tid);
                for (int h = 0; h < G; ++h) acc[h] = fmaf(sp[h][c], v, acc[h]);
            }
        }
        __syncthreads();
    }

    if (tid < dim) {
        float* o_base = out + ((size_t) qi * n_head + (size_t) kvh * G) * dim;
        for (int h = 0; h < G; ++h) {
            const float l = s_l[h];
            o_base[(size_t) h * dim + tid] = (l > 0.0f) ? (acc[h] / l) : 0.0f;
        }
    }
}

// ---- 4. MTP (blk.40) Input Fusion Kernel ----

__global__ void __launch_bounds__(256)
q4_mtp_eh_concat_kernel(const float* __restrict__ e, const float* __restrict__ h,
                        const float* __restrict__ w_enorm, const float* __restrict__ w_hnorm,
                        float* __restrict__ eh_in, int n_embd, int hc, float eps) {
    __shared__ float part[8];
    const int b = blockIdx.x;
    const int t = b / hc;
    const int c = b - t * hc;
    const int tid = threadIdx.x;
    const float* er = e + (size_t) t * n_embd;
    const float* hr = h + ((size_t) t * hc + c) * n_embd;
    const float* wh = w_hnorm + (size_t) c * n_embd;
    float* dst = eh_in + ((size_t) t * hc + c) * (size_t) (2 * n_embd);

    float sse = 0.0f, ssh = 0.0f;
    for (int d = tid; d < n_embd; d += 256) {
        const float ev = er[d], hv = hr[d];
        sse = fmaf(ev, ev, sse);
        ssh = fmaf(hv, hv, ssh);
    }
    const float inv_e = rsqrtf(block_sum_256(sse, part) / float(n_embd) + eps);
    const float inv_h = rsqrtf(block_sum_256(ssh, part) / float(n_embd) + eps);
    for (int d = tid; d < n_embd; d += 256) {
        dst[d] = er[d] * inv_e * w_enorm[d];
        dst[n_embd + d] = hr[d] * inv_h * wh[d];
    }
}

__global__ void __launch_bounds__(256)
q4_split_2d_kernel(const float* __restrict__ in, float* __restrict__ out_a, float* __restrict__ out_b,
                   int na, int nb, int rows) {
    const int width = na + nb;
    const size_t total = (size_t) rows * width;
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = (int) (idx / width);
    const int c = (int) (idx - (size_t) r * width);
    const float v = in[idx];
    if (c < na) out_a[(size_t) r * na + c] = v;
    else out_b[(size_t) r * nb + (c - na)] = v;
}

// ---- 5. Fused GDN Decode Kernels ----

// Fused conv4+SiLU + Q/K L2 norm + alpha/beta gates directly from strided qkv_gate & beta_alpha.
// Grid: conv_heads + 1 blocks, Block: s_dim (128) threads.
__global__ void __launch_bounds__(128)
q4_gdn_conv_l2_gates_kernel(const float* qkv_gate, const float* beta_alpha,
                            const float* __restrict__ conv_w, float* past,
                            float* qkv_out, float* alpha_out, float* beta_out,
                            const float* __restrict__ dt, const float* __restrict__ a,
                            int s_dim, int k_heads, int v_heads, int rows, float eps,
                            float* snap_past, size_t stride, unsigned snaps) {
    pdl_trigger();
    pdl_wait();
    const int conv_heads = 2 * k_heads + v_heads;
    const int b = blockIdx.x;
    const int d = threadIdx.x;

    if (b == conv_heads) {
        // Compute decay (alpha_out) and update share (beta_out) directly from [rows, 2 * v_heads] beta_alpha.
        const int total = rows * v_heads;
        for (int at = d; at < total; at += blockDim.x) {
            const int t = at / v_heads;
            const int h = at - t * v_heads;
            const float* ba = beta_alpha + (size_t) t * (size_t) (2 * v_heads);
            const float raw_b = ba[h];
            const float raw_a = ba[v_heads + h];
            const float g = raw_a + dt[h];
            alpha_out[at] = expf((g > 20.0f ? g : logf(1.0f + expf(g))) * a[h]);
            beta_out[at] = q4_sigmoid(raw_b);
        }
        return;
    }

    __shared__ float part[4];
    const int conv_dim = conv_heads * s_dim;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);
    const int c = b * s_dim + d;
    const bool is_q = (b < k_heads);
    const bool is_qk = (b < 2 * k_heads);
    const float q_scale = 1.0f / sqrtf(float(s_dim));

    const float* wc = conv_w + (size_t) c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    float* st = past + (size_t) c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];

    for (int t = 0; t < rows; ++t) {
        const float v = qkv_gate[(size_t) t * qg_stride + c];
        const float sum = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        if (float* sp = snap_of(snap_past, stride, snaps, t)) {
            float* dst = sp + (size_t) c * 3;
            dst[0] = s0;
            dst[1] = s1;
            dst[2] = s2;
        }
        float y = sum * q4_sigmoid(sum);
        if (is_qk) {
            const float ss = block_sum_128(y * y, part);
            y = y / sqrtf(ss + eps);
            if (is_q) y *= q_scale;
        }
        qkv_out[(size_t) t * conv_dim + c] = y;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

// Register-resident double-buffered GDN state update (exact same state layout & math as poly gdn_state_reg_kernel).
// 128 threads/block (4 warps/block -> 1024 blocks for v_heads=32, s_dim=128): 99.8% wave efficiency on 114-SM 4090 D
// and 99.6% on 170-SM 5090 (eliminating the 128-block wave-tail penalty).  Streaming stores (__stcs) for snapshots keep
// write-only snapshot traffic (up to 441 MB/step at window=8) from evicting hot weights out of L2 cache.
template <int PER>
__global__ void __launch_bounds__(128)
q4_gdn_state_reg_kernel(const float* qkv, const float* decay,
                        const float* share, float* s, float* out,
                        int dim, int n_head, int k_heads, int rows,
                        float* snap, size_t stride, unsigned snaps) {
    pdl_trigger();
    pdl_wait();
    const int per_head = dim / int(blockDim.x / WARP);
    const int h = blockIdx.x / per_head, hk = h % k_heads;
    const int j = (blockIdx.x % per_head) * int(blockDim.x / WARP) + int(threadIdx.x / WARP);
    const int lane = threadIdx.x & (WARP - 1);
    if (j >= dim) return;
    const size_t keys = (size_t) dim * k_heads;
    const size_t d_inner = (size_t) dim * n_head;
    const size_t row_n = 2 * keys + d_inner;
    const size_t mine = ((size_t) h * dim + j) * dim;
    float* col = s + mine;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * WARP];

    float qa[PER], ka[PER], va = 0.0f, da = 0.0f, sa = 0.0f;
    auto fetch = [&](int row, float* q, float* kk, float& v, float& dc, float& sh) {
        const float* x = qkv + (size_t) row * row_n;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            q[k] = x[(size_t) hk * dim + lane + k * WARP];
            kk[k] = x[keys + (size_t) hk * dim + lane + k * WARP];
        }
        v = x[2 * keys + (size_t) h * dim + j];
        dc = decay[(size_t) row * n_head + h];
        sh = share[(size_t) row * n_head + h];
    };
    if (rows > 0) fetch(0, qa, ka, va, da, sa);
    for (int row = 0; row < rows; ++row) {
        float qb[PER], kb[PER], vb = 0.0f, db = 0.0f, sb = 0.0f;
        if (row + 1 < rows) fetch(row + 1, qb, kb, vb, db, sb);
        float sk = 0.0f;
#pragma unroll
        for (int k = 0; k < PER; ++k) sk = fmaf(da * c[k], ka[k], sk);
        sk = warp_sum(sk);
        const float delta = (va - sk) * sa;
        float o = 0.0f;
        float* m = snap_of(snap, stride, snaps, row);
        if (m) m += mine;
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            const int i = lane + k * WARP;
            const float nv = fmaf(da, c[k], ka[k] * delta);
            c[k] = nv;
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
            if (m) __stcs(m + i, nv);
#else
            if (m) m[i] = nv;
#endif
            o = fmaf(nv, qa[k], o);
        }
        o = warp_sum(o);
        if (lane == 0) out[(size_t) row * d_inner + (size_t) h * dim + j] = o;
#pragma unroll
        for (int k = 0; k < PER; ++k) qa[k] = qb[k], ka[k] = kb[k];
        va = vb;
        da = db;
        sa = sb;
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * WARP] = c[k];
}

// Fused per-head RMSNorm + strided sigmoid(z) gate + optional Q8_1 quantization directly into out_xq for B.wo.
// Grid: rows * v_heads, Block: s_dim (128 = 4 full warps).
template <bool QUANT>
__global__ void __launch_bounds__(128)
q4_gdn_out_sigmoid_quant_kernel(float* out, const float* qkv_gate,
                                const float* __restrict__ o_norm, QB* out_xq,
                                int s_dim, int v_heads, int conv_dim, float eps) {
    pdl_trigger();
    pdl_wait();
    __shared__ float part[4];
    const int bh = blockIdx.x;
    const int t = bh / v_heads;
    const int h = bh - t * v_heads;
    const int d = threadIdx.x;
    const int d_inner = v_heads * s_dim;
    const size_t qg_stride = (size_t) (conv_dim + d_inner);

    const size_t at = (size_t) bh * s_dim + d;
    const float o = out[at];
    const float os = block_sum_128(o * o, part);
    const float z = qkv_gate[(size_t) t * qg_stride + (size_t) conv_dim + (size_t) h * s_dim + d];
    const float y = o / sqrtf(os / float(s_dim) + eps) * o_norm[d] * q4_sigmoid(z);
    out[at] = y;
    if constexpr (QUANT) {
        QB* q_row = out_xq + (size_t) t * (d_inner >> 5);
        q8_put(q_row, h * s_dim + d, y);
    }
}

// ---- 6. CUDA/HIP Fused MoE & GR Acceleration Kernels ----

__global__ void __launch_bounds__(256)
q4_swiglu_clamp_q8_1_kernel(const float* gate, const float* up,
                            QB* q8, int n, float limit) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t idx = (size_t) blockIdx.y * (size_t) n + (size_t) i;
    const float g = fminf(gate[idx], limit);
    const float u = fminf(fmaxf(up[idx], -limit), limit);
    const float h = g / (1.0f + expf(-g)) * u;
    q8_put(q8 + (size_t) blockIdx.y * (size_t) (n >> 5), i, h);
}

// ---- 6B. Fused GR Down(+Inject) + SiLU(/hc) + Q8_1 Quantization ----

template <int MAX_T, bool QUANT>
__device__ __forceinline__ void gr_down_epilogue(float (&acc)[MAX_T], int r, int hc_lr, int hc, int rows,
                                                 float* __restrict__ lo, QB* __restrict__ lo_xq,
                                                 float* __restrict__ inject, unsigned* __restrict__ q8_cnt) {
    // Match native_mmvq's exact reduction order: sum warps 1..3 into warp 0 per lane FIRST, then warp_sum across lanes.
    // This makes Q8_0 and Q6_K down projections bit-for-bit identical to native_mmvq.
    __shared__ float part[3][MAX_T][32];
    __shared__ float s_out[MAX_T];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (warp > 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) part[warp - 1][t][lane] = acc[t];
        }
    }
    __syncthreads();

    if (warp == 0) {
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                float v = acc[t];
                v += part[0][t][lane];
                v += part[1][t][lane];
                v += part[2][t][lane];
                v = warp_sum(v);
                if (lane == 0) s_out[t] = v;
            }
        }
    }
    __syncthreads();

    if (r >= hc_lr) {
        if (tid < rows && inject != nullptr) {
            inject[(size_t) tid * hc + (r - hc_lr)] = s_out[tid];
        }
        return;
    }

    const float inv_hc = 1.0f / float(hc);
    if (tid < rows) {
        const float v = s_out[tid] * inv_hc;
        lo[(size_t) tid * hc_lr + r] = v * q4_sigmoid(v);
    }

    if constexpr (QUANT) {
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned* c = q8_cnt + (r >> 5);
            is_last = (atomicAdd(c, 1u) == 31u) ? 1 : 0;
            if (is_last) atomicExch(c, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        const int g0 = r & ~31;
        for (int t = warp; t < rows; t += 4) {
            const float y = *reinterpret_cast<const volatile float*>(lo + (size_t) t * hc_lr + g0 + lane);
            q8_put(lo_xq + (size_t) t * (hc_lr >> 5), g0 + lane, y);
        }
    }
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
// CUDA sm_80+ Split-K INT8 Tensor Core (m16n8k32) Q8_0 GR down(+inject) Stage 1:
// 16 output rows x (8 * NTILES) tokens per CTA, 4 warps = 128 threads, coalesced 4-block double-buffered SMEM staging.
// Writes partial sums to `part[((col * split_k + sk) * n_out) + row]` for deterministic Stage 2 reduce+SiLU+Q8_1.
template <int NTILES>
__global__ void __launch_bounds__(128, 2)
q4_gr_down_q8_mma_splitk_kernel(const Q80B* __restrict__ w, const QB* __restrict__ xn_xq,
                                float* __restrict__ part,
                                int n_out, int hc_dim, int rows, int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ alignas(16) uint16_t w_s[2][16][4 * 17];
    __shared__ float s_red[4][16][NTILES * 8];

    pdl_wait();

    const int tid = int(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int row0 = int(blockIdx.x) * 16;
    const int sk = int(blockIdx.y);
    const int nb = hc_dim >> 5;
    const int chunk_kb = nb / split_k;
    const int k_start = sk * chunk_kb;
    const int k_end = k_start + chunk_kb;

    const int r_ld = tid >> 3;
    const int l8 = tid & 7;
    const int rr_ld = min(row0 + r_ld, n_out - 1);
    auto stage4 = [&](int kb0, int st) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(w + (size_t) rr_ld * (size_t) nb + (size_t) kb0);
        uint16_t* dst = w_s[st][r_ld];
#pragma unroll
        for (int i = 0; i < 8; ++i) dst[i * 8 + l8] = src[i * 8 + l8];
        if (l8 < 4) dst[64 + l8] = src[64 + l8];
    };

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    if (k_start < k_end) {
        stage4(k_start, 0);
        __syncthreads();
    }

    int step = 0;
    for (int kb0 = k_start; kb0 < k_end; kb0 += 4, ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const Q80B* ba = reinterpret_cast<const Q80B*>(w_s[cur][g] + wp * 17);
        const Q80B* bb = reinterpret_cast<const Q80B*>(w_s[cur][g + 8] + wp * 17);
        const uint32_t a0 = uint32_t(load_int_b2(ba->qs, t));
        const uint32_t a2 = uint32_t(load_int_b2(ba->qs, 4 + t));
        const uint32_t a1 = uint32_t(load_int_b2(bb->qs, t));
        const uint32_t a3 = uint32_t(load_int_b2(bb->qs, 4 + t));
        const float da = __half2float(ba->d);
        const float db = __half2float(bb->d);

        if (kb0 + 4 < k_end) stage4(kb0 + 4, nxt);

        const int kbx = kb0 + wp;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = nt * 8;
            const int cg = cb + g;
            const QB* xg = cg < rows ? (xn_xq + (size_t) cg * (size_t) nb + (size_t) kbx) : nullptr;
            const uint32_t b0 = xg ? reinterpret_cast<const uint32_t*>(xg->qs)[t] : 0u;
            const uint32_t b1 = xg ? reinterpret_cast<const uint32_t*>(xg->qs)[4 + t] : 0u;
            int d[4];
            asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
            const int c0 = min(cb + 2 * t, rows - 1);
            const int c1 = min(cb + 2 * t + 1, rows - 1);
            const float dx0 = __low2float(xn_xq[(size_t) c0 * (size_t) nb + (size_t) kbx].ds);
            const float dx1 = __low2float(xn_xq[(size_t) c1 * (size_t) nb + (size_t) kbx].ds);
            acc[nt][0] = fmaf(da * dx0, float(d[0]), acc[nt][0]);
            acc[nt][1] = fmaf(da * dx1, float(d[1]), acc[nt][1]);
            acc[nt][2] = fmaf(db * dx0, float(d[2]), acc[nt][2]);
            acc[nt][3] = fmaf(db * dx1, float(d[3]), acc[nt][3]);
        }

        if (kb0 + 4 < k_end) __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int cb = nt * 8;
        s_red[wp][g][cb + 2 * t] = acc[nt][0];
        s_red[wp][g][cb + 2 * t + 1] = acc[nt][1];
        s_red[wp][g + 8][cb + 2 * t] = acc[nt][2];
        s_red[wp][g + 8][cb + 2 * t + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * rows; idx += 128) {
        const int r = idx & 15;
        const int col = idx >> 4;
        const int gr = row0 + r;
        if (gr < n_out) {
            const float s = (s_red[0][r][col] + s_red[1][r][col]) + (s_red[2][r][col] + s_red[3][r][col]);
            part[((size_t) col * (size_t) split_k + (size_t) sk) * (size_t) n_out + (size_t) gr] = s;
        }
    }
    pdl_trigger();
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w; (void) xn_xq; (void) part; (void) n_out; (void) hc_dim; (void) rows; (void) split_k;
#endif
}

// Stage 2: deterministic Split-K reduction + SiLU(/hc) + inline Q8_1 quantization of lo (+ inject write).
// 1 warp (32 threads) per 32-row Q8_1 block (plus 1 optional warp for inject rows [hc_lr..hc_lr+hc-1]).
template <bool QUANT>
__global__ void __launch_bounds__(32)
q4_gr_down_reduce_silu_q8_kernel(const float* __restrict__ part,
                                 float* __restrict__ lo, QB* __restrict__ lo_xq,
                                 float* __restrict__ inject,
                                 int n_out, int hc_lr, int hc, int split_k) {
    pdl_trigger();
    pdl_wait();
    const int blk = int(blockIdx.x);
    const int col = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int n_lo_blks = hc_lr >> 5;
    const float* pbase = part + (size_t) col * (size_t) split_k * (size_t) n_out;

    if (blk >= n_lo_blks) {
        if (lane < hc && inject != nullptr) {
            const int gr = hc_lr + lane;
            float s = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) s += pbase[(size_t) sk * (size_t) n_out + (size_t) gr];
            inject[(size_t) col * (size_t) hc + (size_t) lane] = s;
        }
        return;
    }

    const int gr = (blk << 5) + lane;
    float s = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) s += pbase[(size_t) sk * (size_t) n_out + (size_t) gr];
    const float v = s * (1.0f / float(hc));
    const float y = v * q4_sigmoid(v);
    lo[(size_t) col * (size_t) hc_lr + (size_t) gr] = y;
    if constexpr (QUANT) {
        q8_put(lo_xq + (size_t) col * (size_t) n_lo_blks, gr, y);
    }
}
#endif

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q8_kernel(const Q80B* __restrict__ w, const QB* xn_xq,
                     float* lo, QB* lo_xq,
                     float* inject, unsigned* q8_cnt,
                     int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int nb = hc_dim >> 5;
    const Q80B* wrow = w + (size_t) r * nb;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    const int n_pairs = nb << 2;  // 4 VDR=2 pairs per Q8_0 block (exact small_q8_dot layout)
    for (int p = tid; p < n_pairs; p += 128) {
        const int b = p >> 2;
        const int iqs = (p & 3) << 1;
        const Q80B* wb = wrow + b;
        const int v0 = load_int_b2(wb->qs, iqs);
        const int v1 = load_int_b2(wb->qs, iqs + 1);
        const float dw = __half2float(wb->d);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb = xn_xq + (size_t) t * nb + b;
                const int* xqs = reinterpret_cast<const int*>(xb->qs);
                int sumi = STRATA_DP4A(v0, xqs[iqs], 0);
                sumi = STRATA_DP4A(v1, xqs[iqs + 1], sumi);
                acc[t] += dw * __low2float(xb->ds) * float(sumi);
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q6k_kernel(const Q6KB* __restrict__ w, const QB* xn_xq,
                      float* lo, QB* lo_xq,
                      float* inject, unsigned* q8_cnt,
                      int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb256 = hc_dim >> 8;
    const int nb_q8 = hc_dim >> 5;
    const Q6KB* wrow = w + (size_t) r * nb256;
    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int kbx = warp; kbx < nb256; kbx += 4) {
        const Q6KB* wb = wrow + kbx;
        const int vl = load_int_b2(wb->ql, lane);
        const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
        const int sc0 = wb->scales[scale_offset];
        const int sc1 = wb->scales[scale_offset + 4];
        const float dw = __half2float(wb->d);
        const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
        const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
        const int b0 = (kbx << 3) + bq8_offset;
        const int b1 = b0 + 2;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const QB* xb0 = xn_xq + (size_t) t * nb_q8 + b0;
                const QB* xb1 = xn_xq + (size_t) t * nb_q8 + b1;
                const int u0 = reinterpret_cast<const int*>(xb0->qs)[q_lane];
                const int u1 = reinterpret_cast<const int*>(xb1->qs)[q_lane];
                const float p0 = __low2float(xb0->ds) * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                const float sumf = fmaf(__low2float(xb1->ds), float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                acc[t] += dw * sumf;
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_bf16_kernel(const uint16_t* __restrict__ w, const float* xn_f32,
                       float* lo, QB* lo_xq,
                       float* inject, unsigned* q8_cnt,
                       int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int n8 = hc_dim >> 3;
    const uint4* wrow = reinterpret_cast<const uint4*>(w + (size_t) r * hc_dim);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int j = tid; j < n8; j += 128) {
        const uint4 wv = __ldg(wrow + j);
        const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                      __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
        const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                      __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float4* x4 = reinterpret_cast<const float4*>(xn_f32 + (size_t) t * hc_dim + (size_t) j * 8);
                const float4 x0 = x4[0];
                const float4 x1 = x4[1];
                float d = 0.0f;
                d = fmaf(wa.x, x0.x, d); d = fmaf(wa.y, x0.y, d); d = fmaf(wa.z, x0.z, d); d = fmaf(wa.w, x0.w, d);
                d = fmaf(wb.x, x1.x, d); d = fmaf(wb.y, x1.y, d); d = fmaf(wb.z, x1.z, d); d = fmaf(wb.w, x1.w, d);
                acc[t] += d;
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

// Q4_K / Q5_K GR down specializations (matching native_mmvq Q4KTraits/Q5KTraits thread mapping bit-for-bit).
template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q4k_kernel(const Q4KB* __restrict__ w, const QB* xn_xq_,
                      float* lo_, QB* lo_xq_,
                      float* inject_, unsigned* q8_cnt_,
                      int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT xn_xq = xn_xq_;
    float* __restrict__ lo = lo_;
    QB* __restrict__ lo_xq = lo_xq_;
    float* __restrict__ inject = inject_;
    unsigned* __restrict__ q8_cnt = q8_cnt_;
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int nb256 = hc_dim >> 8;
    const int nb_q8 = hc_dim >> 5;
    const Q4KB* wrow = w + (size_t) r * nb256;
    const int bq8_offset = 2 * ((tid & 15) >> 2);
    const int q_lane = tid & 3;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int kbx = (tid >> 4); kbx < nb256; kbx += 8) {
        const Q4KB* wb = wrow + kbx;
        const uint8_t* q4 = wb->qs + 16 * bq8_offset + 4 * q_lane;
        int v[2] = {load_int_b2(q4, 0), load_int_b2(q4, 4)};
        uint16_t aux[2];
        q4_k_scale_min(wb->scales, bq8_offset, aux);
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
        const uint8_t* m = sc + 2;
        const half2 dm = wb->dm;
        const int b0 = (kbx << 3) + bq8_offset;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                int u[4];
                float d8[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const QB* xb = xn_xq + (size_t) t * nb_q8 + b0 + i;
                    d8[i] = __low2float(xb->ds);
                    const int* q8 = reinterpret_cast<const int*>(xb->qs) + q_lane;
                    u[2 * i + 0] = q8[0];
                    u[2 * i + 1] = q8[4];
                }
                acc[t] += q4_vec_dot_q4k_impl(v, u, sc, m, dm, d8);
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_down_q5k_kernel(const Q5KB* __restrict__ w, const QB* xn_xq_,
                      float* lo_, QB* lo_xq_,
                      float* inject_, unsigned* q8_cnt_,
                      int hc_dim, int hc_lr, int hc, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT xn_xq = xn_xq_;
    float* __restrict__ lo = lo_;
    QB* __restrict__ lo_xq = lo_xq_;
    float* __restrict__ inject = inject_;
    unsigned* __restrict__ q8_cnt = q8_cnt_;
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int nb256 = hc_dim >> 8;
    const int nb_q8 = hc_dim >> 5;
    const Q5KB* wrow = w + (size_t) r * nb256;
    const int bq8_offset = 2 * ((tid & 15) >> 2);
    const int q_lane = tid & 3;
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;

    for (int kbx = (tid >> 4); kbx < nb256; kbx += 8) {
        const Q5KB* wb = wrow + kbx;
        const uint8_t* ql = wb->qs + 16 * bq8_offset + 4 * q_lane;
        const uint8_t* qh = wb->qh + 4 * q_lane;
        int vl[2] = {load_int_b2(ql, 0), load_int_b2(ql, 4)};
        int vh[2] = {load_int_b2(qh, 0) >> bq8_offset, load_int_b2(qh, 4) >> bq8_offset};
        uint16_t aux[2];
        q4_k_scale_min(wb->scales, bq8_offset, aux);
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
        const uint8_t* m = sc + 2;
        const half2 dm = wb->dm;
        const int b0 = (kbx << 3) + bq8_offset;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                int u[4];
                float d8[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const QB* xb = xn_xq + (size_t) t * nb_q8 + b0 + i;
                    d8[i] = __low2float(xb->ds);
                    const int* q8 = reinterpret_cast<const int*>(xb->qs) + q_lane;
                    u[2 * i + 0] = q8[0];
                    u[2 * i + 1] = q8[4];
                }
                acc[t] += q4_vec_dot_q5k_impl(vl, vh, u, sc, m, dm, d8);
            }
        }
    }
    gr_down_epilogue<MAX_T, QUANT>(acc, r, hc_lr, hc, rows, lo, lo_xq, inject, q8_cnt);
}

// Fence-free PDL Q8_1 quantizer for GR down's small L2-resident lo [rows, hc_lr] (eliminates double __threadfence() + atomicAdd).
__global__ void __launch_bounds__(256)
q4_gr_quant_lo_pdl_kernel(const float* lo_, QB* lo_xq_, int hc_lr) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT lo = lo_;
    QB* __restrict__ lo_xq = lo_xq_;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= hc_lr) return;
    const int t = blockIdx.y;
    const float y = lo[(size_t) t * (size_t) hc_lr + (size_t) k];
    q8_put(lo_xq + (size_t) t * (size_t) (hc_lr >> 5), k, y);
}

// ---- 6C. Fused GR Up GEMV + Sigmoid Gate + Stream Mean + Q8_1 Quantization ----
// Each block owns 4 consecutive columns (1 warp/column -> n_embd/4 = 512 blocks, saturating 114-SM 4090 D & 170-SM 5090).
// When QUANT is enabled, every 8 blocks (32 columns = 1 Q8_1 block) synchronize via one self-resetting atomic counter.

template <bool QUANT>
__device__ __forceinline__ void gr_up_quant_tail(float* __restrict__ mixed, QB* __restrict__ mixed_xq,
                                                 unsigned* __restrict__ q8_cnt, int d0, int n_embd, int rows) {
    if constexpr (QUANT) {
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        __shared__ int is_last;
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            unsigned* c = q8_cnt + (blockIdx.x >> 3);
            is_last = (atomicAdd(c, 1u) == 7u) ? 1 : 0;
            if (is_last) atomicExch(c, 0u);
        }
        __syncthreads();
        if (!is_last) return;
        __threadfence();
        const int g0 = d0 & ~31;
        for (int t = warp; t < rows; t += 4) {
            const float y = *reinterpret_cast<const volatile float*>(mixed + (size_t) t * n_embd + g0 + lane);
            q8_put(mixed_xq + (size_t) t * (n_embd >> 5), g0 + lane, y);
        }
    }
}

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
// Tensor Core (m16n8k32 INT8) Q6_K GR up-projection + sigmoid gate + stream mean for rows=1..16 (sm_80+).
// NTILES=1 handles rows 1..8 (128 threads, 16 rows/CTA); NTILES=2 handles rows 9..16 (2 N-tiles in one weight read).
// When QUANT is true (used by 32-row CTA wrapper below), fuses Q8_1 quantization directly with zero extra launch.
template <int NTILES>
__global__ void __launch_bounds__(128, 2)
q4_gr_up_q6k_mma_nt_kernel(const Q6KB* __restrict__ w_up, const QB* __restrict__ lo_xq,
                           const float* __restrict__ xn, float* __restrict__ mixed,
                           int n_embd, int hc, int hc_lr, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ alignas(16) uint8_t w_smem[2][16][216];
    __shared__ float smem[4][16][NTILES * 8];

    pdl_trigger();
    pdl_wait();

    const int tid = int(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int hs = wp;
    const int half = hs >> 1;
    const int sub = hs & 1;
    const int bq8_0 = 4 * half + sub;
    const int ql_w0 = 8 * hs + t, ql_w1 = 8 * hs + 4 + t;
    const int qh_w0 = 8 * half + t, qh_w1 = 8 * half + 4 + t;
    const int vh_shift = 2 * sub;
    const int sc_base = 8 * half + 2 * sub;

    const int d0 = int(blockIdx.x) * 16;
    const int nb256 = hc_lr >> 8;
    const int nb_q8 = hc_lr >> 5;

    const int r_ld = tid >> 3;
    const int l8 = tid & 7;
    auto stage_block = [&](int c, int kbx, int stage) {
        const size_t wrow = (size_t) c * (size_t) n_embd + (size_t) (d0 + r_ld);
        const uint16_t* src16 = reinterpret_cast<const uint16_t*>(w_up + wrow * (size_t) nb256 + kbx);
        uint16_t* dst16 = reinterpret_cast<uint16_t*>(w_smem[stage][r_ld]);
#pragma unroll
        for (int i = 0; i < 13; ++i) dst16[i * 8 + l8] = src16[i * 8 + l8];
        if (l8 == 0) dst16[104] = src16[104];
    };

    const int total_steps = hc * nb256;
    if (total_steps > 0) {
        stage_block(0, 0, 0);
        __syncthreads();
    }

    const int er = tid & 15;
    const int ec0 = tid >> 4;
    float mix_reg[NTILES];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) mix_reg[nt] = 0.0f;

    int step = 0;
    for (int c = 0; c < hc; ++c) {
        float acc[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        for (int kbx = 0; kbx < nb256; ++kbx, ++step) {
            const int cur = step & 1;
            const int nxt = cur ^ 1;
            const Q6KB* ba = reinterpret_cast<const Q6KB*>(w_smem[cur][g]);
            const Q6KB* bb = reinterpret_cast<const Q6KB*>(w_smem[cur][g + 8]);
            const int vl_a0 = reinterpret_cast<const int*>(ba->ql)[ql_w0];
            const int vl_a1 = reinterpret_cast<const int*>(ba->ql)[ql_w1];
            const int vh_a0 = reinterpret_cast<const int*>(ba->qh)[qh_w0] >> vh_shift;
            const int vh_a1 = reinterpret_cast<const int*>(ba->qh)[qh_w1] >> vh_shift;
            const int vl_b0 = reinterpret_cast<const int*>(bb->ql)[ql_w0];
            const int vl_b1 = reinterpret_cast<const int*>(bb->ql)[ql_w1];
            const int vh_b0 = reinterpret_cast<const int*>(bb->qh)[qh_w0] >> vh_shift;
            const int vh_b1 = reinterpret_cast<const int*>(bb->qh)[qh_w1] >> vh_shift;

            const uint32_t a0_0 = uint32_t(__vsubss4((vl_a0 & 0x0f0f0f0f) | int((uint32_t(vh_a0) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a2_0 = uint32_t(__vsubss4((vl_a1 & 0x0f0f0f0f) | int((uint32_t(vh_a1) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a1_0 = uint32_t(__vsubss4((vl_b0 & 0x0f0f0f0f) | int((uint32_t(vh_b0) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a3_0 = uint32_t(__vsubss4((vl_b1 & 0x0f0f0f0f) | int((uint32_t(vh_b1) << 4) & 0x30303030u), 0x20202020));

            const uint32_t a0_1 = uint32_t(__vsubss4(((vl_a0 >> 4) & 0x0f0f0f0f) | (vh_a0 & 0x30303030), 0x20202020));
            const uint32_t a2_1 = uint32_t(__vsubss4(((vl_a1 >> 4) & 0x0f0f0f0f) | (vh_a1 & 0x30303030), 0x20202020));
            const uint32_t a1_1 = uint32_t(__vsubss4(((vl_b0 >> 4) & 0x0f0f0f0f) | (vh_b0 & 0x30303030), 0x20202020));
            const uint32_t a3_1 = uint32_t(__vsubss4(((vl_b1 >> 4) & 0x0f0f0f0f) | (vh_b1 & 0x30303030), 0x20202020));

            const float da = __half2float(ba->d);
            const float db = __half2float(bb->d);
            const int sc0_a_lo = ba->scales[sc_base + 0], sc0_a_hi = ba->scales[sc_base + 1];
            const int sc1_a_lo = ba->scales[sc_base + 4], sc1_a_hi = ba->scales[sc_base + 5];
            const int sc0_b_lo = bb->scales[sc_base + 0], sc0_b_hi = bb->scales[sc_base + 1];
            const int sc1_b_lo = bb->scales[sc_base + 4], sc1_b_hi = bb->scales[sc_base + 5];

            if (step + 1 < total_steps) {
                const int nc = (kbx + 1 < nb256) ? c : (c + 1);
                const int nkbx = (kbx + 1 < nb256) ? (kbx + 1) : 0;
                stage_block(nc, nkbx, nxt);
            }

            const int x_blk0 = kbx * 8 + bq8_0;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int cb = nt * 8;
                const int cg = cb + g;
                const QB* xg0 = cg < rows ? lo_xq + (size_t) cg * nb_q8 + x_blk0 : nullptr;
                const QB* xg1 = xg0 ? xg0 + 2 : nullptr;
                const uint32_t b0_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[t]) : 0u;
                const uint32_t b1_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[4 + t]) : 0u;
                const uint32_t b0_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[t]) : 0u;
                const uint32_t b1_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[4 + t]) : 0u;

                int d0_lo[4], d0_hi[4], d1_lo[4], d1_hi[4];
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d0_lo[0]), "=r"(d0_lo[1]), "=r"(d0_lo[2]), "=r"(d0_lo[3])
                    : "r"(a0_0), "r"(a1_0), "r"(0u), "r"(0u), "r"(b0_0), "r"(b1_0), "r"(0));
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d0_hi[0]), "=r"(d0_hi[1]), "=r"(d0_hi[2]), "=r"(d0_hi[3])
                    : "r"(0u), "r"(0u), "r"(a2_0), "r"(a3_0), "r"(b0_0), "r"(b1_0), "r"(0));
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d1_lo[0]), "=r"(d1_lo[1]), "=r"(d1_lo[2]), "=r"(d1_lo[3])
                    : "r"(a0_1), "r"(a1_1), "r"(0u), "r"(0u), "r"(b0_1), "r"(b1_1), "r"(0));
                asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                    : "=r"(d1_hi[0]), "=r"(d1_hi[1]), "=r"(d1_hi[2]), "=r"(d1_hi[3])
                    : "r"(0u), "r"(0u), "r"(a2_1), "r"(a3_1), "r"(b0_1), "r"(b1_1), "r"(0));

                const int c0_idx = min(cb + 2 * t, rows - 1);
                const int c1_idx = min(cb + 2 * t + 1, rows - 1);
                const QB* xc0 = lo_xq + (size_t) c0_idx * nb_q8 + x_blk0;
                const QB* xc1 = lo_xq + (size_t) c1_idx * nb_q8 + x_blk0;
                const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[2].ds);
                const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[2].ds);

                acc[nt][0] += da * (d8_0_c0 * float(d0_lo[0] * sc0_a_lo + d0_hi[0] * sc0_a_hi) +
                                    d8_1_c0 * float(d1_lo[0] * sc1_a_lo + d1_hi[0] * sc1_a_hi));
                acc[nt][1] += da * (d8_0_c1 * float(d0_lo[1] * sc0_a_lo + d0_hi[1] * sc0_a_hi) +
                                    d8_1_c1 * float(d1_lo[1] * sc1_a_lo + d1_hi[1] * sc1_a_hi));
                acc[nt][2] += db * (d8_0_c0 * float(d0_lo[2] * sc0_b_lo + d0_hi[2] * sc0_b_hi) +
                                    d8_1_c0 * float(d1_lo[2] * sc1_b_lo + d1_hi[2] * sc1_b_hi));
                acc[nt][3] += db * (d8_0_c1 * float(d0_lo[3] * sc0_b_lo + d0_hi[3] * sc0_b_hi) +
                                    d8_1_c1 * float(d1_lo[3] * sc1_b_lo + d1_hi[3] * sc1_b_hi));
            }

            if (kbx + 1 < nb256) __syncthreads();
        }
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int cb = nt * 8;
            smem[wp][g][cb + 2 * t] = acc[nt][0];
            smem[wp][g][cb + 2 * t + 1] = acc[nt][1];
            smem[wp][g + 8][cb + 2 * t] = acc[nt][2];
            smem[wp][g + 8][cb + 2 * t + 1] = acc[nt][3];
        }
        __syncthreads();
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int ec = nt * 8 + ec0;
            if (ec < rows) {
                const float gv = (smem[0][er][ec] + smem[1][er][ec]) + (smem[2][er][ec] + smem[3][er][ec]);
                const float xv = xn[((size_t) ec * hc + c) * n_embd + (size_t) (d0 + er)];
                mix_reg[nt] = fmaf(xv, q4_sigmoid(gv), mix_reg[nt]);
            }
        }
        if (c + 1 < hc) __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int ec = nt * 8 + ec0;
        if (ec < rows) {
            mixed[(size_t) ec * n_embd + (size_t) (d0 + er)] = mix_reg[nt] * (1.0f / float(hc));
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w_up; (void) lo_xq; (void) xn; (void) mixed;
    (void) n_embd; (void) hc; (void) hc_lr; (void) rows;
#endif
}
#endif

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_q6k_kernel(const Q6KB* __restrict__ w_up, const QB* lo_xq,
                    const float* xn, float* mixed, QB* mixed_xq,
                    unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 128) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t wrow = (size_t) c * n_embd + (size_t) d;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int kbx = 0; kbx < nb256; ++kbx) {
            const Q6KB* wb = w_up + wrow * nb256 + kbx;
            const int vl = load_int_b2(wb->ql, lane);
            const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
            const int sc0 = wb->scales[scale_offset];
            const int sc1 = wb->scales[scale_offset + 4];
            const float dw = __half2float(wb->d);
            const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
            const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
            const int b0 = (kbx << 3) + bq8_offset;
            const int b1 = b0 + 2;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const int u0 = s_u[t][(b0 << 3) + q_lane];
                    const int u1 = s_u[t][(b1 << 3) + q_lane];
                    const float p0 = s_d8[t][b0] * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                    const float sumf = fmaf(s_d8[t][b1], float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                    acc[t] += dw * sumf;
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_q8_kernel(const Q80B* __restrict__ w_up, const QB* lo_xq,
                   const float* xn, float* mixed, QB* mixed_xq,
                   unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int nb_q8 = hc_lr >> 5;
    const int n_pairs = nb_q8 << 2;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 128) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const Q80B* wrow = w_up + ((size_t) c * n_embd + (size_t) d) * nb_q8;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int p = lane; p < n_pairs; p += 32) {
            const int b = p >> 2;
            const int iqs = (p & 3) << 1;
            const Q80B* wb = wrow + b;
            const int v0 = load_int_b2(wb->qs, iqs);
            const int v1 = load_int_b2(wb->qs, iqs + 1);
            const float dw = __half2float(wb->d);
            const int base = (b << 3) + iqs;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int sumi = STRATA_DP4A(v0, s_u[t][base], 0);
                    sumi = STRATA_DP4A(v1, s_u[t][base + 1], sumi);
                    acc[t] += dw * s_d8[t][b] * float(sumi);
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(128)
q4_gr_up_bf16_kernel(const uint16_t* __restrict__ w_up, const float* lo_f32,
                     const float* xn, float* mixed, QB* mixed_xq,
                     unsigned* q8_cnt, int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    __shared__ __align__(16) float s_lo[MAX_T][512];

    const int d0 = blockIdx.x << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = d0 + warp;
    const int n8 = hc_lr >> 3;

    const int total = rows * hc_lr;
    for (int i = tid; i < total; i += 128) {
        const int t = i / hc_lr;
        const int k = i - t * hc_lr;
        s_lo[t][k] = lo_f32[i];
    }
    __syncthreads();

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const uint4* wrow = reinterpret_cast<const uint4*>(w_up + ((size_t) c * n_embd + (size_t) d) * hc_lr);
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int j = lane; j < n8; j += 32) {
            const uint4 wv = __ldg(wrow + j);
            const float4 wa = make_float4(__uint_as_float(wv.x << 16), __uint_as_float(wv.x & 0xffff0000u),
                                          __uint_as_float(wv.y << 16), __uint_as_float(wv.y & 0xffff0000u));
            const float4 wb = make_float4(__uint_as_float(wv.z << 16), __uint_as_float(wv.z & 0xffff0000u),
                                          __uint_as_float(wv.w << 16), __uint_as_float(wv.w & 0xffff0000u));
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const float4* x4 = reinterpret_cast<const float4*>(&s_lo[t][j * 8]);
                    const float4 x0 = x4[0], x1 = x4[1];
                    float dp = 0.0f;
                    dp = fmaf(wa.x, x0.x, dp); dp = fmaf(wa.y, x0.y, dp); dp = fmaf(wa.z, x0.z, dp); dp = fmaf(wa.w, x0.w, dp);
                    dp = fmaf(wb.x, x1.x, dp); dp = fmaf(wb.y, x1.y, dp); dp = fmaf(wb.z, x1.z, dp); dp = fmaf(wb.w, x1.w, dp);
                    acc[t] += dp;
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        mixed[(size_t) lane * n_embd + (size_t) d] = mix_lane * (1.0f / float(hc));
    }
    gr_up_quant_tail<QUANT>(mixed, mixed_xq, q8_cnt, d0, n_embd, rows);
}

// ---- 6C-Fast. Fence-Free 32-Column Single-Launch GR Up (STRATA_POLY_GR_FAST=1) ----
// Each CTA owns an entire 32-column Q8_1 block (512 threads = 16 warps), staging lo once and quantizing mixed directly
// from shared memory with ZERO __threadfence(), ZERO global atomicAdd, and ZERO volatile DRAM readback.

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_q6k_fast_kernel(const Q6KB* __restrict__ w_up, const QB* lo_xq_,
                         const float* xn_, float* mixed_, QB* mixed_xq_,
                         int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT lo_xq = lo_xq_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 512) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 4 * (lane >> 4) + ((lane & 15) >> 3);
    const int scale_offset = 8 * (lane >> 4) + ((lane & 15) >> 2);
    const int vh_shift = 2 * ((lane & 15) >> 3);
    const int q_lane = lane & 7;
    const int qh_i = 8 * (lane >> 4) + q_lane;

#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = warp * 2 + q;
        const int d = d0 + col;
        float mix_lane = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const size_t wrow = (size_t) c * n_embd + (size_t) d;
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int kbx = 0; kbx < nb256; ++kbx) {
                const Q6KB* wb = w_up + wrow * nb256 + kbx;
                const int vl = load_int_b2(wb->ql, lane);
                const int vh = load_int_b2(wb->qh, qh_i) >> vh_shift;
                const int sc0 = wb->scales[scale_offset];
                const int sc1 = wb->scales[scale_offset + 4];
                const float dw = __half2float(wb->d);
                const int vi0 = sub32_u6x4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030));
                const int vi1 = sub32_u6x4(((vl >> 4) & 0x0f0f0f0f) | (vh & 0x30303030));
                const int b0 = (kbx << 3) + bq8_offset;
                const int b1 = b0 + 2;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        const int u0 = s_u[t][(b0 << 3) + q_lane];
                        const int u1 = s_u[t][(b1 << 3) + q_lane];
                        const float p0 = s_d8[t][b0] * float(STRATA_DP4A(vi0, u0, 0) * sc0);
                        const float sumf = fmaf(s_d8[t][b1], float(STRATA_DP4A(vi1, u1, 0) * sc1), p0);
                        acc[t] += dw * sumf;
                    }
                }
            }
            float g_mine = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const float gt = warp_sum(acc[t]);
                    if (lane == t) g_mine = gt;
                }
            }
            if (lane < rows) {
                const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
                mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
            }
        }
        if (lane < rows) {
            const float mv = mix_lane * (1.0f / float(hc));
            mixed[(size_t) lane * n_embd + (size_t) d] = mv;
            if constexpr (QUANT) s_mix[lane][col] = mv;
        }
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_q8_fast_kernel(const Q80B* __restrict__ w_up, const QB* lo_xq_,
                        const float* xn_, float* mixed_, QB* mixed_xq_,
                        int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT lo_xq = lo_xq_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nb_q8 = hc_lr >> 5;
    const int n_pairs = nb_q8 << 2;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 512) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int col = warp * 2 + q;
        const int d = d0 + col;
        float mix_lane = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const Q80B* wrow = w_up + ((size_t) c * n_embd + (size_t) d) * nb_q8;
            float acc[MAX_T];
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
            for (int p = lane; p < n_pairs; p += 32) {
                const int b = p >> 2;
                const int iqs = (p & 3) << 1;
                const Q80B* wb = wrow + b;
                const int v0 = load_int_b2(wb->qs, iqs);
                const int v1 = load_int_b2(wb->qs, iqs + 1);
                const float dw = __half2float(wb->d);
                const int base = (b << 3) + iqs;
#pragma unroll
                for (int t = 0; t < MAX_T; ++t) {
                    if (t < rows) {
                        int sumi = STRATA_DP4A(v0, s_u[t][base], 0);
                        sumi = STRATA_DP4A(v1, s_u[t][base + 1], sumi);
                        acc[t] += dw * s_d8[t][b] * float(sumi);
                    }
                }
            }
            float g_mine = 0.0f;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const float gt = warp_sum(acc[t]);
                    if (lane == t) g_mine = gt;
                }
            }
            if (lane < rows) {
                const float xv = xn[((size_t) lane * hc + c) * n_embd + (size_t) d];
                mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
            }
        }
        if (lane < rows) {
            const float mv = mix_lane * (1.0f / float(hc));
            mixed[(size_t) lane * n_embd + (size_t) d] = mv;
            if constexpr (QUANT) s_mix[lane][col] = mv;
        }
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

// BF16 fence-free 32-column GR up: processes 32 columns in a single pass with all 512 threads active.
// Uses the same shared-memory staging pattern as Q6K/Q8 fast but loads BF16 directly from global memory.
template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_bf16_fast_kernel(const uint16_t* __restrict__ w_up, const float* lo_f32_,
                          const float* xn_, float* mixed_, QB* mixed_xq_,
                          int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const float* STRATA_PDL_RESTRICT lo_f32 = lo_f32_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = warp * 2 + lane / 16;
    const int d = d0 + col;
    const int nb_q8 = hc_lr >> 5;

    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int q = 0; q < 2; ++q) {
            const int b = (lane >> 4) + q * 8;
            if (b >= nb_q8) break;
            const size_t wrow = (size_t) c * n_embd + (size_t) d;
            const uint16_t* wb = w_up + wrow * nb_q8 + b;
            const float dw0 = __uint_as_float(wb[0] << 16);
            const float dw1 = __uint_as_float(wb[1] << 16);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    const float xv0 = lo_f32[(size_t) t * (size_t) hc_lr + (size_t) b];
                    const float xv1 = lo_f32[(size_t) t * (size_t) hc_lr + (size_t) b + 16];
                    const float g = xn[((size_t) t * hc + c) * n_embd + (size_t) d];
                    acc[t] += fmaf(dw0, xv0, fmaf(dw1, xv1, g));
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                const float gt = warp_sum(acc[t]);
                if (lane == t) g_mine = gt;
            }
        }
        if (lane < rows) {
            mix_lane = fmaf(xn[((size_t) lane * hc + c) * n_embd + (size_t) d], q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (lane < rows) {
        const float mv = mix_lane * (1.0f / float(hc));
        mixed[(size_t) lane * n_embd + (size_t) d] = mv;
        if constexpr (QUANT) s_mix[lane][col] = mv;
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

// Q4_K fence-free 32-column GR up: 32 half-warps of 16 lanes compute all 32 columns in a single pass with 100% active lanes!
template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_q4k_fast_kernel(const Q4KB* __restrict__ w_up, const QB* lo_xq_,
                         const float* xn_, float* mixed_, QB* mixed_xq_,
                         int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT lo_xq = lo_xq_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = tid >> 4;   // 0..31
    const int sl = tid & 15;    // 0..15 within half-warp
    const int d = d0 + col;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 512) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 2 * (sl >> 2);
    const int q_lane = sl & 3;
    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t wrow = (size_t) c * n_embd + (size_t) d;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int kbx = 0; kbx < nb256; ++kbx) {
            const Q4KB* wb = w_up + wrow * nb256 + kbx;
            const uint8_t* q4 = wb->qs + 16 * bq8_offset + 4 * q_lane;
            int v[2] = {load_int_b2(q4, 0), load_int_b2(q4, 4)};
            uint16_t aux[2];
            q4_k_scale_min(wb->scales, bq8_offset, aux);
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
            const uint8_t* m = sc + 2;
            const half2 dm = wb->dm;
            const int b0 = (kbx << 3) + bq8_offset;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int u[4];
                    float d8[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int bi = b0 + i;
                        d8[i] = s_d8[t][bi];
                        u[2 * i + 0] = s_u[t][(bi << 3) + q_lane];
                        u[2 * i + 1] = s_u[t][(bi << 3) + q_lane + 4];
                    }
                    acc[t] += q4_vec_dot_q4k_impl(v, u, sc, m, dm, d8);
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                float gt = acc[t];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) gt += __shfl_xor_sync(0xffffffffu, gt, o);
                if (sl == t) g_mine = gt;
            }
        }
        if (sl < rows) {
            const float xv = xn[((size_t) sl * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (sl < rows) {
        const float mv = mix_lane * (1.0f / float(hc));
        mixed[(size_t) sl * n_embd + (size_t) d] = mv;
        if constexpr (QUANT) s_mix[sl][col] = mv;
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

// Q5_K fence-free 32-column GR up: same pattern as Q4K fast with Q5_K dequant.
template <int MAX_T, bool QUANT>
__global__ void __launch_bounds__(512)
q4_gr_up_q5k_fast_kernel(const Q5KB* __restrict__ w_up, const QB* lo_xq_,
                         const float* xn_, float* mixed_, QB* mixed_xq_,
                         int n_embd, int hc, int hc_lr, int rows) {
    pdl_trigger();
    pdl_wait();
    const QB* STRATA_PDL_RESTRICT lo_xq = lo_xq_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    QB* __restrict__ mixed_xq = mixed_xq_;
    __shared__ int s_u[MAX_T][16 * 8];
    __shared__ float s_d8[MAX_T][16];
    __shared__ float s_mix[MAX_T][32];

    const int d0 = blockIdx.x << 5;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = tid >> 4;
    const int sl = tid & 15;
    const int d = d0 + col;
    const int nb_q8 = hc_lr >> 5;
    const int nb256 = hc_lr >> 8;

    const int total_u = rows * nb_q8 * 8;
    for (int i = tid; i < total_u; i += 512) {
        const int u_per = nb_q8 * 8;
        const int t = i / u_per;
        const int rem = i - t * u_per;
        const int b = rem >> 3;
        const int q = rem & 7;
        const QB* xb = lo_xq + (size_t) t * nb_q8 + b;
        s_u[t][rem] = reinterpret_cast<const int*>(xb->qs)[q];
        if (q == 0) s_d8[t][b] = __low2float(xb->ds);
    }
    __syncthreads();

    const int bq8_offset = 2 * (sl >> 2);
    const int q_lane = sl & 3;
    float mix_lane = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t wrow = (size_t) c * n_embd + (size_t) d;
        float acc[MAX_T];
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
        for (int kbx = 0; kbx < nb256; ++kbx) {
            const Q5KB* wb = w_up + wrow * nb256 + kbx;
            const uint8_t* ql = wb->qs + 16 * bq8_offset + 4 * q_lane;
            const uint8_t* qh = wb->qh + 4 * q_lane;
            int vl[2] = {load_int_b2(ql, 0), load_int_b2(ql, 4)};
            int vh[2] = {load_int_b2(qh, 0) >> bq8_offset, load_int_b2(qh, 4) >> bq8_offset};
            uint16_t aux[2];
            q4_k_scale_min(wb->scales, bq8_offset, aux);
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(aux);
            const uint8_t* m = sc + 2;
            const half2 dm = wb->dm;
            const int b0 = (kbx << 3) + bq8_offset;
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < rows) {
                    int u[4];
                    float d8[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const int bi = b0 + i;
                        d8[i] = s_d8[t][bi];
                        u[2 * i + 0] = s_u[t][(bi << 3) + q_lane];
                        u[2 * i + 1] = s_u[t][(bi << 3) + q_lane + 4];
                    }
                    acc[t] += q4_vec_dot_q5k_impl(vl, vh, u, sc, m, dm, d8);
                }
            }
        }
        float g_mine = 0.0f;
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < rows) {
                float gt = acc[t];
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) gt += __shfl_xor_sync(0xffffffffu, gt, o);
                if (sl == t) g_mine = gt;
            }
        }
        if (sl < rows) {
            const float xv = xn[((size_t) sl * hc + c) * n_embd + (size_t) d];
            mix_lane = fmaf(xv, q4_sigmoid(g_mine), mix_lane);
        }
    }
    if (sl < rows) {
        const float mv = mix_lane * (1.0f / float(hc));
        mixed[(size_t) sl * n_embd + (size_t) d] = mv;
        if constexpr (QUANT) s_mix[sl][col] = mv;
    }
    if constexpr (QUANT) {
        __syncthreads();
        if (warp < rows) {
            q8_put(mixed_xq + (size_t) warp * (n_embd >> 5), d0 + lane, s_mix[warp][lane]);
        }
    }
}

// ---- 6D. Fused MoE Combine (Shared Gate + Routed Sum) + GR Tail Write (+ Optional DFlash2 Tap) ----

template <bool HAS_TAP>
__global__ void __launch_bounds__(128)
q4_moe_combine_gr_write_kernel(float* r,
                               const float* fo,
                               const float* sg,
                               const float* d,
                               const float* w,
                               const float* __restrict__ down_scale,
                               const int32_t* ids,
                               const float* inject,
                               float* tap_out,
                               int64_t tap_stride,
                               int n_embd, int n_used, int hc) {
    pdl_trigger();
    pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    const int t = blockIdx.y;
    const size_t first = (size_t) t * (size_t) n_used;

    float fo_i = fo[(size_t) t * (size_t) n_embd + (size_t) i] * q4_sigmoid(sg[t]);
    float s = 0.0f;
    for (int k = 0; k < n_used; ++k) {
        float wk = w[first + k];
        if (down_scale) wk *= down_scale[ids[first + k]];
        s += wk * d[(first + k) * (size_t) n_embd + (size_t) i];
    }
    fo_i += s;

    float tap_s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * (size_t) hc + (size_t) c] / float(hc));
        float* rp = r + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd + (size_t) i;
        const float rv = fmaf(fo_i, gw, *rp);
        *rp = rv;
        if constexpr (HAS_TAP) tap_s += rv;
    }
    if constexpr (HAS_TAP) {
        tap_out[(size_t) t * (size_t) tap_stride + (size_t) i] = tap_s / float(hc);
    }
}

// Vectorized 128-bit float4 MoE combine + GR tail write + optional DFlash2 tap (STRATA_POLY_GR_FAST=1).
// Bit-for-bit identical to q4_moe_combine_gr_write_kernel (0-ULP).
template <bool HAS_TAP>
__global__ void __launch_bounds__(32)
q4_moe_combine_gr_write_vec4_kernel(float4* r4_,
                                    const float4* fo4_,
                                    const float* sg_,
                                    const float4* d4_,
                                    const float* w_,
                                    const float* __restrict__ down_scale,
                                    const int32_t* ids_,
                                    const float* inject_,
                                    float4* tap4_,
                                    int64_t tap_stride4,
                                    int n4, int n_used, int hc) {
    pdl_trigger();
    pdl_wait();
    float4* STRATA_PDL_RESTRICT r4 = r4_;
    const float4* STRATA_PDL_RESTRICT fo4 = fo4_;
    const float* STRATA_PDL_RESTRICT sg = sg_;
    const float4* STRATA_PDL_RESTRICT d4 = d4_;
    const float* STRATA_PDL_RESTRICT w = w_;
    const int32_t* STRATA_PDL_RESTRICT ids = ids_;
    const float* STRATA_PDL_RESTRICT inject = inject_;
    float4* __restrict__ tap4 = tap4_;

    const int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= n4) return;
    const int t = blockIdx.y;
    const size_t first = (size_t) t * (size_t) n_used;

    const float g_sh = q4_sigmoid(sg[t]);
    const float4 f0 = fo4[(size_t) t * (size_t) n4 + (size_t) i4];
    float4 fo_v;
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    fo_v.x = f0.x * g_sh;
    fo_v.y = f0.y * g_sh;
    fo_v.z = f0.z * g_sh;
    fo_v.w = f0.w * g_sh;
#else
    fo_v.x = __fmul_rn(f0.x, g_sh);
    fo_v.y = __fmul_rn(f0.y, g_sh);
    fo_v.z = __fmul_rn(f0.z, g_sh);
    fo_v.w = __fmul_rn(f0.w, g_sh);
#endif

    float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int k = 0; k < n_used; ++k) {
        float wk = w[first + k];
        if (down_scale) wk *= down_scale[ids[first + k]];
        const float4 dk = d4[(first + k) * (size_t) n4 + (size_t) i4];
        s.x = fmaf(wk, dk.x, s.x);
        s.y = fmaf(wk, dk.y, s.y);
        s.z = fmaf(wk, dk.z, s.z);
        s.w = fmaf(wk, dk.w, s.w);
    }
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    fo_v.x += s.x;
    fo_v.y += s.y;
    fo_v.z += s.z;
    fo_v.w += s.w;
#else
    fo_v.x = __fadd_rn(fo_v.x, s.x);
    fo_v.y = __fadd_rn(fo_v.y, s.y);
    fo_v.z = __fadd_rn(fo_v.z, s.z);
    fo_v.w = __fadd_rn(fo_v.w, s.w);
#endif

    const float inv_hc = 1.0f / float(hc);
    float4 tap_s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int c = 0; c < hc; ++c) {
        const float gw = 2.0f * q4_sigmoid(inject[(size_t) t * (size_t) hc + (size_t) c] / float(hc));
        float4* rp = r4 + ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n4 + (size_t) i4;
        float4 rv = *rp;
        rv.x = fmaf(fo_v.x, gw, rv.x);
        rv.y = fmaf(fo_v.y, gw, rv.y);
        rv.z = fmaf(fo_v.z, gw, rv.z);
        rv.w = fmaf(fo_v.w, gw, rv.w);
        *rp = rv;
        if constexpr (HAS_TAP) {
            tap_s.x += rv.x;
            tap_s.y += rv.y;
            tap_s.z += rv.z;
            tap_s.w += rv.w;
        }
    }
    if constexpr (HAS_TAP) {
        (void) inv_hc;
        tap4[(size_t) t * (size_t) tap_stride4 + (size_t) i4] =
            make_float4(tap_s.x / float(hc), tap_s.y / float(hc), tap_s.z / float(hc), tap_s.w / float(hc));
    }
}

__global__ void __launch_bounds__(256)
q4_mul_sigmoid_q8_1_kernel(const float* att, const float* qg, QB* q8, int head_dim, int n_head) {
    pdl_trigger();
    pdl_wait();
    const int d_inner = n_head * head_dim;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= d_inner) return;
    const int t = blockIdx.y;
    const int h = idx / head_dim;
    const int d = idx - h * head_dim;
    const size_t att_i = (size_t) t * (size_t) d_inner + (size_t) idx;
    const size_t g_i = ((size_t) t * (size_t) n_head + (size_t) h) * (size_t) (2 * head_dim) + (size_t) head_dim + (size_t) d;
    const float y = att[att_i] * q4_sigmoid(qg[g_i]);
    q8_put(q8 + (size_t) t * (size_t) (d_inner >> 5), idx, y);
}

}  // namespace

std::atomic<int> g_gr_fast_override{-1};

bool q4_gr_fast_active() noexcept {
    const int ov = g_gr_fast_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_GR_FAST");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return env_on;
}

// ---- Host Launch Wrappers ----

void q4_gr_norm_quant(const float* r, const float* w_norm, float* xn, void* xq,
                      int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_norm_quant: quantized path requires n_embd % 32 == 0");
    if (xq) {
        launch_pdl(q4_gr_norm_kernel<false, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   const_cast<float*>(r), (const float*) nullptr, (const float*) nullptr, w_norm, xn, (QB*) xq,
                   n_embd, hc, eps, (float*) nullptr);
    } else {
        launch_pdl(q4_gr_norm_kernel<false, false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   const_cast<float*>(r), (const float*) nullptr, (const float*) nullptr, w_norm, xn, (QB*) nullptr,
                   n_embd, hc, eps, (float*) nullptr);
    }
    launched("q4_gr_norm_quant");
}

void q4_gr_write(float* r, const float* block_out, const float* inject,
                 int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    launch_pdl(q4_gr_write_kernel, dim3(rows * hc), dim3(256), 0, cs(stream), r, block_out, inject, n_embd, hc);
    launched("q4_gr_write");
}

void q4_gr_write_norm_quant(float* r, const float* block_out, const float* prev_inject,
                            const float* w_norm, float* xn, void* xq,
                            int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_write_norm_quant: quantized path requires n_embd % 32 == 0");
    if (xq) {
        launch_pdl(q4_gr_norm_kernel<true, true>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   r, block_out, prev_inject, w_norm, xn, (QB*) xq, n_embd, hc, eps, (float*) nullptr);
    } else {
        launch_pdl(q4_gr_norm_kernel<true, false>, dim3(rows * hc), dim3(256), 0, cs(stream),
                   r, block_out, prev_inject, w_norm, xn, (QB*) nullptr, n_embd, hc, eps, (float*) nullptr);
    }
    launched("q4_gr_write_norm_quant");
}

void q4_gr_split_silu_quant(const float* lo_inj, float* lo, void* lo_xq, float* inject,
                            int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_split_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq)
        q4_gr_silu_kernel<true, true><<<rows, 256, 0, cs(stream)>>>(lo_inj, lo, (QB*) lo_xq, inject, hc_lr, hc, lo_bf16);
    else
        q4_gr_silu_kernel<true, false><<<rows, 256, 0, cs(stream)>>>(lo_inj, lo, nullptr, inject, hc_lr, hc, lo_bf16);
    launched("q4_gr_split_silu_quant");
}

void q4_gr_silu_quant(float* lo, void* lo_xq, int hc_lr, int hc, int rows, void* stream, uint16_t* lo_bf16) {
    if (rows <= 0) return;
    if (lo_xq && (hc_lr % 32 != 0))
        throw std::invalid_argument("q4_gr_silu_quant: quantized path requires hc_lr % 32 == 0");
    if (lo_xq)
        q4_gr_silu_kernel<false, true><<<rows, 256, 0, cs(stream)>>>(nullptr, lo, (QB*) lo_xq, nullptr, hc_lr, hc, lo_bf16);
    else
        q4_gr_silu_kernel<false, false><<<rows, 256, 0, cs(stream)>>>(nullptr, lo, nullptr, nullptr, hc_lr, hc, lo_bf16);
    launched("q4_gr_silu_quant");
}

void q4_gr_gate_mean_quant(const float* xn, const float* gate, float* mixed, void* mixed_xq,
                           int n_embd, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    if (mixed_xq && (n_embd % 32 != 0))
        throw std::invalid_argument("q4_gr_gate_mean_quant: quantized path requires n_embd % 32 == 0");
    if (mixed_xq) {
        if (hc == 4)
            q4_gr_gate_mean_kernel<true, 4><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, (QB*) mixed_xq, n_embd, 4);
        else
            q4_gr_gate_mean_kernel<true, 0><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, (QB*) mixed_xq, n_embd, hc);
    } else {
        if (hc == 4)
            q4_gr_gate_mean_kernel<false, 4><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, nullptr, n_embd, 4);
        else
            q4_gr_gate_mean_kernel<false, 0><<<rows, 256, 0, cs(stream)>>>(xn, gate, mixed, nullptr, n_embd, hc);
    }
    launched("q4_gr_gate_mean_quant");
}

void q4_gr_norm_rs_quant(float* r, const float* block_out, const float* prev_inject, const float* w_norm,
                         float* rs, float* xn, void* xq, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (xq && n_embd % 32 != 0)
        throw std::invalid_argument("q4_gr_norm_rs_quant: quantized path requires n_embd % 32 == 0");

    const dim3 grid(rows * hc), block(256);
    float* bo = const_cast<float*>(block_out);
    if (block_out && xq)
        launch_pdl(q4_gr_norm_kernel<true, true>, grid, block, 0, cs(stream), r, bo, prev_inject, w_norm, xn, (QB*) xq,
                   n_embd, hc, eps, rs);
    else if (block_out)
        launch_pdl(q4_gr_norm_kernel<true, false>, grid, block, 0, cs(stream), r, bo, prev_inject, w_norm, xn,
                   (QB*) nullptr, n_embd, hc, eps, rs);
    else if (xq)
        launch_pdl(q4_gr_norm_kernel<false, true>, grid, block, 0, cs(stream), r, (const float*) nullptr,
                   (const float*) nullptr, w_norm, xn, (QB*) xq, n_embd, hc, eps, rs);
    else
        launch_pdl(q4_gr_norm_kernel<false, false>, grid, block, 0, cs(stream), r, (const float*) nullptr,
                   (const float*) nullptr, w_norm, xn, (QB*) nullptr, n_embd, hc, eps, rs);
    launched("q4_gr_norm_rs_quant");
}

bool q4_gr_up_mean_tc(const uint16_t* lo, const uint16_t* wup, const float* r, const float* rs, const float* w_norm,
                      float* mixed, void* mixed_xq, int n, int n_embd, int hc, int k, void* stream) {
#if defined(__HIPCC__)
    (void) lo, (void) wup, (void) r, (void) rs, (void) w_norm, (void) mixed, (void) mixed_xq, (void) n, (void) n_embd,
        (void) hc, (void) k, (void) stream;
    return false;
#else
    const auto a16 = [](const void* p) { return ((uintptr_t) p & 15u) == 0; };
    const auto a8 = [](const void* p) { return ((uintptr_t) p & 7u) == 0; };
    if (!q4_device_sm80() || n <= 0 || hc != 4 || n_embd % 32 != 0 || k % 32 != 0 || !lo || !wup || !a16(lo) ||
        !a16(wup) || !a16(r) || !a16(rs) || !a8(w_norm) || !a8(mixed) || ((uintptr_t) mixed_xq & 3u) != 0)
        return false;
    const dim3 grid((unsigned) (n_embd / 32), (unsigned) ((n + 127) / 128));
    if (mixed_xq)
        q4_gr_up_mean_tc_kernel<true><<<grid, 256, 0, cs(stream)>>>(lo, wup, r, rs, w_norm, mixed, (QB*) mixed_xq, n, n_embd, k);
    else
        q4_gr_up_mean_tc_kernel<false><<<grid, 256, 0, cs(stream)>>>(lo, wup, r, rs, w_norm, mixed, nullptr, n, n_embd, k);
    launched("q4_gr_up_mean_tc");
    return true;
#endif
}

void q4_ple_gate_norm(const float* ple_k, const float* ple_v, const float* hidden,
                      const float* w_norm_key, const float* w_norm_query, const float* w_norm_conv,
                      float* gated, float* conv_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    q4_ple_gate_norm_kernel<<<rows * hc, 256, 0, cs(stream)>>>(
        ple_k, ple_v, hidden, w_norm_key, w_norm_query, w_norm_conv, gated, conv_in, n_embd, hc, eps);
    launched("q4_ple_gate_norm");
}

void q4_ple_conv_res(const float* conv_in, const float* gated, const float* w_conv,
                     float* hist, float* hidden, int channels, int conv_k, int dil, int rows,
                     void* stream, float* snap, size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res: hist_len must be 1..16");
    if (rows >= 32 && (!snap || !snaps)) {
        q4_ple_conv_res_batch_kernel<<<dim3(grid_div(channels, 256), rows), 256, 0, cs(stream)>>>(
            conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil);
        q4_ple_hist_update_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
            conv_in, hist, channels, hlen, rows);
    } else {
        q4_ple_conv_res_kernel<<<grid_div(channels, 256), 256, 0, cs(stream)>>>(
            conv_in, gated, w_conv, hist, hidden, channels, conv_k, dil, rows, snap, stride, snaps);
    }
    launched("q4_ple_conv_res");
}

void q4_ple_conv_res_seqs(const float* conv_in, const float* gated, const float* w_conv,
                          const SeqStates& seqs, float* hidden, int channels, int conv_k, int dil, void* stream) {
    if (seqs.n < 1 || seqs.n > SeqStates::kMax)
        throw std::invalid_argument("q4_ple_conv_res_seqs: 1 to 32 sequences");
    const int hlen = (conv_k - 1) * dil;
    if (hlen <= 0 || hlen > 16) throw std::invalid_argument("q4_ple_conv_res_seqs: hist_len must be 1..16");
    q4_ple_conv_res_seqs_kernel<<<dim3(grid_div(channels, 256), seqs.n), 256, 0, cs(stream)>>>(
        conv_in, gated, w_conv, seqs, hidden, channels, conv_k, dil);
    launched("q4_ple_conv_res_seqs");
}

void q4_idx_store_pool(const float* idx_kraw, const float* w_k_norm, float* idx_raw_ring, float* idx_pool,
                       int idx_dim, int idx_block, int n_rot, float theta_scale, int sections,
                       int64_t pos, int64_t turn0, int rows, float eps, void* stream,
                       const long long* at, const int32_t* block_axes) {
    if (rows <= 0) return;
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool: idx_dim must be a multiple of 32 up to 256");
    if (rows <= kIdxRawRing - idx_block) {
        q4_idx_store_pool_small_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, at, block_axes);
    } else {
        if (at) throw std::invalid_argument("q4_idx_store_pool: device `at` is only for small decode/window rows");
        q4_idx_pool_only_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
            idx_kraw, w_k_norm, idx_raw_ring, idx_pool, idx_dim, idx_block, n_rot, theta_scale, sections,
            (long long) pos, (long long) turn0, eps, block_axes);
        q4_idx_save_tail_kernel<<<1, idx_dim, 0, cs(stream)>>>(
            idx_kraw, idx_raw_ring, idx_dim, idx_block, (long long) pos, rows);
    }
    launched("q4_idx_store_pool");
}

void q4_idx_store_pool_seqs(const float* idx_kraw, const float* w_k_norm, const Q4IdxSeqs& seqs,
                            const long long* at, int idx_dim, int idx_block, int n_rot, float theta_scale,
                            int sections, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    if (rows > Q4IdxSeqs::kMax) throw std::invalid_argument("q4_idx_store_pool_seqs: too many rows");
    if (idx_dim <= 0 || idx_dim > 256 || (idx_dim % WARP) != 0)
        throw std::invalid_argument("q4_idx_store_pool_seqs: bad idx_dim");
    q4_idx_store_pool_seqs_kernel<<<rows, idx_dim, 0, cs(stream)>>>(
        idx_kraw, w_k_norm, seqs, at, idx_dim, idx_block, n_rot, theta_scale, sections, eps);
    launched("q4_idx_store_pool_seqs");
}

void q4_qsa_score(const float* idx_q, const float* idx_pool, float* score, int score_stride,
                  int max_blocks, int idx_heads, int idx_dim, int idx_block,
                  int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0 || max_blocks <= 0) return;
    const dim3 blocks(grid_div(max_blocks, 8), rows);
    q4_qsa_score_kernel<<<blocks, 256, 0, cs(stream)>>>(
        idx_q, idx_pool, score, score_stride, max_blocks, idx_heads, idx_dim, idx_block, (long long) pos, at);
    launched("q4_qsa_score");
}

void q4_qsa_topk(const float* score, int score_stride, int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                 int top_blocks, int idx_block, int64_t pos, int rows, void* stream, const long long* at) {
    if (rows <= 0) return;
    q4_qsa_topk_kernel<<<rows, 256, 0, cs(stream)>>>(
        score, score_stride, sel_ids, sel_cap, sel_count, top_blocks, idx_block, (long long) pos, at);
    launched("q4_qsa_topk");
}

void q4_qsa_attend(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                   const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                   float* out, float* part_buf, size_t part_floats,
                   int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                   Kvq4 kq4, Kvq4 vq4) {
    if (rows <= 0) return;
    const int G = n_head / n_kv;
    if (dim <= 0 || dim > 256 || (dim % 32) != 0 || G < 1 || G > 16 || n_head % n_kv != 0)
        throw std::invalid_argument("q4_qsa_attend: unsupported head geometry");
    if ((kq8.codes && kq4.quants) || (vq8.codes && vq4.quants))
        throw std::invalid_argument("q4_qsa_attend: a cache is q8 or q4, never both");
    const bool is_q8 = (kq8.codes != nullptr && vq8.codes != nullptr);
    const bool is_q4 = (kq4.quants != nullptr && kq4.scales != nullptr && vq4.quants != nullptr &&
                        vq4.scales != nullptr);
    const int n_chunks = (sel_cap + kQsaChunk - 1) / kQsaChunk;
    const size_t acc_floats = (size_t) rows * n_head * n_chunks * dim;
    const size_t ml_floats = (size_t) rows * n_head * n_chunks;
    const size_t need_floats = acc_floats + 2 * ml_floats;

    if (rows <= 16 && part_buf != nullptr && part_floats >= need_floats) {
        float* part_acc = part_buf;
        float* part_m = part_buf + acc_floats;
        float* part_l = part_m + ml_floats;
        const dim3 blocks(n_chunks, n_kv, rows);
        if (is_q4) {
            if (G <= 8)
                q4_qsa_attend_split_kernel<2, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, Kvq8{}, Kvq8{}, kq4, vq4, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_split_kernel<2, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, Kvq8{}, Kvq8{}, kq4, vq4, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        } else if (is_q8) {
            if (G <= 8)
                q4_qsa_attend_split_kernel<1, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, Kvq4{}, Kvq4{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_split_kernel<1, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, Kvq4{}, Kvq4{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        } else {
            if (G <= 8)
                q4_qsa_attend_split_kernel<0, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, Kvq4{}, Kvq4{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_split_kernel<0, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, Kvq4{}, Kvq4{}, sel_ids, sel_cap, sel_count,
                    part_acc, part_m, part_l, n_chunks, dim, n_head, n_kv, scale, ring);
        }
        q4_qsa_merge_kernel<<<dim3(n_head, rows), 256, 0, cs(stream)>>>(
            part_acc, part_m, part_l, out, n_chunks, dim, n_head);
    } else {
        const dim3 blocks(n_kv, rows);
        if (is_q4) {
            if (G <= 8)
                q4_qsa_attend_batch_kernel<2, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, Kvq8{}, Kvq8{}, kq4, vq4, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<2, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, Kvq8{}, Kvq8{}, kq4, vq4, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        } else if (is_q8) {
            if (G <= 8)
                q4_qsa_attend_batch_kernel<1, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, Kvq4{}, Kvq4{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<1, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, nullptr, nullptr, kq8, vq8, Kvq4{}, Kvq4{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        } else {
            if (G <= 8)
                q4_qsa_attend_batch_kernel<0, 8><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, Kvq4{}, Kvq4{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
            else
                q4_qsa_attend_batch_kernel<0, 16><<<blocks, 256, 0, cs(stream)>>>(
                    q, keys, vals, Kvq8{}, Kvq8{}, Kvq4{}, Kvq4{}, sel_ids, sel_cap, sel_count,
                    out, dim, n_head, n_kv, scale, ring);
        }
    }
    launched("q4_qsa_attend");
}

void q4_mtp_eh_concat(const float* e, const float* h, const float* w_enorm, const float* w_hnorm,
                      float* eh_in, int n_embd, int hc, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    q4_mtp_eh_concat_kernel<<<rows * hc, 256, 0, cs(stream)>>>(
        e, h, w_enorm, w_hnorm, eh_in, n_embd, hc, eps);
    launched("q4_mtp_eh_concat");
}

void q4_split_2d(const float* in, float* out_a, float* out_b, int na, int nb, int rows, void* stream) {
    if (rows <= 0) return;
    const size_t total = (size_t) rows * (na + nb);
    q4_split_2d_kernel<<<grid_div(total, 256), 256, 0, cs(stream)>>>(in, out_a, out_b, na, nb, rows);
    launched("q4_split_2d");
}

void q4_gdn_decode_fused(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                         float* past, float* qkv_tmp, float* alpha_tmp, float* beta_tmp,
                         const float* dt, const float* a, float* state, const float* o_norm,
                         float* out, void* out_xq, int s_dim, int v_heads, int k_heads, int rows,
                         float eps, void* stream, float* snap_past, float* snap_state,
                         size_t stride, unsigned snaps) {
    if (rows <= 0) return;
    if (s_dim != 128)
        throw std::invalid_argument("q4_gdn_decode_fused: requires s_dim == 128");
    const int conv_heads = 2 * k_heads + v_heads;
    const int conv_dim = conv_heads * s_dim;
    const unsigned sn_p = snap_past ? snaps : 0u;
    const unsigned sn_s = snap_state ? snaps : 0u;

    launch_pdl(q4_gdn_conv_l2_gates_kernel, dim3(conv_heads + 1), dim3(s_dim), 0, cs(stream),
               qkv_gate, beta_alpha, conv_w, past, qkv_tmp, alpha_tmp, beta_tmp, dt, a,
               s_dim, k_heads, v_heads, rows, eps, snap_past, stride, sn_p);
    launched("q4_gdn_conv_l2_gates");

    const int columns = std::min(s_dim, 128 / WARP);
    const int blocks = v_heads * ((s_dim + columns - 1) / columns);
    const int threads = columns * WARP;
    launch_pdl(q4_gdn_state_reg_kernel<4>, dim3(blocks), dim3(threads), 0, cs(stream),
               qkv_tmp, alpha_tmp, beta_tmp, state, out, s_dim, v_heads, k_heads, rows, snap_state, stride, sn_s);
    launched("q4_gdn_state_reg");

    if (out_xq)
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<true>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) out_xq, s_dim, v_heads, conv_dim, eps);
    else
        launch_pdl(q4_gdn_out_sigmoid_quant_kernel<false>, dim3(rows * v_heads), dim3(s_dim), 0, cs(stream),
                   out, qkv_gate, o_norm, (QB*) nullptr, s_dim, v_heads, conv_dim, eps);
    launched("q4_gdn_out_sigmoid_quant");
}

void q4_swiglu_clamp_q8_1(const float* gate, const float* up, void* q8, int n, int rows, float limit, void* stream) {
    if (rows <= 0) return;
    if (n % 32 != 0) throw std::invalid_argument("q4_swiglu_clamp_q8_1: requires n % 32 == 0");
    launch_pdl(q4_swiglu_clamp_q8_1_kernel, dim3(grid_div(n, 256), rows), dim3(256), 0, cs(stream),
               gate, up, (QB*) q8, n, limit);
    launched("q4_swiglu_clamp_q8_1");
}

template <int MAX_T>
void launch_gr_down_q8(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                       int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q8_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q8_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_down_q6k(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                        int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q6k_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q6KB*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q6k_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q6KB*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_down_bf16(const void* w, const float* xn_f32, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                         int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_bf16_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const uint16_t*) w, xn_f32, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_bf16_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const uint16_t*) w, xn_f32, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_up_q6k(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                      unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q6k_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q6k_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q8(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                     unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q8_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q8_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_bf16(const void* w_up, const float* lo_f32, const float* xn, float* mixed, void* mixed_xq,
                       unsigned* q8_cnt, int blocks, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_bf16_kernel<MAX_T, true>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) mixed_xq, q8_cnt, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_bf16_kernel<MAX_T, false>, dim3(blocks), dim3(128), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) nullptr, (unsigned*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_down_q4k(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                        int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q4k_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q4KB*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q4k_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q4KB*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_down_q5k(const void* w, const void* xn_xq, float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                        int n_out, int hc_dim, int hc_lr, int hc, int rows, void* stream) {
    if (lo_xq)
        launch_pdl(q4_gr_down_q5k_kernel<MAX_T, true>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q5KB*) w, (const QB*) xn_xq, lo, (QB*) lo_xq, inject, q8_cnt, hc_dim, hc_lr, hc, rows);
    else
        launch_pdl(q4_gr_down_q5k_kernel<MAX_T, false>, dim3(n_out), dim3(128), 0, cs(stream),
                   (const Q5KB*) w, (const QB*) xn_xq, lo, (QB*) nullptr, inject, (unsigned*) nullptr, hc_dim, hc_lr, hc, rows);
}

template <int MAX_T>
void launch_gr_up_q6k_fast(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                           int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q6k_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q6k_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q8_fast(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                          int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q8_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q8_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q80B*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q4k_fast(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                           int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q4k_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q4KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q4k_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q4KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_q5k_fast(const void* w_up, const void* lo_xq, const float* xn, float* mixed, void* mixed_xq,
                           int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_q5k_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q5KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_q5k_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const Q5KB*) w_up, (const QB*) lo_xq, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

template <int MAX_T>
void launch_gr_up_bf16_fast(const void* w_up, const float* lo_f32, const float* xn, float* mixed, void* mixed_xq,
                            int blocks32, int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (mixed_xq)
        launch_pdl(q4_gr_up_bf16_fast_kernel<MAX_T, true>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) mixed_xq, n_embd, hc, hc_lr, rows);
    else
        launch_pdl(q4_gr_up_bf16_fast_kernel<MAX_T, false>, dim3(blocks32), dim3(512), 0, cs(stream),
                   (const uint16_t*) w_up, lo_f32, xn, mixed, (QB*) nullptr, n_embd, hc, hc_lr, rows);
}

void q4_gr_fast_override(int mode) {
    g_gr_fast_override.store(mode, std::memory_order_relaxed);
}

bool q4_gr_down_q8_mma(const void* w, const void* xn_xq,
                       float* lo, void* lo_xq, float* inject, float* splitk_scratch, size_t scratch_floats,
                       int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream) {
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    static const bool gr_down_mma_on = [] {
        const char* v = std::getenv("STRATA_POLY_GR_DOWN_MMA");
        return !(v && v[0] == '0');
    }();
    static const bool gr_down_mma_sm80 = [] {
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, q4_gr_down_q8_mma_splitk_kernel<1>) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return attr.binaryVersion >= 80 || attr.ptxVersion >= 80;
    }();
    const int ov = g_gr_fast_override.load(std::memory_order_relaxed);
    if (!gr_down_mma_on || ov == 0) return false;
    if (!w || !xn_xq || !lo || !splitk_scratch) return false;
    if (rows < 1 || rows > 16 || hc < 1 || hc > 32 || hc_lr <= 0 || (hc_lr % 32) != 0 || hc_dim <= 0 || (hc_dim % 128) != 0)
        return false;
    if (lo_xq != nullptr && lo_xq == xn_xq) return false;
    if (!q4_device_sm80() || !gr_down_mma_sm80) return false;

    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    const int nb = hc_dim >> 5;
    int split_k = 1;
    if (nb >= 128 && (nb % 32) == 0 && (size_t) 8 * (size_t) n_out * (size_t) rows <= scratch_floats) split_k = 8;
    else if (nb >= 32 && (nb % 16) == 0 && (size_t) 4 * (size_t) n_out * (size_t) rows <= scratch_floats) split_k = 4;
    else if ((nb % 4) == 0 && (size_t) n_out * (size_t) rows <= scratch_floats) split_k = 1;
    else return false;

    const int n_tiles16 = (n_out + 15) >> 4;
    if (rows <= 8) {
        launch_pdl(q4_gr_down_q8_mma_splitk_kernel<1>, dim3((unsigned) n_tiles16, (unsigned) split_k), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, splitk_scratch, n_out, hc_dim, rows, split_k);
    } else {
        launch_pdl(q4_gr_down_q8_mma_splitk_kernel<2>, dim3((unsigned) n_tiles16, (unsigned) split_k), dim3(128), 0, cs(stream),
                   (const Q80B*) w, (const QB*) xn_xq, splitk_scratch, n_out, hc_dim, rows, split_k);
    }
    launched("q4_gr_down_q8_mma_splitk");

    const int n_red_blks = (hc_lr >> 5) + (has_inject ? 1 : 0);
    if (lo_xq != nullptr) {
        launch_pdl(q4_gr_down_reduce_silu_q8_kernel<true>, dim3((unsigned) n_red_blks, (unsigned) rows), dim3(32), 0, cs(stream),
                   splitk_scratch, lo, (QB*) lo_xq, has_inject ? inject : nullptr, n_out, hc_lr, hc, split_k);
    } else {
        launch_pdl(q4_gr_down_reduce_silu_q8_kernel<false>, dim3((unsigned) n_red_blks, (unsigned) rows), dim3(32), 0, cs(stream),
                   splitk_scratch, lo, (QB*) nullptr, has_inject ? inject : nullptr, n_out, hc_lr, hc, split_k);
    }
    launched("q4_gr_down_reduce_silu_q8");
    return true;
#else
    (void) w; (void) xn_xq; (void) lo; (void) lo_xq; (void) inject; (void) splitk_scratch; (void) scratch_floats;
    (void) hc_dim; (void) hc_lr; (void) hc; (void) has_inject; (void) rows; (void) stream;
    return false;
#endif
}

bool q4_gr_down_silu_quant(int w_type, const void* w, const void* xn_xq, const float* xn_f32,
                           float* lo, void* lo_xq, float* inject, unsigned* q8_cnt,
                           int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream) {
    if (rows < 1 || rows > 8 || hc < 1 || hc > 8 || hc_lr <= 0 || (hc_lr % 32) != 0) return false;
    const bool fast = q4_gr_fast_active();
    if (lo_xq != nullptr && (lo_xq == xn_xq || (!fast && q8_cnt == nullptr))) return false;
    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    void* const inline_q8 = fast ? nullptr : lo_xq;
    unsigned* const inline_cnt = fast ? nullptr : q8_cnt;

    auto finish_fast_q8 = [&]() {
        if (fast && lo_xq != nullptr) {
            launch_pdl(q4_gr_quant_lo_pdl_kernel, dim3(grid_div(hc_lr, 256), rows), dim3(256), 0, cs(stream),
                       lo, (QB*) lo_xq, hc_lr);
            launched("q4_gr_quant_lo_pdl");
        }
    };

    if (w_type == kTypeQ8_0_Id) {
        if (!xn_xq || (hc_dim % 32) != 0) return false;
        if (rows == 1) launch_gr_down_q8<1>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q8<2>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q8<4>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q8<8>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q8");
        finish_fast_q8();
        return true;
    }
    if (w_type == kTypeQ6_K_Id) {
        if (!xn_xq || (hc_dim % 256) != 0) return false;
        if (rows == 1) launch_gr_down_q6k<1>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q6k<2>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q6k<4>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q6k<8>(w, xn_xq, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q6k");
        finish_fast_q8();
        return true;
    }
    if (fast && w_type == kTypeQ4_K_Id) {
        if (!xn_xq || (hc_dim % 256) != 0) return false;
        if (rows == 1) launch_gr_down_q4k<1>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q4k<2>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q4k<4>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q4k<8>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q4k");
        finish_fast_q8();
        return true;
    }
    if (fast && w_type == kTypeQ5_K_Id) {
        if (!xn_xq || (hc_dim % 256) != 0) return false;
        if (rows == 1) launch_gr_down_q5k<1>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_q5k<2>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_q5k<4>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_q5k<8>(w, xn_xq, lo, nullptr, inject, nullptr, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_q5k");
        finish_fast_q8();
        return true;
    }
    if (w_type == kTypeBF16_Id) {
        if (!xn_f32 || (hc_dim % 8) != 0 || ((((uintptr_t) w | (uintptr_t) xn_f32) & 15u) != 0)) return false;
        if (rows == 1) launch_gr_down_bf16<1>(w, xn_f32, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 2) launch_gr_down_bf16<2>(w, xn_f32, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else if (rows <= 4) launch_gr_down_bf16<4>(w, xn_f32, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        else launch_gr_down_bf16<8>(w, xn_f32, lo, inline_q8, inject, inline_cnt, n_out, hc_dim, hc_lr, hc, rows, stream);
        launched("q4_gr_down_bf16");
        finish_fast_q8();
        return true;
    }
    return false;
}

bool q4_gr_up_gate_mean_quant(int w_type, const void* w_up, const void* lo_xq, const float* lo_f32,
                              const float* xn, float* mixed, void* mixed_xq, unsigned* q8_cnt,
                              int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (rows < 1 || rows > 16 || hc < 1 || hc > 8 || n_embd <= 0 || (n_embd % 4) != 0 || hc_lr <= 0 || hc_lr > 512)
        return false;
    const bool fast = q4_gr_fast_active() && ((n_embd % 32) == 0);
    if (rows > 8) return false;
    if (mixed_xq != nullptr && ((n_embd % 32) != 0 || (!fast && q8_cnt == nullptr))) return false;

    const auto finish_fast_mixed_q8 = [&]() {
        if (mixed_xq != nullptr) {
            launch_pdl(q4_gr_quant_lo_pdl_kernel, dim3(grid_div(n_embd, 256), rows), dim3(256), 0, cs(stream),
                       mixed, (QB*) mixed_xq, n_embd);
            launched("q4_gr_quant_mixed_pdl");
        }
    };

    if (fast) {
        const int blocks32 = n_embd >> 5;
        const int force_col32 = g_gr_fast_override.load(std::memory_order_relaxed) == 2;
        if (rows > 8) return false;
        if (w_type == kTypeQ6_K_Id) {
            if (!lo_xq || (hc_lr % 256) != 0) return false;
            if (rows == 1) launch_gr_up_q6k_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 2) launch_gr_up_q6k_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 4) launch_gr_up_q6k_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else launch_gr_up_q6k_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            launched("q4_gr_up_q6k_fast");
            finish_fast_mixed_q8();
            return true;
        }
        if (w_type == kTypeQ8_0_Id) {
            if (!lo_xq || (hc_lr % 32) != 0) return false;
            if (rows == 1) launch_gr_up_q8_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 2) launch_gr_up_q8_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 4) launch_gr_up_q8_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else launch_gr_up_q8_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            launched("q4_gr_up_q8_fast");
            finish_fast_mixed_q8();
            return true;
        }
        if (w_type == kTypeQ4_K_Id) {
            if (!lo_xq || (hc_lr % 256) != 0) return false;
            if (rows == 1) launch_gr_up_q4k_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 2) launch_gr_up_q4k_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 4) launch_gr_up_q4k_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else launch_gr_up_q4k_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            launched("q4_gr_up_q4k_fast");
            finish_fast_mixed_q8();
            return true;
        }
        if (w_type == kTypeQ5_K_Id) {
            if (!lo_xq || (hc_lr % 256) != 0) return false;
            if (rows == 1) launch_gr_up_q5k_fast<1>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 2) launch_gr_up_q5k_fast<2>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 4) launch_gr_up_q5k_fast<4>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else launch_gr_up_q5k_fast<8>(w_up, lo_xq, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            launched("q4_gr_up_q5k_fast");
            finish_fast_mixed_q8();
            return true;
        }
        if (w_type == kTypeBF16_Id) {
            if (!lo_f32 || (hc_lr % 8) != 0 || (((uintptr_t) w_up & 15u) != 0)) return false;
            if (rows == 1) launch_gr_up_bf16_fast<1>(w_up, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 2) launch_gr_up_bf16_fast<2>(w_up, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else if (rows <= 4) launch_gr_up_bf16_fast<4>(w_up, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            else launch_gr_up_bf16_fast<8>(w_up, lo_f32, xn, mixed, mixed_xq, blocks32, n_embd, hc, hc_lr, rows, stream);
            launched("q4_gr_up_bf16_fast");
            finish_fast_mixed_q8();
            return true;
        }
        return false;
    }

    const int blocks = n_embd >> 2;

    if (w_type == kTypeQ6_K_Id) {
        if (!lo_xq || (hc_lr % 256) != 0) return false;
#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
        static const bool gr_mma_on = [] {
            const char* v = std::getenv("STRATA_POLY_GR_MMA");
            return !(v && v[0] == '0');
        }();
        static const bool gr_mma_kernel_sm80 = [] {
            cudaFuncAttributes attr{};
            if (cudaFuncGetAttributes(&attr, q4_gr_up_q6k_mma_nt_kernel<1>) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            return attr.binaryVersion >= 80 || attr.ptxVersion >= 80;
        }();
        const int ov = g_gr_fast_override.load(std::memory_order_relaxed);
        if (((gr_mma_on && ov < 0) || ov == 3) && rows >= 3 && rows <= 16 && (n_embd % 16) == 0 && q4_device_sm80() && gr_mma_kernel_sm80) {
            if (rows <= 8)
                launch_pdl(q4_gr_up_q6k_mma_nt_kernel<1>, dim3(n_embd >> 4), dim3(128), 0, cs(stream),
                           (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, n_embd, hc, hc_lr, rows);
            else
                launch_pdl(q4_gr_up_q6k_mma_nt_kernel<2>, dim3(n_embd >> 4), dim3(128), 0, cs(stream),
                           (const Q6KB*) w_up, (const QB*) lo_xq, xn, mixed, n_embd, hc, hc_lr, rows);
            launched("q4_gr_up_q6k_mma");
            finish_fast_mixed_q8();
            return true;
        }
        if (rows > 8) return false;
#endif
        if (rows == 1) launch_gr_up_q6k<1>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_q6k<2>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_q6k<4>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_q6k<8>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_q6k");
        return true;
    }
    if (w_type == kTypeQ8_0_Id) {
        if (!lo_xq || (hc_lr % 32) != 0) return false;
        if (rows > 8) return false;
        if (rows == 1) launch_gr_up_q8<1>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_q8<2>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_q8<4>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_q8<8>(w_up, lo_xq, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_q8");
        return true;
    }
    if (w_type == kTypeBF16_Id) {
        if (!lo_f32 || (hc_lr % 8) != 0 || (((uintptr_t) w_up & 15u) != 0)) return false;
        if (rows > 8) return false;
        if (rows == 1) launch_gr_up_bf16<1>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 2) launch_gr_up_bf16<2>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else if (rows <= 4) launch_gr_up_bf16<4>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        else launch_gr_up_bf16<8>(w_up, lo_f32, xn, mixed, mixed_xq, q8_cnt, blocks, n_embd, hc, hc_lr, rows, stream);
        launched("q4_gr_up_bf16");
        return true;
    }
    return false;
}

void q4_moe_combine_gr_write(float* r, const float* fo, const float* sg, const float* d,
                             const float* w, const float* down_scale, const int32_t* ids,
                             const float* inject, float* tap_out, int64_t tap_stride,
                             int n_embd, int n_used, int hc, int rows, void* stream) {
    if (rows <= 0) return;
    const bool vec4_ok = q4_gr_fast_active() && (n_embd & 3) == 0 &&
                         ((((uintptr_t) r | (uintptr_t) fo | (uintptr_t) d) & 15u) == 0) &&
                         (tap_out == nullptr || ((((uintptr_t) tap_out) & 15u) == 0 && (tap_stride & 3) == 0));
    if (vec4_ok) {
        const int n4 = n_embd >> 2;
        const dim3 blocks(grid_div(n4, 32), rows);
        if (tap_out != nullptr) {
            launch_pdl(q4_moe_combine_gr_write_vec4_kernel<true>, blocks, dim3(32), 0, cs(stream),
                       reinterpret_cast<float4*>(r), reinterpret_cast<const float4*>(fo), sg,
                       reinterpret_cast<const float4*>(d), w, down_scale, ids, inject,
                       reinterpret_cast<float4*>(tap_out), tap_stride >> 2, n4, n_used, hc);
        } else {
            launch_pdl(q4_moe_combine_gr_write_vec4_kernel<false>, blocks, dim3(32), 0, cs(stream),
                       reinterpret_cast<float4*>(r), reinterpret_cast<const float4*>(fo), sg,
                       reinterpret_cast<const float4*>(d), w, down_scale, ids, inject,
                       (float4*) nullptr, int64_t(0), n4, n_used, hc);
        }
        launched("q4_moe_combine_gr_write_vec4");
        return;
    }
    const dim3 blocks(grid_div(n_embd, 128), rows);
    if (tap_out != nullptr) {
        launch_pdl(q4_moe_combine_gr_write_kernel<true>, blocks, dim3(128), 0, cs(stream),
                   r, fo, sg, d, w, down_scale, ids, inject, tap_out, tap_stride, n_embd, n_used, hc);
    } else {
        launch_pdl(q4_moe_combine_gr_write_kernel<false>, blocks, dim3(128), 0, cs(stream),
                   r, fo, sg, d, w, down_scale, ids, inject, (float*) nullptr, int64_t(0), n_embd, n_used, hc);
    }
    launched("q4_moe_combine_gr_write");
}

void q4_mul_sigmoid_q8_1(const float* att, const float* qg, void* q8, int head_dim, int n_head, int rows, void* stream) {
    if (rows <= 0) return;
    const int d_inner = n_head * head_dim;
    if (d_inner % 32 != 0) throw std::invalid_argument("q4_mul_sigmoid_q8_1: requires n_head * head_dim % 32 == 0");
    launch_pdl(q4_mul_sigmoid_q8_1_kernel, dim3(grid_div(d_inner, 256), rows), dim3(256), 0, cs(stream),
               att, qg, (QB*) q8, head_dim, n_head);
    launched("q4_mul_sigmoid_q8_1");
}

}  // namespace strata::poly

