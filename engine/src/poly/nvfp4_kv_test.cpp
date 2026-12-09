// NVFP4 KV cache layout: the row/slot byte arithmetic of qwen4_kv_nvfp4.hpp (host only; no card needed).

#include "strata/poly/qwen4_kv_nvfp4.hpp"

#include <cstdio>

using namespace strata::poly;

namespace {

int failed = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failed;
    }
}

}  // namespace

int main() {
    check(kKvNvfp4Group == 16, "a scale covers 16 values");
    check(kKvNvfp4CodesPerGroup == 8, "16 values are 8 nibble bytes");
    check(kKvNvfp4ScaleBytes == 1, "one E4M3 scale byte a group");

    // Qwen4-35B-A3B shapes: 4 KV heads of 128 values -> 512 values, 32 groups.
    check(kv_nvfp4_values(4, 128) == 512, "512 values a row");
    check(kv_nvfp4_blocks(512) == 32, "32 groups a row");
    check(kv_nvfp4_codes_bytes(512) == 256, "256 code bytes a row");
    check(kv_nvfp4_scales_bytes(512) == 32, "32 scale bytes a row");
    check(kv_nvfp4_row_bytes(4, 128) == 288, "288 bytes a row");
    check(kv_nvfp4_slot_bytes(4, 128, 10) == 2880, "2880 bytes for 10 rows");
    check(kv_nvfp4_scales_offset(4, 128) == 256, "scales follow the codes");

    // A row shorter than a group is padded to a whole group.
    check(kv_nvfp4_blocks(8) == 1, "8 values pad to one group");
    check(kv_nvfp4_row_bytes(1, 8) == 9, "8 values: 8 code bytes and 1 scale");

    if (failed) {
        std::fprintf(stderr, "poly_nvfp4_kv_test: %d failed\n", failed);
        return 1;
    }
    std::printf("poly_nvfp4_kv_test: ok\n");
    return 0;
}
