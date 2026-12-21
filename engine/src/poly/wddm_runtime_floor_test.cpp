// src/poly/wddm_runtime_floor_test.cpp - host-only unit test for wddm_runtime_floor.hpp: the Windows WDDM
// runtime margin policy (P0.1) and the periodic-kick wait helper (P0.3 pattern).  No GPU, no platform headers.
//
//   cmake --build build --target poly_wddm_runtime_floor_test && ctest -R poly_wddm_runtime_floor_test
#include "wddm_runtime_floor.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>

using namespace strata::poly;

namespace {

int checks = 0;

void check(bool ok, const char* what, long long got = 0, long long want = 0) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s (got %lld, want %lld)\n", what, got, want);
        std::exit(1);
    }
}

void expect_margins(const char* what, const WddmRuntimeMarginInput& in, int base, int keep, int shrink) {
    ++checks;
    const WddmRuntimeMargins m = compute_wddm_runtime_margins(in);
    if (m.base_keep_mib != base || m.keep_mib != keep || m.shrink_mib != shrink) {
        std::fprintf(stderr, "FAIL: %s: got {%d, %d, %d}, want {%d, %d, %d}\n", what, m.base_keep_mib, m.keep_mib,
                     m.shrink_mib, base, keep, shrink);
        std::exit(1);
    }
}

void test_wddm_runtime_margins() {
    // Non-small GPU without a learned cliff: half the reserve (at least 128 MiB), shrink floor 64 MiB.
    expect_margins("plain non-WDDM reserve", WddmRuntimeMarginInput{}, 128, 128, 64);

    // <= 10 GiB WDDM GPU, unclamped: keep the whole reserve and keep a 128 MiB deadband above the shrink floor
    // (256 MiB, or 384 MiB with concurrent batch decode).
    WddmRuntimeMarginInput small{};
    small.wddm_small_gpu = true;
    small.reserve_mib = 512;
    expect_margins("small WDDM keeps full reserve", small, 512, 512, 256);

    WddmRuntimeMarginInput small_batch = small;
    small_batch.batch_on = true;
    expect_margins("small WDDM batch shrink floor 384", small_batch, 512, 512, 384);

    WddmRuntimeMarginInput small_256 = small;
    small_256.reserve_mib = 256;
    expect_margins("small WDDM deadband caps shrink floor", small_256, 256, 256, 128);

    WddmRuntimeMarginInput small_room = small;
    small_room.rec_room_mib = 40;
    expect_margins("recording room adds to keep", small_room, 512, 552, 276);

    // Learned multi-process cliff: compact margins below the cliff (128 MiB, 192 MiB with batch; shrink 96/128).
    WddmRuntimeMarginInput cliff{};
    cliff.wddm_small_gpu = true;
    cliff.wddm_cliff_cap = 1;
    cliff.reserve_mib = 1024;
    expect_margins("cliff caps keep at 128", cliff, 128, 128, 96);

    WddmRuntimeMarginInput cliff_batch = cliff;
    cliff_batch.batch_on = true;
    expect_margins("cliff + batch caps keep at 192", cliff_batch, 192, 192, 128);

    // Explicit --vram-reserve-mib, tight host RAM, --vram-physical and batch on a larger GPU.
    WddmRuntimeMarginInput explicit_reserve = cliff;
    explicit_reserve.explicit_reserve = true;
    expect_margins("explicit reserve keeps whole reserve off cliff cap", explicit_reserve, 1024, 1024, 512);

    WddmRuntimeMarginInput tight{};
    tight.ram_tight = true;
    tight.reserve_mib = 500;
    expect_margins("tight host RAM keeps full reserve", tight, 500, 500, 250);

    WddmRuntimeMarginInput physical{};
    physical.wddm_small_gpu = true;
    physical.vram_physical = true;
    physical.reserve_mib = 512;
    expect_margins("vram-physical bypasses small-WDDM full keep", physical, 256, 256, 128);

    WddmRuntimeMarginInput batch_only{};
    batch_only.batch_on = true;
    batch_only.reserve_mib = 512;
    expect_margins("batch on a larger GPU keeps half reserve", batch_only, 256, 256, 128);
}

void test_wait_with_periodic_kick() {
    // Fast path: done already true never locks, waits or ticks.
    {
        std::mutex m;
        std::condition_variable cv;
        std::atomic<bool> done{true};
        int ticks = 0;
        wait_with_periodic_kick(m, cv, done, std::chrono::milliseconds(1), [&] {
            ++ticks;
            return KickTick::Continue;
        });
        check(ticks == 0, "fast path on done never ticks", ticks, 0);
    }
    // Slow path: polls, drops the lock before each tick, and leaves when a tick returns Done.
    {
        std::mutex m;
        std::condition_variable cv;
        std::atomic<bool> done{false};
        int ticks = 0, unlocked_ticks = 0;
        wait_with_periodic_kick(m, cv, done, std::chrono::milliseconds(2), [&] {
            ++ticks;
            if (m.try_lock()) {
                ++unlocked_ticks;
                m.unlock();
            }
            if (ticks >= 3) {
                done.store(true);
                return KickTick::Done;
            }
            return KickTick::Continue;
        });
        check(ticks == 3, "polling waits until Done", ticks, 3);
        check(unlocked_ticks == 3, "on_tick runs with the mutex released", unlocked_ticks, 3);
    }
    // poll_interval 0 waits on the condition variable: never ticks, woken by a notify.
    {
        std::mutex m;
        std::condition_variable cv;
        std::atomic<bool> done{false};
        int ticks = 0;
        std::thread waker([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            {
                std::lock_guard<std::mutex> l(m);
                done.store(true);
            }
            cv.notify_all();
        });
        wait_with_periodic_kick(m, cv, done, std::chrono::milliseconds(0), [&] {
            ++ticks;
            return KickTick::Continue;
        });
        waker.join();
        check(ticks == 0, "poll_interval 0 never ticks", ticks, 0);
        check(done.load(), "condition-variable wait returned after notify", done.load() ? 1 : 0, 1);
    }
}

}  // namespace

int main() {
    test_wddm_runtime_margins();
    test_wait_with_periodic_kick();
    std::printf("wddm_runtime_floor_test: %d checks passed\n", checks);
    return 0;
}
