#pragma once

#include <algorithm>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <vector>

namespace strata::poly {

inline size_t saturating_add_sz(size_t a, size_t b) {
    return (std::numeric_limits<size_t>::max)() - a < b ? (std::numeric_limits<size_t>::max)() : a + b;
}

inline size_t saturating_mul_sz(size_t a, size_t b) {
    if (a == 0 || b == 0) return 0;
    return a > (std::numeric_limits<size_t>::max)() / b ? (std::numeric_limits<size_t>::max)() : a * b;
}

// Minimum physical OS headroom preserved when pinning cold experts in RAM.
inline constexpr size_t kPinnedRamHeadroomBytes = size_t(3) << 30;

// Headroom reserved for Qwen4's mmap'd PLE table warming (4 GiB).
inline constexpr size_t kPleWarmHeadroomBytes = size_t(4) << 30;
inline constexpr size_t kMinPoolBudgetForPartialLut = size_t(1) << 30;
inline constexpr size_t kMaxPartialLutPoolSlice = size_t(512) << 20;
inline constexpr size_t kColdLutAlignBytes = 64;

struct PinnedRamBudget {
    size_t effective_avail_bytes = 0;
    size_t safe_avail_phys_bytes = 0;
    size_t budget_bytes = 0;
    bool avail_known = false;
    bool clamped = false;
};

inline PinnedRamBudget compute_pinned_ram_budget(size_t asked_bytes, size_t avail_phys_bytes,
                                                 size_t cached_file_bytes, bool is_windows,
                                                 size_t headroom_bytes = kPinnedRamHeadroomBytes) {
    PinnedRamBudget r{};
    r.avail_known = avail_phys_bytes > 0;
    if (!r.avail_known) {
        r.budget_bytes = asked_bytes;
        return r;
    }
    if (is_windows) {
        r.effective_avail_bytes =
            avail_phys_bytes > cached_file_bytes ? (avail_phys_bytes - cached_file_bytes) : size_t(1);
    } else {
        r.effective_avail_bytes = avail_phys_bytes;
    }
    r.safe_avail_phys_bytes =
        r.effective_avail_bytes > headroom_bytes ? (r.effective_avail_bytes - headroom_bytes) : 0;
    r.budget_bytes = std::min(asked_bytes, r.safe_avail_phys_bytes);
    r.clamped = r.budget_bytes < asked_bytes;
    return r;
}

inline size_t compute_unbounded_lock_cap(size_t avail_phys_bytes, size_t cached_file_bytes, bool is_windows,
                                         size_t headroom_bytes = kPinnedRamHeadroomBytes) {
    const PinnedRamBudget r =
        compute_pinned_ram_budget(SIZE_MAX, avail_phys_bytes, cached_file_bytes, is_windows, headroom_bytes);
    return r.avail_known ? r.safe_avail_phys_bytes : SIZE_MAX;
}

// Page-size rounding up helper.
inline size_t round_up_page_sz(size_t n, size_t page_bytes) {
    if (n == 0 || page_bytes <= 1) return n;
    const size_t rem = n % page_bytes;
    return rem == 0 ? n : saturating_add_sz(n, page_bytes - rem);
}

// Estimates physical RAM still to be faulted from a file-backed .tmaclut mapping on one card.
// Whenever any routed experts live outside VRAM (!all_cached), every unlocked, untouched expert on
// the card's MoE layers can fault on CPU misses (both unpreferred cold experts and VRAM experts
// later evicted by swaps), so all of them are counted rather than only preferred ones.
// When all_cached is true, no CPU expert misses occur at load, so pending LUT RAM is 0.
inline size_t pending_mapped_cold_lut_bytes(bool all_cached, size_t n_expert, size_t page_bytes,
                                          const std::vector<size_t>& layer_packed_bytes,
                                          const std::vector<uint8_t>& locked,
                                          const std::vector<uint8_t>& touched) {
    if (all_cached || n_expert == 0 || page_bytes == 0) return 0;
    size_t pending = 0;
    for (size_t il = 0; il < layer_packed_bytes.size(); ++il) {
        const size_t packed = layer_packed_bytes[il];
        if (packed == 0) continue;
        const size_t expert_bytes = round_up_page_sz(packed, page_bytes);
        const size_t row = saturating_mul_sz(il, n_expert);
        for (size_t e = 0; e < n_expert; ++e) {
            const size_t x = saturating_add_sz(row, e);
            const bool is_locked = x < locked.size() && locked[x] != 0;
            const bool is_touched = x < touched.size() && touched[x] != 0;
            if (!is_locked && !is_touched) pending = saturating_add_sz(pending, expert_bytes);
        }
    }
    return pending;
}

// Returns true iff background-warming Qwen4's mmap'd PLE table fits comfortably alongside
// pending (not-yet-resident) cold routed expert RAM demand, reserved conversation cache RAM,
// and OS headroom.
// Buffers already allocated synchronously before on_loaded() (e.g., cold_lut_buf_, pinned mirror,
// or mlock'd pool) are already reflected in avail_phys_bytes and must not be double-counted in
// pending_cold_expert_bytes.
inline bool should_warm_ple_table(size_t avail_phys_bytes, size_t ple_bytes, size_t pending_cold_expert_bytes,
                                  size_t conversation_cache_bytes = 0,
                                  size_t headroom_bytes = kPleWarmHeadroomBytes) {
    if (ple_bytes == 0 || avail_phys_bytes == 0) return false;
    const size_t pending = saturating_add_sz(pending_cold_expert_bytes, conversation_cache_bytes);
    const size_t need = saturating_add_sz(saturating_add_sz(ple_bytes, pending), headroom_bytes);
    return avail_phys_bytes > need;
}

struct ColdExpertCand {
    int layer = 0;
    int expert = 0;
    size_t raw_bytes = 0;
    size_t lut_bytes = 0;
    float recent = 0.0f;
    int64_t used = 0;
};

inline void sort_cold_experts_by_hotness(std::vector<ColdExpertCand>& cands) {
    std::stable_sort(cands.begin(), cands.end(), [](const ColdExpertCand& a, const ColdExpertCand& b) {
        if (a.recent != b.recent) return a.recent > b.recent;
        if (a.used != b.used) return a.used > b.used;
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });
}

struct PoolClassSpec {
    size_t slot_bytes = 0;
    size_t outside_count = 0;
};

struct PoolClassPlan {
    size_t slot_bytes = 0;
    size_t slots = 0;
    size_t prot_max = 0;
    size_t first_slot = 0;
    size_t byte_offset = 0;
};

struct BoundedPinnedPlan {
    bool bounded_pinned = false;
    size_t pinned_budget_bytes = 0;
    size_t pool_budget_bytes = 0;
    size_t pool_alloc_bytes = 0;
    size_t pool_total_slots = 0;
    size_t cold_lut_budget_bytes = 0;
    size_t cold_lut_data_bytes = 0;
    size_t cold_lut_alloc_bytes = 0;
    size_t kept_budget_bytes = 0;
    bool pin_raw_mmap = false;
    bool full_cold_lut = false;
    std::vector<PoolClassPlan> pool_classes;
    std::vector<size_t> selected_lut_indices;
};

namespace detail {

// Computes floor(a * b / denom) without 64-bit overflow when a <= denom or b <= denom.
inline size_t mul_div_sz(size_t a, size_t b, size_t denom) {
    if (a == 0 || b == 0 || denom == 0) return 0;
    if (b == denom) return a;
    if (a == denom) return b;
#if defined(__SIZEOF_INT128__)
    const unsigned __int128 num = static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b);
    const unsigned __int128 q = num / denom;
    return q > (std::numeric_limits<size_t>::max)() ? (std::numeric_limits<size_t>::max)() : static_cast<size_t>(q);
#else
    if constexpr (sizeof(size_t) == 8) {
        const uint64_t a_lo = static_cast<uint32_t>(a);
        const uint64_t a_hi = static_cast<uint64_t>(a) >> 32;
        const uint64_t b_lo = static_cast<uint32_t>(b);
        const uint64_t b_hi = static_cast<uint64_t>(b) >> 32;
        const uint64_t p0 = a_lo * b_lo;
        const uint64_t p1 = a_lo * b_hi;
        const uint64_t p2 = a_hi * b_lo;
        const uint64_t p3 = a_hi * b_hi;
        const uint64_t mid = (p0 >> 32) + static_cast<uint32_t>(p1) + static_cast<uint32_t>(p2);
        const uint64_t lo = (p0 & 0xFFFFFFFFULL) | (mid << 32);
        const uint64_t hi = p3 + (p1 >> 32) + (p2 >> 32) + (mid >> 32);
        if (hi >= denom) return (std::numeric_limits<size_t>::max)();
        uint64_t q = 0;
        uint64_t rem = hi;
        for (int bit = 63; bit >= 0; --bit) {
            const uint64_t carry = (lo >> bit) & 1ULL;
            const bool ov = (rem >> 63) != 0;
            rem = (rem << 1) | carry;
            if (ov || rem >= denom) {
                rem -= denom;
                q |= (uint64_t(1) << bit);
            }
        }
        return static_cast<size_t>(q);
    } else {
        const uint64_t q = (static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) / denom;
        return q > (std::numeric_limits<size_t>::max)() ? (std::numeric_limits<size_t>::max)() : static_cast<size_t>(q);
    }
#endif
}

inline void plan_pool_classes(size_t budget_bytes, const std::vector<PoolClassSpec>& classes, size_t turn_cap,
                              std::vector<PoolClassPlan>& out, size_t& out_slots, size_t& out_bytes) {
    out.clear();
    out.resize(classes.size());
    out_slots = 0;
    out_bytes = 0;
    if (classes.empty() || budget_bytes == 0) {
        for (size_t c = 0; c < classes.size(); ++c) out[c].slot_bytes = classes[c].slot_bytes;
        return;
    }

    size_t total_outside = 0;
    for (size_t c = 0; c < classes.size(); ++c) {
        out[c].slot_bytes = classes[c].slot_bytes;
        total_outside = saturating_add_sz(total_outside, saturating_mul_sz(classes[c].slot_bytes, classes[c].outside_count));
    }
    if (total_outside == 0) return;

    const size_t effective_budget = std::min(budget_bytes, total_outside);
    size_t used = 0;
    for (size_t c = 0; c < classes.size() && used < effective_budget; ++c) {
        const size_t sb = classes[c].slot_bytes;
        const size_t oc = classes[c].outside_count;
        if (sb == 0 || oc == 0) continue;
        const size_t class_bytes = saturating_mul_sz(sb, oc);
        const size_t share_bytes = mul_div_sz(effective_budget, class_bytes, total_outside);
        size_t n = std::min(oc, share_bytes / sb);
        n = std::min(n, (effective_budget - used) / sb);
        out[c].slots = n;
        used = saturating_add_sz(used, saturating_mul_sz(n, sb));
    }

    // Distribute remaining bytes in O(classes) without exceeding effective_budget or outside_count.
    for (size_t c = 0; c < classes.size() && used < effective_budget; ++c) {
        const size_t sb = classes[c].slot_bytes;
        const size_t oc = classes[c].outside_count;
        if (sb == 0 || out[c].slots >= oc) continue;
        const size_t add = std::min(oc - out[c].slots, (effective_budget - used) / sb);
        if (add == 0) continue;
        out[c].slots += add;
        used = saturating_add_sz(used, saturating_mul_sz(add, sb));
    }

    for (size_t c = 0; c < classes.size(); ++c) {
        PoolClassPlan& p = out[c];
        p.first_slot = out_slots;
        p.byte_offset = out_bytes;
        if (p.slots > 0) {
            const size_t turn = std::min(p.slots, turn_cap);
            const size_t unheld = std::min(p.slots, (std::max)(turn, p.slots / 4));
            p.prot_max = p.slots - unheld;
        }
        out_slots = saturating_add_sz(out_slots, p.slots);
        out_bytes = saturating_add_sz(out_bytes, saturating_mul_sz(p.slots, p.slot_bytes));
    }
}

}  // namespace detail

inline BoundedPinnedPlan compute_bounded_pinned_plan(size_t pinned_budget_bytes, bool cold_lut_enabled,
                                                     const std::vector<PoolClassSpec>& classes,
                                                     std::vector<ColdExpertCand>& cands,
                                                     size_t turn_cap = 32) {
    BoundedPinnedPlan plan{};
    plan.bounded_pinned = true;
    plan.pinned_budget_bytes = pinned_budget_bytes;
    plan.kept_budget_bytes = 0;
    plan.pin_raw_mmap = false;

    sort_cold_experts_by_hotness(cands);

    size_t outside_raw_bytes = 0;
    for (const PoolClassSpec& cs : classes) {
        outside_raw_bytes = saturating_add_sz(outside_raw_bytes, saturating_mul_sz(cs.slot_bytes, cs.outside_count));
    }
    if (outside_raw_bytes == 0) {
        for (const ColdExpertCand& c : cands) outside_raw_bytes = saturating_add_sz(outside_raw_bytes, c.raw_bytes);
    }

    size_t cold_lut_all_bytes = 0;
    if (cold_lut_enabled) {
        for (const ColdExpertCand& c : cands) cold_lut_all_bytes = saturating_add_sz(cold_lut_all_bytes, c.lut_bytes);
    }

    if (!cold_lut_enabled || cold_lut_all_bytes == 0) {
        plan.pool_budget_bytes = std::min(pinned_budget_bytes, outside_raw_bytes);
        detail::plan_pool_classes(plan.pool_budget_bytes, classes, turn_cap, plan.pool_classes,
                                  plan.pool_total_slots, plan.pool_alloc_bytes);
        return plan;
    }

    const bool full_fits =
        pinned_budget_bytes >= kColdLutAlignBytes && cold_lut_all_bytes <= pinned_budget_bytes - kColdLutAlignBytes;
    if (full_fits) {
        plan.full_cold_lut = true;
        plan.pool_budget_bytes = 0;
        plan.pool_alloc_bytes = 0;
        plan.pool_total_slots = 0;
        plan.cold_lut_data_bytes = cold_lut_all_bytes;
        plan.cold_lut_alloc_bytes = saturating_add_sz(cold_lut_all_bytes, kColdLutAlignBytes);
        plan.cold_lut_budget_bytes = plan.cold_lut_alloc_bytes;
        plan.selected_lut_indices.reserve(cands.size());
        for (size_t i = 0; i < cands.size(); ++i) {
            if (cands[i].lut_bytes > 0) plan.selected_lut_indices.push_back(i);
        }
        return plan;
    }

    // Partial cold_lut fit: reserve a small bounded pool slice only when budget >= 1 GiB.
    if (pinned_budget_bytes >= kMinPoolBudgetForPartialLut && !classes.empty()) {
        const size_t candidate_pool =
            std::min({pinned_budget_bytes / 8, kMaxPartialLutPoolSlice, outside_raw_bytes});
        detail::plan_pool_classes(candidate_pool, classes, turn_cap, plan.pool_classes,
                                  plan.pool_total_slots, plan.pool_alloc_bytes);
        plan.pool_budget_bytes = plan.pool_alloc_bytes;
    }

    plan.cold_lut_budget_bytes =
        pinned_budget_bytes > plan.pool_alloc_bytes ? (pinned_budget_bytes - plan.pool_alloc_bytes) : 0;
    if (plan.cold_lut_budget_bytes > kColdLutAlignBytes) {
        const size_t data_budget = plan.cold_lut_budget_bytes - kColdLutAlignBytes;
        for (size_t i = 0; i < cands.size(); ++i) {
            const size_t lb = cands[i].lut_bytes;
            if (lb == 0) continue;
            if (lb > data_budget || plan.cold_lut_data_bytes > data_budget - lb) break;
            plan.selected_lut_indices.push_back(i);
            plan.cold_lut_data_bytes += lb;
        }
        if (plan.cold_lut_data_bytes > 0) {
            plan.cold_lut_alloc_bytes = saturating_add_sz(plan.cold_lut_data_bytes, kColdLutAlignBytes);
        }
    }
    return plan;
}

// Plans the cold-expert pool where no --ram-experts bound is given: every expert outside VRAM may be pinned, less the
// OS's headroom, the file cache Windows counts against free memory, and Qwen4's PLE warming reserve.  avail_phys of
// SIZE_MAX (unknown) lets every outside expert fit, as compute_unbounded_lock_cap() does; asked_bytes (SIZE_MAX when
// unset) caps the plan, and callers pass a quarter of it for the normal (not cgroup-limited) pools.
inline BoundedPinnedPlan plan_unbounded_cold_pool(size_t avail_phys, size_t cached_file_bytes, bool is_windows,
                                                  const std::vector<PoolClassSpec>& classes,
                                                  size_t turn_cap = 32, size_t asked_bytes = (std::numeric_limits<size_t>::max)()) {
    BoundedPinnedPlan plan{};
    plan.bounded_pinned = true;
    plan.kept_budget_bytes = 0;
    plan.pin_raw_mmap = false;

    size_t outside_raw_bytes = 0;
    for (const PoolClassSpec& c : classes) {
        outside_raw_bytes = saturating_add_sz(outside_raw_bytes, saturating_mul_sz(c.slot_bytes, c.outside_count));
    }

    size_t budget = outside_raw_bytes;
    if (avail_phys != (std::numeric_limits<size_t>::max)()) {
        const size_t headroom = saturating_add_sz(kPinnedRamHeadroomBytes, is_windows ? kPleWarmHeadroomBytes : 0);
        const size_t effective =
            (is_windows && avail_phys > cached_file_bytes) ? (avail_phys - cached_file_bytes) : avail_phys;
        const size_t safe = effective > headroom ? (effective - headroom) : 0;
        budget = std::min(budget, safe);
    }
    budget = std::min(budget, asked_bytes);

    plan.pinned_budget_bytes = budget;
    plan.pool_budget_bytes = budget;
    detail::plan_pool_classes(budget, classes, turn_cap, plan.pool_classes, plan.pool_total_slots, plan.pool_alloc_bytes);
    return plan;
}

}  // namespace strata::poly
