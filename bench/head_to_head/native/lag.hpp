#pragma once
#include <atomic>
#include <cstdint>

// One CPU share worker publishes its monotonic job sequence in this
// single-policy benchmark. A lagged job has no consumer command buffer until
// the following iteration, so a Metal queue fence alone cannot observe it.
namespace h2h {
inline std::atomic<uint64_t> lag_complete{0};
inline void publish_lag(uint64_t v) {
    lag_complete.store(v,std::memory_order_release);
    lag_complete.notify_all();
}
inline void wait_lag(uint64_t target) {
    uint64_t seen=lag_complete.load(std::memory_order_acquire);
    while(seen<target) {
        lag_complete.wait(seen,std::memory_order_acquire);
        seen=lag_complete.load(std::memory_order_acquire);
    }
}
}
