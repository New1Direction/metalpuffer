#pragma once
// Opt-in per-kernel GPU timing for the PPO trainer (MP_PROFILE_KERNELS=1).
//
// Apple GPUs sample counters only at encoder boundaries, so every profiled kernel gets its own compute
// encoder with a timestamp sample at its start and its end. Splitting encoders adds a little GPU time, so
// the per-kernel numbers are for finding where time goes, not for SPS records. When the variable is not
// set nothing here is created and the trainer keeps its normal encoders.
#import <Metal/Metal.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace mp {

class KernelProfiler {
public:
    bool enabled() const { return sample_buf_ != nil; }

    // Two slots of `max_encoders_per_iter` encoders each, so two in-flight iterations never share samples.
    // Returns false (and stays disabled) when the device cannot sample timestamps at encoder boundaries.
    bool init(id<MTLDevice> device, uint32_t max_encoders_per_iter) {
        if (![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return false;
        id<MTLCounterSet> ts_set = nil;
        for (id<MTLCounterSet> set in device.counterSets) {
            if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) { ts_set = set; break; }
        }
        if (!ts_set) return false;
        MTLCounterSampleBufferDescriptor* desc = [[MTLCounterSampleBufferDescriptor alloc] init];
        desc.counterSet  = ts_set;
        desc.storageMode = MTLStorageModeShared;
        desc.sampleCount = static_cast<NSUInteger>(kSlots) * max_encoders_per_iter * 2u;
        NSError* err = nil;
        sample_buf_ = [device newCounterSampleBufferWithDescriptor:desc error:&err];
        if (!sample_buf_) {
            std::fprintf(stderr, "[metalpuffer] WARNING: MP_PROFILE_KERNELS: cannot create counter sample buffer: %s\n",
                         err ? [[err localizedDescription] UTF8String] : "(unknown error)");
            return false;
        }
        device_       = device;
        per_slot_cap_ = max_encoders_per_iter;
        [device sampleTimestamps:&cpu_t0_ gpuTimestamp:&gpu_t0_];
        return true;
    }

    void begin_iteration(uint32_t slot) {
        cur_slot_ = slot % kSlots;
        records_[cur_slot_].clear();
    }

    // A new compute encoder on `cmd` whose GPU time counts toward `label` (must outlive the profiler).
    id<MTLComputeCommandEncoder> encoder(id<MTLCommandBuffer> cmd, const char* label) {
        std::vector<const char*>& recs = records_[cur_slot_];
        if (recs.size() >= per_slot_cap_) {
            ++overflow_encoders_;
            return [cmd computeCommandEncoder];
        }
        const NSUInteger idx = (static_cast<NSUInteger>(cur_slot_) * per_slot_cap_ + recs.size()) * 2u;
        MTLComputePassDescriptor* pass = [MTLComputePassDescriptor computePassDescriptor];
        pass.sampleBufferAttachments[0].sampleBuffer              = sample_buf_;
        pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = idx;
        pass.sampleBufferAttachments[0].endOfEncoderSampleIndex   = idx + 1u;
        recs.push_back(label);
        return [cmd computeCommandEncoderWithDescriptor:pass];
    }

    // Call once every command buffer of the iteration recorded in `slot` has completed.
    // `cmdbuf_gpu_ms` is that iteration's summed command-buffer GPU time (GPUEndTime - GPUStartTime).
    void collect(uint32_t slot, double cmdbuf_gpu_ms) {
        slot %= kSlots;
        const std::vector<const char*>& recs = records_[slot];
        if (++seen_iters_ <= kWarmupIters || recs.empty()) return;
        const NSRange range = NSMakeRange(static_cast<NSUInteger>(slot) * per_slot_cap_ * 2u, recs.size() * 2u);
        NSData* data = [sample_buf_ resolveCounterRange:range];
        if (!data || data.length < range.length * sizeof(MTLCounterResultTimestamp)) {
            ++failed_iters_;
            return;
        }
        const MTLCounterResultTimestamp* ts = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
        for (size_t i = 0; i < recs.size(); ++i) {
            const uint64_t t0 = ts[2u * i].timestamp;
            const uint64_t t1 = ts[2u * i + 1u].timestamp;
            if (t0 == MTLCounterErrorValue || t1 == MTLCounterErrorValue || t1 < t0) {
                ++bad_samples_;
                continue;
            }
            add_ticks(recs[i], t1 - t0);
        }
        encoders_per_iter_ = static_cast<uint32_t>(recs.size());
        cmdbuf_ms_sum_ += cmdbuf_gpu_ms;
        ++profiled_iters_;
    }

    void print() const {
        if (profiled_iters_ == 0u) {
            std::printf("[profile] no iterations profiled (run more than %u iterations)\n", kWarmupIters);
            return;
        }
        MTLTimestamp cpu1 = 0, gpu1 = 0;
        [device_ sampleTimestamps:&cpu1 gpuTimestamp:&gpu1];
        const double ns_per_tick = (gpu1 > gpu_t0_) ? static_cast<double>(cpu1 - cpu_t0_) / static_cast<double>(gpu1 - gpu_t0_)
                                                     : 1.0;
        double sum_ms = 0.0;
        for (const auto& kv : totals_) sum_ms += ticks_to_ms(kv.second, ns_per_tick);
        std::printf("[profile] GPU time per iteration over %u iterations (%u encoders/iter; samples at encoder boundaries, "
                    "1 GPU tick = %.3f ns):\n", profiled_iters_, encoders_per_iter_, ns_per_tick);
        std::vector<std::pair<std::string, uint64_t>> rows = totals_;
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
        for (const auto& kv : rows) {
            const double ms = ticks_to_ms(kv.second, ns_per_tick);
            std::printf("[profile]   %-14s %8.3f ms/iter %5.1f%%\n", kv.first.c_str(), ms,
                        (sum_ms > 0.0) ? (100.0 * ms / sum_ms) : 0.0);
        }
        const double cb_ms = cmdbuf_ms_sum_ / profiled_iters_;
        std::printf("[profile] sum %8.3f ms/iter | command buffers %8.3f ms/iter | coverage %5.1f%%\n",
                    sum_ms, cb_ms, (cb_ms > 0.0) ? (100.0 * sum_ms / cb_ms) : 0.0);
        if (bad_samples_ || failed_iters_ || overflow_encoders_) {
            std::printf("[profile] dropped: %llu bad samples, %u unresolved iterations, %llu encoders over capacity\n",
                        static_cast<unsigned long long>(bad_samples_), failed_iters_,
                        static_cast<unsigned long long>(overflow_encoders_));
        }
    }

private:
    static constexpr uint32_t kSlots       = 2u;
    static constexpr uint32_t kWarmupIters = 3u;

    void add_ticks(const char* label, uint64_t ticks) {
        for (auto& kv : totals_) {
            if (kv.first == label) { kv.second += ticks; return; }
        }
        totals_.emplace_back(label, ticks);
    }
    double ticks_to_ms(uint64_t ticks, double ns_per_tick) const {
        return static_cast<double>(ticks) * ns_per_tick * 1e-6 / static_cast<double>(profiled_iters_);
    }

    id<MTLDevice>                                 device_     = nil;
    id<MTLCounterSampleBuffer>                    sample_buf_ = nil;
    uint32_t                                      per_slot_cap_ = 0u;
    uint32_t                                      cur_slot_     = 0u;
    std::vector<const char*>                      records_[kSlots];
    std::vector<std::pair<std::string, uint64_t>> totals_;
    MTLTimestamp                                  cpu_t0_ = 0, gpu_t0_ = 0;
    double                                        cmdbuf_ms_sum_ = 0.0;
    uint32_t                                      seen_iters_ = 0u, profiled_iters_ = 0u, failed_iters_ = 0u;
    uint32_t                                      encoders_per_iter_ = 0u;
    uint64_t                                      bad_samples_ = 0u, overflow_encoders_ = 0u;
};

} // namespace mp
