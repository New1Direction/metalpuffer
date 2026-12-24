#pragma once
// Opt-in per-kernel GPU timing for the PPO trainer (MP_PROFILE_KERNELS=1).
//
// Apple GPUs sample counters only at encoder boundaries, so every profiled kernel gets its own compute
// encoder with a timestamp sample at its start and its end. Splitting encoders adds a little GPU time, so
// the per-kernel numbers are for finding where time goes, not for SPS records. When the variable is not
// set nothing here is created and the trainer keeps its normal encoders.
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace mp {

class KernelProfiler {
public:
    bool enabled() const { return !sample_bufs_.empty(); }

    // Two slots of `max_encoders_per_iter` encoders each, so two in-flight iterations never share samples.
    // Returns false (and stays disabled) when the device cannot sample timestamps at encoder boundaries.
    bool init(id<MTLDevice> device, uint32_t max_encoders_per_iter) {
        if (![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) return false;
        id<MTLCounterSet> ts_set = nil;
        for (id<MTLCounterSet> set in device.counterSets) {
            if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) { ts_set = set; break; }
        }
        if (!ts_set) return false;
        // Metal caps one sample buffer at 32 KB, so the samples are spread over as many buffers as they need.
        const uint64_t total = static_cast<uint64_t>(kSlots) * max_encoders_per_iter * 2u;
        for (uint64_t first = 0; first < total; first += kSamplesPerBuf) {
            MTLCounterSampleBufferDescriptor* desc = [[MTLCounterSampleBufferDescriptor alloc] init];
            desc.counterSet  = ts_set;
            desc.storageMode = MTLStorageModeShared;
            desc.sampleCount = static_cast<NSUInteger>(std::min<uint64_t>(kSamplesPerBuf, total - first));
            NSError* err = nil;
            id<MTLCounterSampleBuffer> buf = [device newCounterSampleBufferWithDescriptor:desc error:&err];
            if (!buf) {
                std::fprintf(stderr, "[metalpuffer] WARNING: MP_PROFILE_KERNELS: cannot create counter sample buffer %zu: %s\n",
                             sample_bufs_.size(), err ? [[err localizedDescription] UTF8String] : "(unknown error)");
                sample_bufs_.clear();
                return false;
            }
            sample_bufs_.push_back(buf);
        }
        trace_windows_ = std::getenv("MP_PROFILE_INTERVALS") != nullptr;
        device_       = device;
        per_slot_cap_ = max_encoders_per_iter;
        [device sampleTimestamps:&cpu_t0_ gpuTimestamp:&gpu_t0_];
        return true;
    }

    void begin_iteration(uint32_t slot) {
        cur_slot_ = slot % kSlots;
        records_[cur_slot_].clear();
        splits_[cur_slot_].clear();
        host_ms_[cur_slot_] = 0.0;
    }

    // The host submits iteration i before collecting timestamps for i-1.
    void record_submission(double elapsed_ms) { host_ms_[cur_slot_] = elapsed_ms; }

    // A new compute encoder on `cmd` whose GPU time counts toward `label` (must outlive the profiler).
    id<MTLComputeCommandEncoder> encoder(id<MTLCommandBuffer> cmd, const char* label) {
        std::vector<const char*>& recs = records_[cur_slot_];
        if (recs.size() >= per_slot_cap_) {
            ++overflow_encoders_;
            return [cmd computeCommandEncoder];
        }
        // Both samples of an encoder fall in the same buffer: the index is even and so is a buffer's size.
        const NSUInteger idx = (static_cast<NSUInteger>(cur_slot_) * per_slot_cap_ + recs.size()) * 2u;
        MTLComputePassDescriptor* pass = [MTLComputePassDescriptor computePassDescriptor];
        pass.sampleBufferAttachments[0].sampleBuffer              = sample_bufs_[idx / kSamplesPerBuf];
        pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = idx % kSamplesPerBuf;
        pass.sampleBufferAttachments[0].endOfEncoderSampleIndex   = idx % kSamplesPerBuf + 1u;
        recs.push_back(label);
        return [cmd computeCommandEncoderWithDescriptor:pass];
    }

    // Retain intermediate command buffers, including any with no counter samples.
    // Submission can be deferred to another thread until a CPU gradient is ready.
    void record_split(id<MTLCommandBuffer> part) { splits_[cur_slot_].push_back(part); }

    // Call only after the last command buffer completes. The final span is either the
    // training stage on a split timing probe, or the entire iteration otherwise.
    void collect(uint32_t iteration, double span_ms, id<MTLCommandBuffer> last, double final_span_ms) {
        const uint32_t slot = iteration % kSlots;
        const std::vector<const char*>& recs = records_[slot];
        if (++seen_iters_ <= kWarmupIters || recs.empty()) return;
        // Resolve the slot's samples buffer by buffer, in order.
        const uint64_t first = static_cast<uint64_t>(slot) * per_slot_cap_ * 2u;
        const uint64_t end   = first + recs.size() * 2u;
        std::vector<MTLCounterResultTimestamp> resolved;
        resolved.reserve(recs.size() * 2u);
        for (uint64_t at = first; at < end;) {
            const uint64_t b     = at / kSamplesPerBuf;
            const uint64_t local = at % kSamplesPerBuf;
            const uint64_t n     = std::min<uint64_t>(end - at, kSamplesPerBuf - local);
            NSData* data = [sample_bufs_[b] resolveCounterRange:NSMakeRange(local, n)];
            if (!data || data.length < n * sizeof(MTLCounterResultTimestamp)) {
                ++failed_iters_;
                return;
            }
            const MTLCounterResultTimestamp* chunk = static_cast<const MTLCounterResultTimestamp*>(data.bytes);
            resolved.insert(resolved.end(), chunk, chunk + n);
            at += n;
        }
        const MTLCounterResultTimestamp* ts = resolved.data();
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
        const double gap_ms = split_gap_ms(iteration, last, final_span_ms, span_ms);
        cmdbuf_ms_sum_ += span_ms - gap_ms;
        span_ms_sum_ += span_ms;
        host_ms_sum_ += host_ms_[slot];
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
        std::printf("[profile] host encode + submit %.4f ms/iter (overlaps GPU execution)\n",
                    host_ms_sum_ / profiled_iters_);
        std::printf("[profile] sum %8.3f ms/iter | command buffers %8.3f ms/iter | coverage %5.1f%%\n",
                    sum_ms, cb_ms, (cb_ms > 0.0) ? (100.0 * sum_ms / cb_ms) : 0.0);
        const double span_ms = span_ms_sum_ / profiled_iters_;
        std::printf("[profile] elapsed spans %.6f ms/iter | between buffers %.6f ms/iter | span coverage %.3f%%\n",
                    span_ms, span_ms - cb_ms, (span_ms > 0.0) ? 100.0 * sum_ms / span_ms : 0.0);
        if (invalid_windows_) {
            std::printf("[profile] invalid command windows in %u iterations (full spans retained)\n", invalid_windows_);
        }
        if (bad_samples_ || failed_iters_ || overflow_encoders_) {
            std::printf("[profile] dropped: %llu bad samples, %u unresolved iterations, %llu encoders over capacity\n",
                        static_cast<unsigned long long>(bad_samples_), failed_iters_,
                        static_cast<unsigned long long>(overflow_encoders_));
        }
    }

private:
    static constexpr uint32_t kSlots         = 2u;
    static constexpr uint32_t kWarmupIters   = 3u;
    static constexpr uint64_t kSamplesPerBuf = 4096u;  // 32 KB of 8-byte timestamps, Metal's limit per buffer

    // Union the completed physical buffer intervals inside the trainer's existing
    // overlap-clipped clock window. Never subtract time inside a buffer, even when
    // an active encoder lacks a label. Count overlapping buffers just once.
    double split_gap_ms(uint32_t iteration, id<MTLCommandBuffer> last, double width_ms, double span_ms) {
        const auto& parts = splits_[iteration % kSlots];
        if (parts.empty()) return 0.0;
        const double end = last.GPUEndTime;
        windows_.clear();
        auto append = [&](id<MTLCommandBuffer> buffer) {
            const double a = buffer.GPUStartTime, b = buffer.GPUEndTime;
            if (!(a > 0.0 && b >= a && std::isfinite(b))) return false;
            windows_.emplace_back((a - end) * 1000.0, (b - end) * 1000.0);
            return true;
        };
        if (!append(last) || !std::all_of(parts.begin(), parts.end(), append)) {
            ++invalid_windows_;
            return 0.0;
        }
        std::sort(windows_.begin(), windows_.end());
        double cursor = -width_ms;
        double gaps = 0.0;
        for (auto [a, b] : windows_) {
            if (b <= cursor) continue;
            if (a >= 0.0) break;
            gaps += std::max(0.0, a - cursor);
            cursor = std::min(0.0, b);
        }
        gaps += -cursor;
        if (trace_windows_) {
            // Relative milliseconds from the end of the last buffer. For audit only.
            std::printf("[profile] window %u %.9f %.9f", iteration, span_ms, width_ms);
            for (auto [a, b] : windows_) std::printf(" %.9f %.9f", a, b);
            std::putchar('\n');
        }
        return gaps;
    }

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
    std::vector<id<MTLCounterSampleBuffer>>       sample_bufs_;
    uint32_t                                      per_slot_cap_ = 0u;
    uint32_t                                      cur_slot_     = 0u;
    std::vector<const char*>                      records_[kSlots];
    std::vector<std::pair<std::string, uint64_t>> totals_;
    MTLTimestamp                                  cpu_t0_ = 0, gpu_t0_ = 0;
    std::vector<id<MTLCommandBuffer>>              splits_[kSlots];
    std::vector<std::pair<double, double>>        windows_;
    double                                        cmdbuf_ms_sum_ = 0.0, span_ms_sum_ = 0.0;
    bool                                          trace_windows_ = false;
    uint32_t                                      invalid_windows_ = 0;
    double                                        host_ms_[kSlots] = {}, host_ms_sum_ = 0.0;
    uint32_t                                      seen_iters_ = 0u, profiled_iters_ = 0u, failed_iters_ = 0u;
    uint32_t                                      encoders_per_iter_ = 0u;
    uint64_t                                      bad_samples_ = 0u, overflow_encoders_ = 0u;
};

} // namespace mp
