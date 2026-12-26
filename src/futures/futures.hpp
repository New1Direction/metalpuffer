// Host side of shaders/futures.h. An Engine owns the buffers and pipelines for one
// environment and reuses them for every decision. It copies the root it is given and never
// sees the live world, so nothing here can change the parent.
#pragma once
#import <Metal/Metal.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <string>
#include "../../shaders/common.h"
#include "../../shaders/futures.h"

namespace futures {

struct Layout {
    const char* name;  // kernels are <name>_rollout and <name>_group
    size_t root, config, action, result, trace;
};

struct Request {
    const void* root = nullptr;
    const void* config = nullptr;
    const void* actions = nullptr;      // one per candidate
    uint32_t candidates = 0, scenarios = 1, horizon = 0;
    const uint32_t* ids = nullptr;      // optional: run these logical IDs, in this order
    uint32_t count = 0;                 // length of ids
    bool trace = false;
    bool exact_grid = false;            // dispatch exactly `count` threads instead of whole groups
};

struct Timing { double wall_ms = 0, gpu_ms = 0, encode_ms = 0, verify_ms = 0; };

inline double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline uint64_t digest(const void* bytes, size_t n) {  // FNV-1a
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(bytes)[i]) * 1099511628211ULL;
    return h;
}

class Engine {
public:
    static constexpr FuturesGroup kNone = { UINT32_MAX, UINT32_MAX, 0 };
    FuturesGroup winner = kNone;  // stays kNone after a failure, or a run of chosen IDs
    Timing timing;
    uint32_t group_threads = 0, dispatched = 0;

    bool init(id<MTLDevice> device, id<MTLCommandQueue> queue, id<MTLLibrary> lib, const Layout& layout,
              uint32_t max_lanes, uint32_t trace_lanes, uint32_t max_horizon, std::string* err) {
        layout_ = layout; queue_ = queue; max_lanes_ = max_lanes; trace_lanes_ = trace_lanes; max_horizon_ = max_horizon;
        const std::string n = layout.name;
        if (!pipeline(device, lib, n + "_rollout", &rollout_, err) || !pipeline(device, lib, n + "_group", &group_, err) ||
            !pipeline(device, lib, "futures_select", &select_, err)) return false;
        const size_t lanes = size_t(max_lanes) + FUTURES_GUARD;
        const size_t path = size_t(trace_lanes) * (size_t(max_horizon) + 1) * layout.trace;
        const size_t sizes[] = { layout.root, size_t(max_lanes) * layout.action, size_t(max_lanes) * 4, lanes * layout.result,
                                 path + FUTURES_GUARD * layout.trace, lanes * 4, lanes * sizeof(FuturesGroup),
                                 (max_lanes / FUTURES_FOLD * 2 + 8) * sizeof(FuturesGroup) };
        __strong id<MTLBuffer>* slots[] = { &root_, &actions_, &order_, &results_, &traces_, &writes_, &groups_, &fold_ };
        for (int i = 0; i < 8; ++i) {
            if (sizes[i] > device.maxBufferLength) return fail(err, "buffer larger than this device allows");
            *slots[i] = [device newBufferWithLength:sizes[i] options:MTLResourceStorageModeShared];
            if (!*slots[i]) return fail(err, "out of memory");
            bytes_ += (*slots[i]).allocatedSize;
        }
        return true;
    }

    bool explore(const Request& q, std::string* err) {
        const double start = now_ms();
        valid_ = false;
        winner = kNone;
        const uint64_t lanes = uint64_t(q.candidates) * q.scenarios;
        const uint32_t count = q.ids ? q.count : uint32_t(lanes);
        if (!q.root || !q.config || !q.actions) return fail(err, "missing root, config or actions");
        if (lanes == 0 || lanes > max_lanes_) return fail(err, "lane count is outside this engine's capacity");
        if (q.horizon == 0 || q.horizon > max_horizon_) return fail(err, "horizon is outside this engine's capacity");
        if (count == 0 || count > lanes) return fail(err, "bad ID list");
        if (q.trace && count > trace_lanes_) return fail(err, "too many lanes to trace");
        params_ = { count, uint32_t(lanes), q.scenarios, q.horizon, q.trace ? 1u : 0u, q.candidates };
        std::memcpy(root_.contents, q.root, layout_.root);
        std::memcpy(actions_.contents, q.actions, size_t(q.candidates) * layout_.action);
        auto* order = static_cast<uint32_t*>(order_.contents);
        for (uint32_t i = 0; i < count; ++i) order[i] = q.ids ? q.ids[i] : i;
        std::memset(writes_.contents, 0, writes_.length);
        // Rows and paths are blanked with their guards, so a write that never happens cannot
        // pass for the last search's answer.
        std::memset(results_.contents, 0xA5, (lanes + FUTURES_GUARD) * layout_.result);

        id<MTLCommandBuffer> cb = [queue_ commandBuffer];
        id<MTLBlitCommandEncoder> blank = [cb blitCommandEncoder];
        [blank fillBuffer:traces_ range:NSMakeRange(0, trace_bytes() + FUTURES_GUARD * layout_.trace) value:0xA5];
        [blank endEncoding];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        id<MTLBuffer> in[] = { root_, nil, nil, actions_, order_, results_, traces_, writes_ };
        for (uint32_t i = 0; i < 8; ++i) if (in[i]) [enc setBuffer:in[i] offset:0 atIndex:i];
        [enc setBytes:q.config length:layout_.config atIndex:1];
        [enc setBytes:&params_ length:sizeof params_ atIndex:2];
        group_threads = uint32_t(MIN(NSUInteger(256), rollout_.maxTotalThreadsPerThreadgroup));
        dispatched = q.exact_grid ? count : (count + group_threads - 1) / group_threads * group_threads;
        run(enc, rollout_, dispatched, group_threads);
        id<MTLBuffer> last = groups_;
        size_t last_offset = 0;
        if (!q.ids) {
            [enc setBuffer:results_ offset:0 atIndex:0];
            [enc setBuffer:groups_ offset:0 atIndex:1];
            run(enc, group_, q.candidates, uint32_t(MIN(NSUInteger(256), group_.maxTotalThreadsPerThreadgroup)));
            id<MTLBuffer> from = groups_;
            size_t read = 0, write = 0;  // passes append to fold_, so the per-candidate table survives
            for (uint32_t n = q.candidates; n > 1;) {
                FuturesParams p = params_;
                p.groups = n;
                n = (n + FUTURES_FOLD - 1) / FUTURES_FOLD;
                [enc setBuffer:from offset:read atIndex:0];
                [enc setBuffer:fold_ offset:write atIndex:1];
                [enc setBytes:&p length:sizeof p atIndex:2];
                run(enc, select_, n, 32);
                from = fold_;
                read = write;
                write += n * sizeof(FuturesGroup);
            }
            last = from;
            last_offset = read;
        }
        [enc endEncoding];
        [cb commit];
        timing.encode_ms = now_ms() - start;
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted)
            return fail(err, cb.error ? cb.error.localizedDescription.UTF8String : "GPU work did not complete");
        const double check = now_ms();
        if (!verify(count, uint32_t(lanes), q.ids, err)) return false;
        if (!q.ids) std::memcpy(&winner, static_cast<const char*>(last.contents) + last_offset, sizeof winner);
        timing.gpu_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
        const double end = now_ms();
        timing.verify_ms = end - check;
        timing.wall_ms = end - start;
        valid_ = true;
        return true;
    }

    // Results are indexed by logical ID. Paths are indexed by dispatch slot, horizon + 1 apart.
    template <typename T> const T* results() const { return valid_ ? static_cast<const T*>(results_.contents) : nullptr; }
    template <typename T> const T* path(uint32_t slot) const {
        return valid_ && params_.trace && slot < params_.count ? static_cast<const T*>(traces_.contents) + size_t(slot) * (params_.horizon + 1) : nullptr;
    }
    size_t trace_bytes() const { return size_t(params_.trace ? params_.count : 0) * (params_.horizon + 1) * layout_.trace; }
    size_t allocated() const { return bytes_; }
    NSUInteger simd_width() const { return rollout_.threadExecutionWidth; }

private:
    static bool fail(std::string* err, const char* why) { if (err) *err = why; return false; }

    static bool pipeline(id<MTLDevice> d, id<MTLLibrary> lib, const std::string& name, __strong id<MTLComputePipelineState>* out, std::string* err) {
        id<MTLFunction> f = [lib newFunctionWithName:@(name.c_str())];
        NSError* e = nil;
        *out = f ? [d newComputePipelineStateWithFunction:f error:&e] : nil;
        if (*out) return true;
        if (err) *err = "no pipeline for " + name + (e ? std::string(": ") + e.localizedDescription.UTF8String : "");
        return false;
    }

    static void run(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p, uint32_t threads, uint32_t group) {
        [enc setComputePipelineState:p];
        [enc dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(MIN(group, threads), 1, 1)];
    }

    // Every requested ID written exactly once, nothing else written, guards untouched.
    bool verify(uint32_t count, uint32_t lanes, const uint32_t* ids, std::string* err) const {
        const auto* w = static_cast<const uint32_t*>(writes_.contents);
        uint64_t total = 0;
        for (size_t i = 0; i < writes_.length / 4; ++i) {
            total += w[i];
            if (w[i] > 1 || (i >= lanes && w[i]) || (!ids && i < lanes && !w[i])) return fail(err, "an ID was not written exactly once");
        }
        if (total != count) return fail(err, "an ID was not written exactly once");
        if (ids) for (uint32_t i = 0; i < count; ++i) if (ids[i] >= lanes || !w[ids[i]]) return fail(err, "an ID was not written exactly once");
        const auto intact = [](id<MTLBuffer> b, size_t from, size_t n) {
            const auto* c = static_cast<const uint8_t*>(b.contents) + from;
            for (size_t i = 0; i < n; ++i) if (c[i] != 0xA5) return false;
            return true;
        };
        if (!intact(results_, lanes * layout_.result, FUTURES_GUARD * layout_.result) ||
            !intact(traces_, trace_bytes(), FUTURES_GUARD * layout_.trace)) return fail(err, "a guard region was overwritten");
        return true;
    }

    Layout layout_{};
    FuturesParams params_{};
    uint32_t max_lanes_ = 0, trace_lanes_ = 0, max_horizon_ = 0;
    size_t bytes_ = 0;
    bool valid_ = false;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLComputePipelineState> rollout_ = nil, group_ = nil, select_ = nil;
    id<MTLBuffer> root_ = nil, actions_ = nil, order_ = nil, results_ = nil, traces_ = nil, writes_ = nil, groups_ = nil, fold_ = nil;
};

}  // namespace futures
