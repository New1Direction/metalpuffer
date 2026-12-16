#pragma once
// Trains part of every FlashPPO minibatch on the CPU, beside the GPU, without making the GPU wait on an event.
//
// Per minibatch the trainer asks gpu_samples() how many samples FlashPPO trains. When the CPU takes the rest, the
// trainer submit()s the CPU's part, which returns a value v, and splits its command buffers there:
//   [... advantage stats] signal(ready, v)  |  [FlashPPO, the GPU's samples]  |  [reduce (+ the CPU's row), AdamW ...]
// It commits the first two at once (naming the second with set_gpu_part(), for timing) and hands the third, which
// reads the CPU's row, to commit_after(v): the share's thread commits it when the row is written. Command buffers run
// in the order they were enqueued, so everything behind it waits for it.
// Measured on an M4: a command-buffer boundary costs the GPU 0.3 us when the next buffer is already committed, while
// an event wait inside a buffer costs it 180-250 us; the CPU sees an end-of-buffer signal about 80 us after the GPU
// gets there, and a buffer committed to an idle GPU starts about 65 us later.
// In auto mode the split is set from both sides' measured rates and the GPU's own start and end times, so the CPU
// commits a margin before the GPU's part ends (the margin grows whenever the GPU is seen waiting).
//
// A Lag job is the tail of one iteration's first minibatch, deferred: the CPU trains it from the end of that
// iteration (ready signal at the end of its last buffer) through the next iteration's rollout, and the next first
// minibatch's reduce adds its row. Its samples are trained with weights one iteration newer than the policy that
// collected them (PPO's ratio and clipping account for that). Each kind balances its own split.

#import <Metal/Metal.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

#include "cpu_ppo.hpp"

enum class CpuShareKind : uint32_t {
    Sync = 0,  // part of a minibatch, trained while the GPU trains the rest of it
    Lag  = 1,  // the deferred tail of an iteration's first minibatch, trained during the next iteration
};

class CpuPpoShare {
public:
    // row_floats: padded_params + 8. fixed_share in (0, 1) fixes the CPU's fraction; a negative value balances it.
    CpuPpoShare(id<MTLDevice> device, uint32_t row_floats, uint32_t workers, float fixed_share);
    ~CpuPpoShare();
    CpuPpoShare(const CpuPpoShare&)            = delete;
    CpuPpoShare& operator=(const CpuPpoShare&) = delete;

    uint32_t gpu_samples(uint32_t n_mb, CpuShareKind kind) const;  // a multiple of 32 below n_mb, or n_mb (no split)
    // job.partial must be row(); returns v. perm_segment, if given, is copied and read in place of job.perm from
    // job.fp.mb_offset on: a Lag job outlives the permutation buffer it came from.
    uint64_t submit(const CpuPpoJob& job, CpuShareKind kind, const uint32_t* perm_segment = nullptr,
                    uint32_t perm_len = 0u);
    // The buffer that trains n_gpu samples on the GPU while the CPU trains job v (for timing).
    void     set_gpu_part(uint64_t v, id<MTLCommandBuffer> cb, uint32_t n_gpu);
    void     commit_after(uint64_t v, id<MTLCommandBuffer> cb);   // enqueued, encoded; committed once v's row is in
    void     wait_committed(uint64_t v);                          // until commit_after(v, ...)'s buffer is committed

    id<MTLSharedEvent> ready_event() const { return ready_; }
    id<MTLBuffer>      row_buffer() const { return row_buf_; }
    float*             row() const { return static_cast<float*>([row_buf_ contents]); }
    float              share(CpuShareKind kind) const { return bal_[idx(kind)].share.load(std::memory_order_relaxed); }
    uint32_t           threads() const { return cpu_.threads(); }

private:
    struct Job {
        CpuPpoJob             job;
        CpuShareKind          kind     = CpuShareKind::Sync;
        std::vector<uint32_t> perm;  // the job's copy of its permutation segment, if it has one
        uint64_t              v        = 0;
        uint32_t              n_gpu    = 0;  // samples the GPU trained in gpu_part
        id<MTLCommandBuffer>  gpu_part = nil;
        id<MTLCommandBuffer>  after    = nil;
        bool                  done = false, committed = false, handed_late = false;  // late: buffer came after the row
        double                t_ready = 0.0, t_done = 0.0, t_commit = 0.0;  // host seconds, as GPUStartTime
    };
    struct Stats {  // MP_CPU_SHARE_DEBUG
        uint64_t jobs = 0, late = 0, late_handover = 0;
        double   share = 0.0, cpu_s = 0.0, gpu_s = 0.0, idle_s = 0.0, lead_s = 0.0, delay_s = 0.0;
    };
    struct Balance {  // one per kind
        std::atomic<float> share{0.0f};
        double             rate_cpu = 0.0, rate_gpu = 0.0;  // samples per second, smoothed
        double             lead_target = 0.0;               // s the CPU aims to commit before the GPU's part ends
        Stats              stats;
    };
    static constexpr size_t idx(CpuShareKind kind) { return static_cast<size_t>(kind); }
    void loop();
    void run(Job& j);
    void commit_locked(Job& j);
    void learn_locked();
    void learn_from(const Job& j);
    Job* find_locked(uint64_t v);

    CpuPpo             cpu_;
    id<MTLSharedEvent> ready_;
    id<MTLBuffer>      row_buf_;
    const bool         auto_;
    const bool         debug_;
    Balance            bal_[2];

    std::mutex              mu_;
    std::condition_variable cv_;
    std::deque<Job>         jobs_;  // by v: queued, running, and finished ones not yet learned from
    uint64_t                next_v_ = 0, next_run_ = 1;
    std::atomic<bool>       stopping_{false};
    std::thread             thread_;
};
