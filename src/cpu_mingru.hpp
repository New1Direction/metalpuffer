#pragma once
// Zero-Staleness UMA CPU + Apple M4 SME2 (cblas_sgemm) + ARM64 NEON Co-Training for Recurrent MinGRU (H=32).
//
// Under --no-adv-norm (--cpu-mingru / --m4-maxout), each sequence in a minibatch has an independent forward pass,
// inline per-sequence GAE (--gae-recompute), PPO clipped policy/value loss, and recurrent backward pass.
// Per minibatch, CpuMinGruShare assigns sequences [0, MB_gpu) to the GPU and [MB_gpu, MB) to the CPU+SME2 pool:
//   [Rollout / prev update] signal(ready, v) | [GPU mbi: MB_gpu seqs] | [cpu_mingru_grad_add + grad_norm + Muon/AdamW]
// Using the same zero-GPU-wait commit_after(v) handoff as CpuPpoShare, the CPU commits the optimizer command buffer
// ~100 us before the GPU finishes its sequences, achieving 0.3 us command-buffer chaining and 0 staleness.

#import <Metal/Metal.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "../shaders/common.h"

namespace mp {

struct CpuMinGruJob {
    const uint16_t* obs           = nullptr;  // sl.obs [T+1, B_total, obs_dim_pad] fp16 bits
    const uint16_t* h0_saved      = nullptr;  // sl.h0_saved [L, B_total, 32] fp16 bits
    const void*     actions       = nullptr;  // sl.actions [T, B_total, stride] int32
    const float*    old_logprobs  = nullptr;  // sl.logprobs [T, B_total]
    const float*    old_values    = nullptr;  // sl.values [T, B_total]
    const float*    rewards       = nullptr;  // sl.rewards [T, B_total]
    const float*    dones         = nullptr;  // sl.dones [T+1, B_total]
    const float*    advantages    = nullptr;  // sl.advantages [T, B_total] (when !gae_recompute)
    const float*    returns       = nullptr;  // sl.returns [T, B_total] (when !gae_recompute)
    const uint8_t*  masks         = nullptr;  // sl.masks [T+1, B_total, O] (when use_action_mask)
    const uint32_t* perm          = nullptr;  // epoch permutation buffer
    const float*    weights       = nullptr;  // fp32 master weights (weights_arena)
    const float*    rms_mean      = nullptr;  // [obs_dim] (when use_obs_rms)
    const float*    rms_inv_std   = nullptr;
    uint32_t        T             = 0;
    uint32_t        B_total       = 0;
    uint32_t        MB_total      = 0;
    uint32_t        mb_offset     = 0;        // mbi * MB_total in perm
    uint32_t        seq_begin     = 0;        // MB_gpu
    uint32_t        seq_end       = 0;        // MB_total
    uint32_t        contiguous    = 0;
    uint32_t        obs_dim       = 0;
    uint32_t        obs_dim_pad   = 0;
    uint32_t        use_obs_rms   = 0;
    uint32_t        use_bf16      = 0;
    uint32_t        num_layers    = 0;
    uint32_t        gae_recompute = 0;
    uint32_t        clamp_rewards = 0;
    uint32_t        vtrace_lag    = 0;
    uint32_t        rms_norm      = 0;
    float           gamma         = 0.99f;
    float           gae_lambda    = 0.95f;
    uint32_t        padded_params = 0;
    uint32_t        w_enc_off     = 0;
    uint32_t        b_enc_off     = 0;
    uint32_t        w_blk_off[8]  = {};
    uint32_t        b_blk_off[8]  = {};
    uint32_t        w_act_off     = 0;
    uint32_t        b_act_off     = 0;
    uint32_t        w_crt_off     = 0;
    uint32_t        b_crt_off     = 0;
    PpoLossParams       pp{};
    const PpoMetricsBuf* metrics  = nullptr;  // supplies adv_mean & adv_inv_std when pp.normalize_adv != 0
    float*              partial   = nullptr;  // [padded_params + 8]: unscaled grad sums + 5 metric sums
};

class CpuMinGru {
public:
    explicit CpuMinGru(uint32_t workers, uint32_t max_seq_chunk = 16u);
    ~CpuMinGru();
    CpuMinGru(const CpuMinGru&)            = delete;
    CpuMinGru& operator=(const CpuMinGru&) = delete;

    void     run(const CpuMinGruJob& job);
    uint32_t threads() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

enum class MinGruShareKind : uint32_t {
    Sync = 0,  // sequences [MB_gpu, MB) trained concurrently with the GPU's [0, MB_gpu)
    Lag  = 1,  // deferred tail of iteration's first minibatch, trained across the next GPU rollout
};

class CpuMinGruShare {
public:
    // row_floats: padded_params + 8. fixed_share < 0 enables closed-loop GPU-timestamp auto-balancing.
    CpuMinGruShare(id<MTLDevice> device, uint32_t row_floats, uint32_t workers, float fixed_share);
    ~CpuMinGruShare();
    CpuMinGruShare(const CpuMinGruShare&)            = delete;
    CpuMinGruShare& operator=(const CpuMinGruShare&) = delete;

    // Sequences [0, MB_gpu) for the GPU, rounded down to a multiple of seqs_per_tile (64 / T); >= seqs_per_tile.
    uint32_t gpu_sequences(uint32_t mb_total, uint32_t seqs_per_tile,
                           MinGruShareKind kind = MinGruShareKind::Sync) const;
    uint64_t submit(const CpuMinGruJob& job, MinGruShareKind kind = MinGruShareKind::Sync,
                    const uint32_t* perm_segment = nullptr, uint32_t perm_len = 0u);
    void     set_gpu_part(uint64_t v, id<MTLCommandBuffer> cb, uint32_t mb_gpu);
    void     commit_after(uint64_t v, id<MTLCommandBuffer> cb);
    void     wait_committed(uint64_t v);

    id<MTLSharedEvent> ready_event() const { return ready_; }
    id<MTLBuffer>      row_buffer() const { return row_buf_; }
    float*             row() const { return static_cast<float*>([row_buf_ contents]); }
    float              share(MinGruShareKind kind = MinGruShareKind::Sync) const {
        return bal_[idx(kind)].share.load(std::memory_order_relaxed);
    }
    uint32_t           threads() const { return cpu_.threads(); }

private:
    struct Job {
        CpuMinGruJob          job;
        MinGruShareKind       kind     = MinGruShareKind::Sync;
        std::vector<uint32_t> perm;
        uint64_t              v        = 0;
        uint32_t              mb_gpu   = 0;
        id<MTLCommandBuffer>  gpu_part = nil;
        id<MTLCommandBuffer>  after    = nil;
        bool                  done = false, committed = false, handed_late = false;
        double                t_ready = 0.0, t_done = 0.0, t_commit = 0.0;
    };
    struct Stats {
        uint64_t jobs = 0, late = 0, late_handover = 0;
        double   share = 0.0, cpu_s = 0.0, gpu_s = 0.0, idle_s = 0.0, lead_s = 0.0, delay_s = 0.0;
    };
    struct Balance {
        std::atomic<float> share{0.0f};
        double             rate_cpu    = 0.0;
        double             rate_gpu    = 0.0;
        double             lead_target = 0.0;
        Stats              stats{};
    };
    static constexpr size_t idx(MinGruShareKind kind) { return static_cast<size_t>(kind); }

    void loop();
    void run(Job& j);
    void commit_locked(Job& j);
    void learn_locked();
    void learn_from(const Job& j);
    Job* find_locked(uint64_t v);

    CpuMinGru          cpu_;
    id<MTLSharedEvent> ready_;
    id<MTLBuffer>      row_buf_;
    const bool         auto_;
    const bool         debug_;
    Balance            bal_[2];

    std::mutex              mu_;
    std::condition_variable cv_;
    std::deque<Job>         jobs_;
    uint64_t                next_v_ = 0, next_run_ = 1;
    std::atomic<bool>       stopping_{false};
    std::thread             thread_;
};

}  // namespace mp
