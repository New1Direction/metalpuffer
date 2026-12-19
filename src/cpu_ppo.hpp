#pragma once
// The CPU's share of a FlashPPO training step.
//
// FlashPPO's GPU slices each sum the gradients of a range of a minibatch's samples into one row of the partials
// buffer, and flash_ppo_reduce adds the rows and divides by the minibatch size. CpuPpo runs the same forward pass,
// PPO loss and backward pass on another range of the minibatch's samples and writes one more row, so the GPU and
// the CPU together train every sample of the minibatch exactly once.
//
// The matrix products go through Accelerate's BLAS, which runs them on the CPU's matrix unit. W matrices are read
// from the fp32 master weights and rounded to fp16, the values FlashPPO reads from the fp16 copy; activations and
// gradients stay fp32.

#include <cstdint>
#include <memory>

#include "../shaders/common.h"

// One CPU share: FlashPPO's inputs, read where the GPU wrote them, and the sample range [n_begin, n_end) of the
// minibatch, numbered as FlashPPO numbers it (timestep-major, mapped through perm unless fp.contiguous).
struct CpuPpoJob {
    const uint16_t*      obs          = nullptr;  // [T * B, fp.obs_dim_pad] fp16 bits
    const void*          actions      = nullptr;  // [T * B, stride] int32 (discrete) or float (continuous)
    const float*         old_logprobs = nullptr;  // [T * B]
    const float*         old_values   = nullptr;
    const float*         advantages   = nullptr;
    const float*         returns      = nullptr;
    const uint8_t*       masks        = nullptr;  // [T * B, pp.actor_out_dim] when pp.use_action_mask
    const uint32_t*      perm         = nullptr;  // this epoch's permutation, as FlashPPO's perm binding
    const float*         weights      = nullptr;  // fp32 master weights (weights_arena)
    const float*         rms_mean     = nullptr;  // [fp.obs_dim] when fp.use_obs_rms
    const float*         rms_inv_std  = nullptr;
    const PpoMetricsBuf* metrics      = nullptr;  // adv_mean and adv_inv_std of the minibatch
    FlashPpoParams       fp{};
    PpoLossParams        pp{};
    uint32_t             hidden     = 0;          // H of the one-layer MLP (64 or 128)
    uint32_t             vtrace_lag = 0;          // 1 = IMPALA V-Trace truncation on 1-lagged deferred share
    uint32_t             n_begin    = 0;
    uint32_t             n_end   = 0;
    float*               partial = nullptr;       // fp.padded_params + 8 floats, overwritten
};

class CpuPpo {
public:
    // workers: threads besides the caller of run(); chunk_rows: samples per BLAS call.
    explicit CpuPpo(uint32_t workers, uint32_t chunk_rows = 512u);
    ~CpuPpo();
    CpuPpo(const CpuPpo&)            = delete;
    CpuPpo& operator=(const CpuPpo&) = delete;

    // Writes the job's partial row: summed gradients at the parameters' offsets, zeros elsewhere, then the summed
    // pg_loss, vf_loss, entropy, approx_kl and clipfrac at padded_params + 0..4. Blocks until done.
    void run(const CpuPpoJob& job);

    uint32_t threads() const;  // workers + the caller

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
