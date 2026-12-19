#include "cpu_share.hpp"

#include <mach/mach_time.h>
#include <pthread.h>
#include <pthread/qos.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr float    kInitialShare  = 0.15f;    // sync jobs; a lag job's window also holds the next rollout
constexpr float    kInitialLag    = 0.30f;
constexpr float    kMinShare      = 0.01f;    // auto mode keeps a little on the CPU, so its rate stays measured
constexpr float    kMaxShare      = 0.85f;
constexpr double   kRateSmoothing = 0.2;
constexpr double   kInitialLead   = 100e-6;   // s the CPU aims to commit before the GPU's part ends
constexpr double   kMinLead       = 20e-6;
constexpr double   kMaxLead       = 600e-6;
constexpr double   kLeadUp        = 25e-6;    // after a job the GPU waited for
constexpr double   kLeadDown      = 1.5e-6;   // after one it did not
constexpr double   kIdleTolerance = 25e-6;    // ignore normal Metal command-buffer boundary transition gaps
constexpr double   kLateLead      = 80e-6;    // only attribute idle gap to CPU when commit lead was < 80 us
constexpr double   kGain          = 0.2;      // fraction of the lead error corrected per job (the split acts a few jobs late)
constexpr float    kMaxStep       = 0.02f;    // most the share moves per job
constexpr double   kStopTimeout   = 5.0;      // s a stopping share waits for a ready signal before giving up
constexpr uint32_t kTile          = 32u;      // FlashPPO's samples per tile

// Host time in seconds, the clock MTLCommandBuffer's GPUStartTime and GPUEndTime use.
double host_now() {
    static const double scale = [] {
        mach_timebase_info_data_t tb;
        mach_timebase_info(&tb);
        return static_cast<double>(tb.numer) / static_cast<double>(tb.denom) * 1e-9;
    }();
    return static_cast<double>(mach_absolute_time()) * scale;
}

void smooth(double& avg, double x) { avg = (avg == 0.0) ? x : avg + kRateSmoothing * (x - avg); }

}  // namespace

CpuPpoShare::CpuPpoShare(id<MTLDevice> device, uint32_t row_floats, uint32_t workers, float fixed_share)
    : cpu_(workers), auto_(fixed_share < 0.0f), debug_(std::getenv("MP_CPU_SHARE_DEBUG") != nullptr) {
    const float fixed = std::min(fixed_share, kMaxShare);
    bal_[idx(CpuShareKind::Sync)].share.store(auto_ ? kInitialShare : fixed);
    bal_[idx(CpuShareKind::Lag)].share.store(auto_ ? kInitialLag : fixed);
    for (Balance& b : bal_) b.lead_target = kInitialLead;
    ready_   = [device newSharedEvent];
    row_buf_ = [device newBufferWithLength:static_cast<NSUInteger>(row_floats) * sizeof(float)
                                   options:MTLResourceStorageModeShared];
    thread_  = std::thread([this] { loop(); });
}

CpuPpoShare::~CpuPpoShare() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stopping_.store(true);
    }
    cv_.notify_all();
    thread_.join();
    for (const CpuShareKind kind : {CpuShareKind::Sync, CpuShareKind::Lag}) {
        const Balance& b = bal_[idx(kind)];
        const Stats&   st = b.stats;
        if (!debug_ || st.jobs == 0u) continue;
        const double n = static_cast<double>(st.jobs);
        std::fprintf(stderr, "[cpu-share] %s: %llu jobs: share %.3f | CPU %.3f ms, GPU part %.3f ms per job | CPU starts "
                     "%.1f us after the GPU part, commits %.1f us before it ends | GPU waited in %llu jobs, %.1f us per job "
                     "on average (%llu of them handed over after the CPU was done) | lead target %.0f us\n",
                     kind == CpuShareKind::Lag ? "lag" : "sync",
                     static_cast<unsigned long long>(st.jobs), st.share / n, st.cpu_s / n * 1e3, st.gpu_s / n * 1e3,
                     st.delay_s / n * 1e6, st.lead_s / n * 1e6, static_cast<unsigned long long>(st.late),
                     st.idle_s / n * 1e6, static_cast<unsigned long long>(st.late_handover), b.lead_target * 1e6);
    }
}

uint32_t CpuPpoShare::gpu_samples(uint32_t n_mb, CpuShareKind kind) const {
    const float    p   = share(kind);
    const uint32_t gpu = (static_cast<uint32_t>(static_cast<float>(n_mb) * (1.0f - p)) / kTile) * kTile;
    return (p <= 0.0f || gpu >= n_mb) ? n_mb : gpu;
}

uint64_t CpuPpoShare::submit(const CpuPpoJob& job, CpuShareKind kind, const uint32_t* perm_segment, uint32_t perm_len) {
    std::lock_guard<std::mutex> lk(mu_);
    Job& j = jobs_.emplace_back();  // the deque never moves its elements, so j.perm.data() stays valid
    j.job  = job;
    j.kind = kind;
    j.v    = ++next_v_;
    if (perm_segment != nullptr) {
        j.perm.assign(perm_segment, perm_segment + perm_len);
        j.job.perm         = j.perm.data();
        j.job.fp.mb_offset = 0u;
    }
    cv_.notify_all();
    return j.v;
}

CpuPpoShare::Job* CpuPpoShare::find_locked(uint64_t v) {
    if (jobs_.empty() || v < jobs_.front().v || v > jobs_.back().v) return nullptr;
    return &jobs_[static_cast<size_t>(v - jobs_.front().v)];
}

void CpuPpoShare::set_gpu_part(uint64_t v, id<MTLCommandBuffer> cb, uint32_t n_gpu) {
    std::lock_guard<std::mutex> lk(mu_);
    if (Job* j = find_locked(v)) {
        j->gpu_part = cb;
        j->n_gpu    = n_gpu;
    }
}

void CpuPpoShare::commit_after(uint64_t v, id<MTLCommandBuffer> cb) {
    std::lock_guard<std::mutex> lk(mu_);
    Job* j = find_locked(v);
    if (j == nullptr) {  // cannot happen: a job stays queued until its buffer is committed
        std::fprintf(stderr, "[metalpuffer] ERROR: CPU share has no job %llu; committing its buffer now\n",
                     static_cast<unsigned long long>(v));
        [cb commit];
        return;
    }
    j->after = cb;
    if (j->done) {
        j->handed_late = true;
        commit_locked(*j);
    }
}

void CpuPpoShare::wait_committed(uint64_t v) {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] {
        const Job* j = find_locked(v);
        return j == nullptr || j->committed;
    });
}

void CpuPpoShare::commit_locked(Job& j) {
    [j.after commit];
    j.committed = true;
    j.t_commit  = host_now();
    cv_.notify_all();
}

void CpuPpoShare::loop() {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    for (;;) {
        Job* j = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return stopping_ || find_locked(next_run_) != nullptr; });
            j = find_locked(next_run_);
            if (j == nullptr) return;  // stopping, nothing left to run
        }
        run(*j);  // the deque keeps references to its elements valid across push_back
        ++next_run_;
    }
}

void CpuPpoShare::run(Job& j) {
    // Wait for the buffer that writes the job's inputs (advantage stats, the last update's weights) to finish.
    const double t_wait = host_now();
    while (ready_.signaledValue < j.v) {
        if (stopping_.load(std::memory_order_relaxed) && host_now() - t_wait > kStopTimeout) {
            std::fprintf(stderr, "[metalpuffer] ERROR: CPU share job %llu never became ready\n",
                         static_cast<unsigned long long>(j.v));
            return;
        }
    }
    const double t_ready = host_now();
    {
        std::lock_guard<std::mutex> lk(mu_);
        learn_locked();  // earlier jobs' buffers have usually completed by now
    }
    cpu_.run(j.job);
    const double t_done = host_now();
    std::lock_guard<std::mutex> lk(mu_);
    j.t_ready = t_ready;
    j.t_done  = t_done;
    j.done    = true;
    if (j.after != nil && !j.committed) commit_locked(j);
    cv_.notify_all();
}

// Drops finished jobs whose buffers have completed, learning from each in auto mode. Called by the share's thread.
void CpuPpoShare::learn_locked() {
    while (!jobs_.empty()) {
        const Job& f = jobs_.front();
        if (!f.done || !f.committed || f.v >= next_run_) break;
        const bool timed = f.gpu_part != nil;
        if (timed && (f.gpu_part.status < MTLCommandBufferStatusCompleted ||
                      f.after.status < MTLCommandBufferStatusCompleted)) {
            break;
        }
        if (timed) learn_from(f);
        jobs_.pop_front();
    }
}

// The GPU's part ran [g0, g1]; the CPU started at t_ready and committed at t_commit; the next buffer started at a0.
// Next split for the job's kind: moves the commit toward lead_target before the GPU's part ends.
void CpuPpoShare::learn_from(const Job& j) {
    Balance&     b     = bal_[idx(j.kind)];
    const double n_cpu = static_cast<double>(j.job.n_end - j.job.n_begin);
    const double n_gpu = static_cast<double>(j.n_gpu);
    const double n_mb  = static_cast<double>(j.job.n_end);
    const double g0 = j.gpu_part.GPUStartTime, g1 = j.gpu_part.GPUEndTime, a0 = j.after.GPUStartTime;
    if (!(g1 > g0) || n_cpu <= 0.0 || n_gpu <= 0.0) return;
    const double idle     = std::max(0.0, a0 - g1);
    const double lead     = g1 - j.t_commit;
    const double delay    = j.t_ready - g0;
    const bool   cpu_wait = j.handed_late || (idle > kIdleTolerance && lead < kLateLead);
    if (debug_) {
        Stats& st = b.stats;
        ++st.jobs;
        st.share   += n_cpu / n_mb;
        st.cpu_s   += j.t_done - j.t_ready;
        st.gpu_s   += g1 - g0;
        st.lead_s  += lead;
        st.delay_s += delay;
        if (cpu_wait) {
            ++st.late;
            st.idle_s += idle;
            if (j.handed_late) ++st.late_handover;
        }
    }
    if (!auto_) return;
    smooth(b.rate_cpu, n_cpu / std::max(j.t_done - j.t_ready, 1e-6));
    smooth(b.rate_gpu, n_gpu / (g1 - g0));
    b.lead_target = cpu_wait ? std::min(b.lead_target + kLeadUp, kMaxLead)
                             : std::max(b.lead_target - kLeadDown, kMinLead);
    // Moving one sample from the GPU to the CPU shortens the lead by 1/rate_gpu + 1/rate_cpu (rates include fixed
    // costs, so this is only the controller's gain; the loop settles where the measured lead meets the target).
    const double s_per_sample = 1.0 / b.rate_gpu + 1.0 / b.rate_cpu;
    const float  step  = static_cast<float>(kGain * (lead - b.lead_target) / (s_per_sample * n_mb));
    const float  share = b.share.load(std::memory_order_relaxed);
    b.share.store(std::clamp(share + std::clamp(step, -kMaxStep, kMaxStep), kMinShare, kMaxShare),
                  std::memory_order_relaxed);
}
