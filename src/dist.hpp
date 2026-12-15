#pragma once

// ============================================================================
// metalpuffer — Zero-Dependency Multi-Mac Distributed Metal Engine
//
// Pure POSIX TCP sockets (TCP_NODELAY) engineered for Thunderbolt 4/5 Bridge
// (40-80 Gbps), 10GbE, LAN, or local loopback multi-rank clusters.
//
// Modes:
//   1. `sync`: Synchronous Data-Parallel / Local-SGD / DiLoCo-PPO
//      - Rank 0 broadcasts initial weights + obs_rms to all W-1 workers.
//      - Every `--sync-every K` iterations, all ranks AllReduce flat FP32
//        `weights_arena` (with optional DiLoCo outer momentum `--dist-momentum`)
//        and merge `obs_rms`/`c_rms` EXACTLY via parallel Chan's Welford formula!
//   2. `pbt`: Asynchronous Heterogeneous Population-Based Training
//      - Rank 0 runs a non-blocking poll() coordinator thread; heterogeneous Macs
//        train at full independent speed with ZERO barrier stalls, periodically
//        reporting metrics/weights and exploiting top-rank weights + exploring
//        perturbed (lr, ent_coef, clip_coef).
//
// ZERO dynamic heap allocations inside sync_step() / pbt_step() hot paths!
// ============================================================================

#include "metal_ctx.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace mp {

static constexpr uint32_t DIST_MAGIC_HELLO = 0x4D504431u; // "MPD1"
static constexpr uint32_t DIST_MAGIC_SYNC  = 0x4D505359u; // "MPSY"
static constexpr uint32_t DIST_MAGIC_PBT   = 0x4D505042u; // "MPPB"
static constexpr uint32_t DIST_MAGIC_BYE   = 0x4D504259u; // "MPBY"

struct DistHello {
    uint32_t magic;
    uint32_t rank;
    uint32_t world;
    uint32_t mode;          // 0 = sync, 1 = pbt
    uint32_t num_pols;
    uint32_t weight_floats; // padded_param_count() per policy
    uint32_t obs_dim;
    uint32_t c_obs_dim;
    uint32_t has_obs_rms;
    uint32_t pad0;
};

struct DistSyncMsg {
    uint32_t magic;
    uint32_t rank;
    uint32_t iter;
    uint32_t flags;         // bit 0: has_rms_payload
    float    local_sps;
    float    cluster_sps;
    float    ep_return;
    float    pad0;
};

struct DistPbtReq {
    uint32_t magic;
    uint32_t rank;
    uint32_t iter;
    uint32_t flags;         // bit 0: has_rms_payload
    float    score;
    float    local_sps;
    float    lr;
    float    ent_coef;
    float    clip_coef;
    uint32_t pad0;
};

struct DistPbtReply {
    uint32_t magic;
    uint32_t exploit;       // 0 = keep current weights, 1 = overwrite weights + hyperparams
    uint32_t donor_rank;
    uint32_t flags;         // bit 0: has_rms_payload
    float    cluster_sps;
    float    best_score;
    float    new_lr;
    float    new_ent_coef;
    float    new_clip_coef;
    uint32_t pad0;
};

struct DistSyncResult {
    bool   ok          = true;
    double sync_ms     = 0.0;
    double cluster_sps = 0.0;
    bool   exploited   = false;
    uint32_t donor_rank = 0;
    float  new_lr      = 0.0f;
    float  new_ent     = 0.0f;
    float  new_clip    = 0.0f;
};

class DistCtx {
public:
    bool        enabled       = false;
    bool        is_pbt        = false;
    uint32_t    rank          = 0;
    uint32_t    world         = 1;
    uint32_t    sync_every    = 4;
    float       momentum      = 0.0f;
    std::string master_host;
    uint16_t    master_port   = 29500;

    uint32_t    num_pols      = 1;
    uint32_t    w_floats_pol  = 0;
    size_t      total_w_floats = 0;
    uint32_t    obs_dim       = 0;
    uint32_t    c_obs_dim     = 0;
    bool        has_obs_rms   = false;
    size_t      rms_floats    = 0; // num_pols * 3 * (obs_dim + c_obs_dim)

    uint64_t    sync_count    = 0;
    uint64_t    exploit_count = 0;

    ~DistCtx() { close(); }

    static bool parse_host_port(const std::string& addr, std::string& host, uint16_t& port) {
        if (addr.empty()) return false;
        size_t colon = addr.rfind(':');
        if (colon == std::string::npos) {
            host = addr;
            port = 29500;
            return true;
        }
        host = addr.substr(0, colon);
        if (host.empty()) host = "0.0.0.0";
        unsigned long p = std::strtoul(addr.substr(colon + 1).c_str(), nullptr, 10);
        if (p == 0 || p > 65535) return false;
        port = static_cast<uint16_t>(p);
        return true;
    }

    bool init(const EngineConfig& cfg, PufferNet* nets, uint32_t num_pols_, const MetalCtx& mctx) {
        if (cfg.dist_master.empty() || cfg.dist_world <= 1u) {
            enabled = false;
            return true;
        }
        ::signal(SIGPIPE, SIG_IGN);

        if (!parse_host_port(cfg.dist_master, master_host, master_port)) {
            std::fprintf(stderr, "[metalpuffer-dist] FATAL: invalid --dist-master '%s'\n", cfg.dist_master.c_str());
            return false;
        }
        if (cfg.dist_rank >= cfg.dist_world) {
            std::fprintf(stderr, "[metalpuffer-dist] FATAL: --dist-rank %u >= --dist-world %u\n",
                         cfg.dist_rank, cfg.dist_world);
            return false;
        }

        enabled       = true;
        is_pbt        = (cfg.dist_mode == "pbt");
        rank          = cfg.dist_rank;
        world         = cfg.dist_world;
        sync_every    = std::max(1u, cfg.dist_sync_every);
        momentum      = std::clamp(cfg.dist_momentum, 0.0f, 0.95f);
        num_pols      = num_pols_;
        w_floats_pol  = nets[0].padded_param_count();
        total_w_floats = static_cast<size_t>(num_pols) * w_floats_pol;
        obs_dim       = nets[0].obs_dim;
        c_obs_dim     = nets[0].critic_obs_dim;
        has_obs_rms   = nets[0].has_obs_rms;
        rms_floats    = has_obs_rms ? (static_cast<size_t>(num_pols) * 3u * (obs_dim + c_obs_dim)) : 0u;

        // Pre-allocate ALL staging buffers ONCE (zero hot-loop heap allocations!)
        send_w_.assign(total_w_floats, 0.0f);
        recv_w_.assign(total_w_floats, 0.0f);
        if (has_obs_rms) {
            send_rms_.assign(rms_floats, 0.0f);
            recv_rms_.assign(rms_floats, 0.0f);
            prev_rms_.assign(rms_floats, 0.0f);
        }
        if (rank == 0u && !is_pbt) {
            acc_w_.assign(total_w_floats, 0.0);
            anchor_w_.assign(total_w_floats, 0.0f);
            outer_v_.assign(total_w_floats, 0.0f);
            if (has_obs_rms) {
                acc_rms_.assign(rms_floats, 0.0);
            }
        }
        if (rank == 0u && is_pbt) {
            pbt_slots_.resize(world);
            for (uint32_t r = 0; r < world; ++r) {
                pbt_slots_[r].weights.assign(total_w_floats, 0.0f);
                if (has_obs_rms) pbt_slots_[r].rms.assign(rms_floats, 0.0f);
                pbt_slots_[r].lr        = cfg.lr;
                pbt_slots_[r].ent_coef  = cfg.ent_coef;
                pbt_slots_[r].clip_coef = cfg.clip_coef;
            }
            pbt_tmp_w_.assign(total_w_floats, 0.0f);
            if (has_obs_rms) pbt_tmp_rms_.assign(rms_floats, 0.0f);
            pcg32_seed(&pbt_rng_, cfg.seed * 0x9E3779B97F4A7C15ULL + 1337ULL, 424242ULL);
        }

        // Pack initial weights from nets (Rank 0 is authoritative!)
        pack_weights_from_nets(nets, send_w_);
        if (has_obs_rms) pack_rms_from_nets(nets, send_rms_);

        if (rank == 0u) {
            if (!setup_master_accept()) return false;
            if (!is_pbt) {
                std::memcpy(anchor_w_.data(), send_w_.data(), total_w_floats * sizeof(float));
                // Broadcast Rank 0 initial weights + rms to all W-1 workers
                for (uint32_t r = 1u; r < world; ++r) {
                    if (!send_all(worker_fds_[r], send_w_.data(), total_w_floats * sizeof(float))) return false;
                    if (has_obs_rms && !send_all(worker_fds_[r], send_rms_.data(), rms_floats * sizeof(float))) return false;
                }
            } else {
                // PBT: initialize rank 0 slot, broadcast initial weights so all start consistent, then launch coordinator thread
                for (uint32_t r = 0; r < world; ++r) {
                    std::memcpy(pbt_slots_[r].weights.data(), send_w_.data(), total_w_floats * sizeof(float));
                    if (has_obs_rms) std::memcpy(pbt_slots_[r].rms.data(), send_rms_.data(), rms_floats * sizeof(float));
                }
                for (uint32_t r = 1u; r < world; ++r) {
                    if (!send_all(worker_fds_[r], send_w_.data(), total_w_floats * sizeof(float))) return false;
                    if (has_obs_rms && !send_all(worker_fds_[r], send_rms_.data(), rms_floats * sizeof(float))) return false;
                }
                pbt_stop_.store(false);
                pbt_thread_ = std::thread([this]() { pbt_coordinator_loop(); });
            }
            if (has_obs_rms) std::memcpy(prev_rms_.data(), send_rms_.data(), rms_floats * sizeof(float));
        } else {
            if (!connect_worker()) return false;
            if (!recv_all(master_fd_, recv_w_.data(), total_w_floats * sizeof(float))) return false;
            unpack_weights_to_nets(recv_w_, nets, mctx);
            if (has_obs_rms) {
                if (!recv_all(master_fd_, recv_rms_.data(), rms_floats * sizeof(float))) return false;
                unpack_rms_to_nets(recv_rms_, nets);
                std::memcpy(prev_rms_.data(), recv_rms_.data(), rms_floats * sizeof(float));
            }
        }

        if (!cfg.quiet) {
            std::printf("[metalpuffer-dist] Ready: mode=%s | rank=%u/%u | master=%s:%u | sync_every=%u%s | payload=%.2f MB\n",
                        is_pbt ? "pbt(async)" : (momentum > 0.0f ? "diloco(sync)" : "sync(local-sgd)"),
                        rank, world, master_host.c_str(), master_port, sync_every,
                        (!is_pbt && momentum > 0.0f) ? (" | beta=" + std::to_string(momentum)).c_str() : "",
                        static_cast<double>((total_w_floats + rms_floats) * sizeof(float)) / (1024.0 * 1024.0));
            std::fflush(stdout);
        }
        return true;
    }

    // Synchronous Data-Parallel / Local-SGD / DiLoCo-PPO step
    // Caller MUST have already waited for GPU training command buffer completion!
    DistSyncResult sync_step(
        PufferNet* nets,
        const MetalCtx& mctx,
        uint32_t iter,
        float local_sps,
        float ep_return
    ) {
        DistSyncResult res{};
        if (!enabled || is_pbt) return res;
        auto t0 = std::chrono::steady_clock::now();

        pack_weights_from_nets(nets, send_w_);
        if (has_obs_rms) pack_rms_from_nets(nets, send_rms_);

        if (rank == 0u) {
            // 1. Accumulate Rank 0 weights & incremental Chan Welford RMS delta
            for (size_t i = 0; i < total_w_floats; ++i) acc_w_[i] = static_cast<double>(send_w_[i]);
            if (has_obs_rms) {
                // Start global RMS from prev_rms_, then merge Rank 0's local delta
                for (size_t i = 0; i < rms_floats; ++i) acc_rms_[i] = static_cast<double>(prev_rms_[i]);
                merge_rms_delta_into_acc(send_rms_, prev_rms_, acc_rms_);
            }
            double sum_sps = static_cast<double>(local_sps);

            // 2. Receive from all W-1 workers and accumulate in double
            for (uint32_t r = 1u; r < world; ++r) {
                DistSyncMsg hdr{};
                if (!recv_all(worker_fds_[r], &hdr, sizeof(hdr)) || hdr.magic != DIST_MAGIC_SYNC) {
                    res.ok = false;
                    return res;
                }
                if (!recv_all(worker_fds_[r], recv_w_.data(), total_w_floats * sizeof(float))) {
                    res.ok = false;
                    return res;
                }
                for (size_t i = 0; i < total_w_floats; ++i) acc_w_[i] += static_cast<double>(recv_w_[i]);
                if (has_obs_rms) {
                    if (!recv_all(worker_fds_[r], recv_rms_.data(), rms_floats * sizeof(float))) {
                        res.ok = false;
                        return res;
                    }
                    merge_rms_delta_into_acc(recv_rms_, prev_rms_, acc_rms_);
                }
                sum_sps += static_cast<double>(hdr.local_sps);
            }

            // 3. Average + Optional DiLoCo Outer Momentum (beta = 0 -> exact FedAvg/Local-SGD)
            const double inv_w = 1.0 / static_cast<double>(world);
            if (momentum > 0.0f) {
                const float beta = momentum;
                for (size_t i = 0; i < total_w_floats; ++i) {
                    float w_avg = static_cast<float>(acc_w_[i] * inv_w);
                    float delta = w_avg - anchor_w_[i];
                    float v_new = beta * outer_v_[i] + delta;
                    float w_new = anchor_w_[i] + v_new;
                    outer_v_[i]  = v_new;
                    anchor_w_[i] = w_new;
                    send_w_[i]   = w_new;
                }
            } else {
                for (size_t i = 0; i < total_w_floats; ++i) {
                    send_w_[i] = static_cast<float>(acc_w_[i] * inv_w);
                }
            }

            if (has_obs_rms) {
                for (size_t i = 0; i < rms_floats; ++i) {
                    send_rms_[i] = static_cast<float>(acc_rms_[i]);
                    prev_rms_[i] = send_rms_[i];
                }
            }

            // 4. Broadcast merged weights + exact pooled RMS + cluster_sps back to all workers
            DistSyncMsg bcast{};
            bcast.magic       = DIST_MAGIC_SYNC;
            bcast.rank        = 0u;
            bcast.iter        = iter;
            bcast.flags       = has_obs_rms ? 1u : 0u;
            bcast.local_sps   = local_sps;
            bcast.cluster_sps = static_cast<float>(sum_sps);
            bcast.ep_return   = ep_return;

            for (uint32_t r = 1u; r < world; ++r) {
                if (!send_all(worker_fds_[r], &bcast, sizeof(bcast)) ||
                    !send_all(worker_fds_[r], send_w_.data(), total_w_floats * sizeof(float)) ||
                    (has_obs_rms && !send_all(worker_fds_[r], send_rms_.data(), rms_floats * sizeof(float)))) {
                    res.ok = false;
                    return res;
                }
            }

            unpack_weights_to_nets(send_w_, nets, mctx);
            if (has_obs_rms) unpack_rms_to_nets(send_rms_, nets);
            res.cluster_sps = sum_sps;
        } else {
            DistSyncMsg hdr{};
            hdr.magic       = DIST_MAGIC_SYNC;
            hdr.rank        = rank;
            hdr.iter        = iter;
            hdr.flags       = has_obs_rms ? 1u : 0u;
            hdr.local_sps   = local_sps;
            hdr.cluster_sps = 0.0f;
            hdr.ep_return   = ep_return;

            if (!send_all(master_fd_, &hdr, sizeof(hdr)) ||
                !send_all(master_fd_, send_w_.data(), total_w_floats * sizeof(float)) ||
                (has_obs_rms && !send_all(master_fd_, send_rms_.data(), rms_floats * sizeof(float)))) {
                res.ok = false;
                return res;
            }

            DistSyncMsg bcast{};
            if (!recv_all(master_fd_, &bcast, sizeof(bcast)) || bcast.magic != DIST_MAGIC_SYNC ||
                !recv_all(master_fd_, recv_w_.data(), total_w_floats * sizeof(float)) ||
                (has_obs_rms && !recv_all(master_fd_, recv_rms_.data(), rms_floats * sizeof(float)))) {
                res.ok = false;
                return res;
            }

            unpack_weights_to_nets(recv_w_, nets, mctx);
            if (has_obs_rms) {
                unpack_rms_to_nets(recv_rms_, nets);
                std::memcpy(prev_rms_.data(), recv_rms_.data(), rms_floats * sizeof(float));
            }
            res.cluster_sps = static_cast<double>(bcast.cluster_sps);
        }

        sync_count++;
        auto t1 = std::chrono::steady_clock::now();
        res.sync_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

    // Asynchronous Heterogeneous Population-Based Training step (ZERO global barriers!)
    DistSyncResult pbt_step(
        PufferNet* nets,
        const MetalCtx& mctx,
        uint32_t iter,
        float score,
        float local_sps,
        float cur_lr,
        float cur_ent,
        float cur_clip
    ) {
        DistSyncResult res{};
        res.new_lr   = cur_lr;
        res.new_ent  = cur_ent;
        res.new_clip = cur_clip;
        if (!enabled || !is_pbt) return res;

        auto t0 = std::chrono::steady_clock::now();
        pack_weights_from_nets(nets, send_w_);
        if (has_obs_rms) pack_rms_from_nets(nets, send_rms_);

        DistPbtReq req{};
        req.magic     = DIST_MAGIC_PBT;
        req.rank      = rank;
        req.iter      = iter;
        req.flags     = has_obs_rms ? 1u : 0u;
        req.score     = score;
        req.local_sps = local_sps;
        req.lr        = cur_lr;
        req.ent_coef  = cur_ent;
        req.clip_coef = cur_clip;

        DistPbtReply rep{};
        if (rank == 0u) {
            process_pbt_request_locked(req, send_w_, send_rms_, rep, recv_w_, recv_rms_);
        } else {
            if (!send_all(master_fd_, &req, sizeof(req)) ||
                !send_all(master_fd_, send_w_.data(), total_w_floats * sizeof(float)) ||
                (has_obs_rms && !send_all(master_fd_, send_rms_.data(), rms_floats * sizeof(float)))) {
                res.ok = false;
                return res;
            }
            if (!recv_all(master_fd_, &rep, sizeof(rep)) || rep.magic != DIST_MAGIC_PBT) {
                res.ok = false;
                return res;
            }
            if (rep.exploit != 0u) {
                if (!recv_all(master_fd_, recv_w_.data(), total_w_floats * sizeof(float)) ||
                    (has_obs_rms && !recv_all(master_fd_, recv_rms_.data(), rms_floats * sizeof(float)))) {
                    res.ok = false;
                    return res;
                }
            }
        }

        res.cluster_sps = static_cast<double>(rep.cluster_sps);
        if (rep.exploit != 0u) {
            unpack_weights_to_nets(recv_w_, nets, mctx);
            if (has_obs_rms) unpack_rms_to_nets(recv_rms_, nets);
            res.exploited  = true;
            res.donor_rank = rep.donor_rank;
            res.new_lr     = rep.new_lr;
            res.new_ent    = rep.new_ent_coef;
            res.new_clip   = rep.new_clip_coef;
            exploit_count++;
        }
        sync_count++;
        auto t1 = std::chrono::steady_clock::now();
        res.sync_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return res;
    }

    // Initial hyperparameter perturbation for PBT workers (rank 0 keeps base hyperparams)
    void pbt_init_hyperparams(float& lr, float& ent_coef, float& clip_coef, uint64_t seed) const {
        if (!enabled || !is_pbt || rank == 0u) return;
        Pcg32 rng;
        pcg32_seed(&rng, seed + static_cast<uint64_t>(rank) * 2654435761ULL, rank * 97ULL + 13ULL);
        auto jitter = [&](float v, float lo, float hi, float span) {
            float m = 1.0f + (pcg32_uniform(&rng) * 2.0f - 1.0f) * span;
            return std::clamp(v * m, lo, hi);
        };
        lr        = jitter(lr,        1e-5f, 3e-2f, 0.35f);
        ent_coef  = jitter(ent_coef,  1e-4f, 0.20f, 0.35f);
        clip_coef = jitter(clip_coef, 0.05f, 0.40f, 0.15f);
    }

    void close() {
        if (pbt_thread_.joinable()) {
            // Wait briefly for workers to send BYE or close cleanly before stopping coordinator
            pbt_stop_.store(true);
            pbt_thread_.join();
        }
        if (master_fd_ >= 0) {
            if (is_pbt) {
                DistPbtReq bye{};
                bye.magic = DIST_MAGIC_BYE;
                bye.rank  = rank;
                (void)send_all(master_fd_, &bye, sizeof(bye));
            }
            ::close(master_fd_);
            master_fd_ = -1;
        }
        for (int& fd : worker_fds_) {
            if (fd >= 0) { ::close(fd); fd = -1; }
        }
        worker_fds_.clear();
        if (listen_fd_ >= 0) {
            ::close(listen_fd_);
            listen_fd_ = -1;
        }
        enabled = false;
    }

private:
    int              listen_fd_ = -1;
    int              master_fd_ = -1;
    std::vector<int> worker_fds_;

    // Pre-allocated flat staging buffers (zero hot-loop heap allocs!)
    std::vector<float>  send_w_, recv_w_;
    std::vector<float>  send_rms_, recv_rms_, prev_rms_;
    std::vector<double> acc_w_, acc_rms_;
    std::vector<float>  anchor_w_, outer_v_;

    // PBT Coordinator State (Rank 0 only)
    struct PbtSlot {
        bool               reported  = false;
        uint32_t           reports   = 0;
        uint32_t           iter      = 0;
        float              score     = -1e9f;
        float              local_sps = 0.0f;
        float              lr        = 3e-3f;
        float              ent_coef  = 0.01f;
        float              clip_coef = 0.2f;
        std::vector<float> weights;
        std::vector<float> rms;
    };
    std::mutex           pbt_mu_;
    std::vector<PbtSlot> pbt_slots_;
    std::vector<float>   pbt_tmp_w_, pbt_tmp_rms_;
    Pcg32                pbt_rng_{};
    std::atomic<bool>    pbt_stop_{false};
    std::thread          pbt_thread_;

    static void tune_socket(int fd) {
        int one = 1;
        (void)::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        int buf_sz = 4 * 1024 * 1024;
        (void)::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf_sz, sizeof(buf_sz));
        (void)::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf_sz, sizeof(buf_sz));
    }

    static bool send_all(int fd, const void* buf, size_t len) {
        const uint8_t* p = static_cast<const uint8_t*>(buf);
        size_t sent = 0;
        while (sent < len) {
            ssize_t n = ::send(fd, p + sent, len - sent, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    static bool recv_all(int fd, void* buf, size_t len) {
        uint8_t* p = static_cast<uint8_t*>(buf);
        size_t got = 0;
        while (got < len) {
            ssize_t n = ::recv(fd, p + got, len - got, 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            got += static_cast<size_t>(n);
        }
        return true;
    }

    bool setup_master_accept() {
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ < 0) {
            std::fprintf(stderr, "[metalpuffer-dist] FATAL: socket() failed\n");
            return false;
        }
        int one = 1;
        (void)::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(master_port);
        addr.sin_addr.s_addr = INADDR_ANY;
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            std::fprintf(stderr, "[metalpuffer-dist] FATAL: bind(:%u) failed (errno=%d)\n", master_port, errno);
            return false;
        }
        if (::listen(listen_fd_, static_cast<int>(world * 2u)) != 0) {
            std::fprintf(stderr, "[metalpuffer-dist] FATAL: listen() failed\n");
            return false;
        }

        worker_fds_.assign(world, -1);
        uint32_t connected = 0u;
        while (connected < world - 1u) {
            sockaddr_in cli{};
            socklen_t clen = sizeof(cli);
            int cfd = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
            if (cfd < 0) {
                if (errno == EINTR) continue;
                std::fprintf(stderr, "[metalpuffer-dist] FATAL: accept() failed\n");
                return false;
            }
            tune_socket(cfd);
            DistHello h{};
            if (!recv_all(cfd, &h, sizeof(h)) || h.magic != DIST_MAGIC_HELLO) {
                std::fprintf(stderr, "[metalpuffer-dist] FATAL: bad worker handshake\n");
                ::close(cfd);
                return false;
            }
            if (h.rank == 0u || h.rank >= world || worker_fds_[h.rank] >= 0 ||
                h.world != world || h.mode != (is_pbt ? 1u : 0u) ||
                h.num_pols != num_pols || h.weight_floats != w_floats_pol ||
                h.obs_dim != obs_dim || h.c_obs_dim != c_obs_dim ||
                h.has_obs_rms != (has_obs_rms ? 1u : 0u)) {
                std::fprintf(stderr,
                    "[metalpuffer-dist] FATAL: config mismatch from rank %u (world=%u, mode=%u, w=%u, obs=%u, rms=%u)\n",
                    h.rank, h.world, h.mode, h.weight_floats, h.obs_dim, h.has_obs_rms);
                ::close(cfd);
                return false;
            }
            worker_fds_[h.rank] = cfd;
            connected++;
        }
        ::close(listen_fd_);
        listen_fd_ = -1;
        return true;
    }

    bool connect_worker() {
        struct addrinfo hints{}, *res = nullptr;
        hints.ai_family   = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        char port_str[16];
        std::snprintf(port_str, sizeof(port_str), "%u", master_port);
        if (::getaddrinfo(master_host.c_str(), port_str, &hints, &res) != 0 || !res) {
            std::fprintf(stderr, "[metalpuffer-dist] FATAL: cannot resolve '%s:%u'\n",
                         master_host.c_str(), master_port);
            return false;
        }

        int fd = -1;
        for (int attempt = 0; attempt < 300; ++attempt) { // up to 15s retry
            fd = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
            if (fd < 0) break;
            if (::connect(fd, res->ai_addr, res->ai_addrlen) == 0) {
                break;
            }
            ::close(fd);
            fd = -1;
            ::usleep(50000); // 50ms
        }
        ::freeaddrinfo(res);
        if (fd < 0) {
            std::fprintf(stderr, "[metalpuffer-dist] FATAL: rank %u failed to connect to %s:%u\n",
                         rank, master_host.c_str(), master_port);
            return false;
        }
        tune_socket(fd);
        master_fd_ = fd;

        DistHello h{};
        h.magic         = DIST_MAGIC_HELLO;
        h.rank          = rank;
        h.world         = world;
        h.mode          = is_pbt ? 1u : 0u;
        h.num_pols      = num_pols;
        h.weight_floats = w_floats_pol;
        h.obs_dim       = obs_dim;
        h.c_obs_dim     = c_obs_dim;
        h.has_obs_rms   = has_obs_rms ? 1u : 0u;
        return send_all(master_fd_, &h, sizeof(h));
    }

    void pack_weights_from_nets(const PufferNet* nets, std::vector<float>& dst) const {
        for (uint32_t p = 0; p < num_pols; ++p) {
            std::memcpy(dst.data() + static_cast<size_t>(p) * w_floats_pol,
                        nets[p].weights_arena.buf.contents,
                        static_cast<size_t>(w_floats_pol) * sizeof(float));
        }
    }

    void unpack_weights_to_nets(const std::vector<float>& src, PufferNet* nets, const MetalCtx& mctx) const {
        for (uint32_t p = 0; p < num_pols; ++p) {
            std::memcpy(nets[p].weights_arena.buf.contents,
                        src.data() + static_cast<size_t>(p) * w_floats_pol,
                        static_cast<size_t>(w_floats_pol) * sizeof(float));
            if (nets[p].use_fp16) nets[p].sync_weights_to_fp16(mctx);
        }
    }

    void pack_rms_from_nets(const PufferNet* nets, std::vector<float>& dst) const {
        size_t off = 0;
        for (uint32_t p = 0; p < num_pols; ++p) {
            std::memcpy(dst.data() + off, nets[p].rms_count.host_ptr, obs_dim * sizeof(float)); off += obs_dim;
            std::memcpy(dst.data() + off, nets[p].rms_mean.host_ptr,  obs_dim * sizeof(float)); off += obs_dim;
            std::memcpy(dst.data() + off, nets[p].rms_m2.host_ptr,    obs_dim * sizeof(float)); off += obs_dim;
            if (c_obs_dim > 0u) {
                std::memcpy(dst.data() + off, nets[p].c_rms_count.host_ptr, c_obs_dim * sizeof(float)); off += c_obs_dim;
                std::memcpy(dst.data() + off, nets[p].c_rms_mean.host_ptr,  c_obs_dim * sizeof(float)); off += c_obs_dim;
                std::memcpy(dst.data() + off, nets[p].c_rms_m2.host_ptr,    c_obs_dim * sizeof(float)); off += c_obs_dim;
            }
        }
    }

    void unpack_rms_to_nets(const std::vector<float>& src, PufferNet* nets) const {
        size_t off = 0;
        for (uint32_t p = 0; p < num_pols; ++p) {
            std::memcpy(nets[p].rms_count.host_ptr, src.data() + off, obs_dim * sizeof(float)); off += obs_dim;
            std::memcpy(nets[p].rms_mean.host_ptr,  src.data() + off, obs_dim * sizeof(float)); off += obs_dim;
            std::memcpy(nets[p].rms_m2.host_ptr,    src.data() + off, obs_dim * sizeof(float)); off += obs_dim;
            for (uint32_t d = 0; d < obs_dim; ++d) {
                double n = std::max(1.0, static_cast<double>(nets[p].rms_count.host_ptr[d]));
                double var = std::max(static_cast<double>(nets[p].rms_m2.host_ptr[d]) / n, 1e-4);
                nets[p].rms_inv_std.host_ptr[d] = static_cast<float>(1.0 / std::sqrt(var + 1e-8));
            }
            if (c_obs_dim > 0u) {
                std::memcpy(nets[p].c_rms_count.host_ptr, src.data() + off, c_obs_dim * sizeof(float)); off += c_obs_dim;
                std::memcpy(nets[p].c_rms_mean.host_ptr,  src.data() + off, c_obs_dim * sizeof(float)); off += c_obs_dim;
                std::memcpy(nets[p].c_rms_m2.host_ptr,    src.data() + off, c_obs_dim * sizeof(float)); off += c_obs_dim;
                for (uint32_t d = 0; d < c_obs_dim; ++d) {
                    double n = std::max(1.0, static_cast<double>(nets[p].c_rms_count.host_ptr[d]));
                    double var = std::max(static_cast<double>(nets[p].c_rms_m2.host_ptr[d]) / n, 1e-4);
                    nets[p].c_rms_inv_std.host_ptr[d] = static_cast<float>(1.0 / std::sqrt(var + 1e-8));
                }
            }
        }
    }

    // Exact Reverse-Chan Delta Extraction + Forward-Chan Parallel Welford Merge
    static void merge_welford_block(
        const float* cur_c, const float* cur_m, const float* cur_m2,
        const float* pre_c, const float* pre_m, const float* pre_m2,
        double* acc_c, double* acc_m, double* acc_m2,
        uint32_t D
    ) {
        for (uint32_t d = 0; d < D; ++d) {
            double n0 = static_cast<double>(pre_c[d]);
            double nr = static_cast<double>(cur_c[d]);
            double dn = nr - n0;
            if (dn <= 0.5) continue;

            double mu0 = static_cast<double>(pre_m[d]);
            double mur = static_cast<double>(cur_m[d]);
            double m20 = static_cast<double>(pre_m2[d]);
            double m2r = static_cast<double>(cur_m2[d]);

            double dmu, dm2;
            if (n0 <= 0.5) {
                dmu = mur;
                dm2 = m2r;
            } else {
                dmu = (nr * mur - n0 * mu0) / dn;
                double delta0 = dmu - mu0;
                dm2 = std::max(0.0, m2r - m20 - delta0 * delta0 * (n0 * dn / nr));
            }

            double na = acc_c[d];
            if (na <= 0.5) {
                acc_c[d]  = dn;
                acc_m[d]  = dmu;
                acc_m2[d] = dm2;
            } else {
                double ntot = na + dn;
                double delta = dmu - acc_m[d];
                acc_m[d]  += delta * (dn / ntot);
                acc_m2[d] += dm2 + delta * delta * (na * dn / ntot);
                acc_c[d]   = ntot;
            }
        }
    }

    void merge_rms_delta_into_acc(const std::vector<float>& cur, const std::vector<float>& prev, std::vector<double>& acc) const {
        size_t off = 0;
        for (uint32_t p = 0; p < num_pols; ++p) {
            merge_welford_block(cur.data() + off, cur.data() + off + obs_dim, cur.data() + off + 2u * obs_dim,
                                prev.data() + off, prev.data() + off + obs_dim, prev.data() + off + 2u * obs_dim,
                                acc.data() + off, acc.data() + off + obs_dim, acc.data() + off + 2u * obs_dim,
                                obs_dim);
            off += 3u * obs_dim;
            if (c_obs_dim > 0u) {
                merge_welford_block(cur.data() + off, cur.data() + off + c_obs_dim, cur.data() + off + 2u * c_obs_dim,
                                    prev.data() + off, prev.data() + off + c_obs_dim, prev.data() + off + 2u * c_obs_dim,
                                    acc.data() + off, acc.data() + off + c_obs_dim, acc.data() + off + 2u * c_obs_dim,
                                    c_obs_dim);
                off += 3u * c_obs_dim;
            }
        }
    }

    void process_pbt_request_locked(
        const DistPbtReq& req,
        const std::vector<float>& w_in,
        const std::vector<float>& rms_in,
        DistPbtReply& rep,
        std::vector<float>& w_out,
        std::vector<float>& rms_out
    ) {
        std::lock_guard<std::mutex> lk(pbt_mu_);
        const uint32_t r = req.rank;
        PbtSlot& s = pbt_slots_[r];
        s.reported  = true;
        s.reports++;
        s.iter      = req.iter;
        s.score     = req.score;
        s.local_sps = req.local_sps;
        s.lr        = req.lr;
        s.ent_coef  = req.ent_coef;
        s.clip_coef = req.clip_coef;
        std::memcpy(s.weights.data(), w_in.data(), total_w_floats * sizeof(float));
        if (has_obs_rms) std::memcpy(s.rms.data(), rms_in.data(), rms_floats * sizeof(float));

        uint32_t active = 0u, better_count = 0u, best_rank = r;
        float best_score = -1e30f;
        double sum_sps = 0.0;
        for (uint32_t i = 0; i < world; ++i) {
            if (!pbt_slots_[i].reported) continue;
            active++;
            sum_sps += static_cast<double>(pbt_slots_[i].local_sps);
            if (pbt_slots_[i].score > best_score) {
                best_score = pbt_slots_[i].score;
                best_rank  = i;
            }
            if (pbt_slots_[i].score > s.score + 1e-4f) better_count++;
        }

        rep = DistPbtReply{};
        rep.magic         = DIST_MAGIC_PBT;
        rep.exploit       = 0u;
        rep.donor_rank    = best_rank;
        rep.flags         = has_obs_rms ? 1u : 0u;
        rep.cluster_sps   = static_cast<float>(sum_sps);
        rep.best_score    = best_score;
        rep.new_lr        = s.lr;
        rep.new_ent_coef  = s.ent_coef;
        rep.new_clip_coef = s.clip_coef;

        // Bottom-quartile (or lagging rank when W=2) exploits top rank + explores mutated hyperparams!
        const uint32_t bottom_thresh = (active <= 2u) ? 1u : ((active * 3u) / 4u);
        if (active >= 2u && s.reports >= 2u && best_rank != r && better_count >= bottom_thresh) {
            const PbtSlot& donor = pbt_slots_[best_rank];
            auto perturb = [&](float v, float lo, float hi) {
                float mult = (pcg32_uniform(&pbt_rng_) < 0.5f) ? 0.8f : 1.25f;
                return std::clamp(v * mult, lo, hi);
            };
            rep.exploit       = 1u;
            rep.donor_rank    = best_rank;
            rep.new_lr        = perturb(donor.lr,        1e-5f, 3e-2f);
            rep.new_ent_coef  = perturb(donor.ent_coef,  1e-4f, 0.20f);
            rep.new_clip_coef = perturb(donor.clip_coef, 0.05f, 0.40f);
            std::memcpy(w_out.data(), donor.weights.data(), total_w_floats * sizeof(float));
            if (has_obs_rms) std::memcpy(rms_out.data(), donor.rms.data(), rms_floats * sizeof(float));
        }
    }

    void pbt_coordinator_loop() {
        std::vector<pollfd> pfds;
        std::vector<uint32_t> pfd_ranks;
        std::vector<float> rep_w(total_w_floats);
        std::vector<float> rep_rms(rms_floats);

        while (true) {
            pfds.clear();
            pfd_ranks.clear();
            for (uint32_t r = 1u; r < world; ++r) {
                if (worker_fds_[r] >= 0) {
                    pollfd p{};
                    p.fd     = worker_fds_[r];
                    p.events = POLLIN;
                    pfds.push_back(p);
                    pfd_ranks.push_back(r);
                }
            }
            if (pfds.empty() && pbt_stop_.load()) break;
            if (pfds.empty()) {
                ::usleep(20000);
                continue;
            }

            int ret = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 50);
            if (ret < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (ret == 0) {
                if (pbt_stop_.load()) break;
                continue;
            }

            for (size_t i = 0; i < pfds.size(); ++i) {
                if (!(pfds[i].revents & (POLLIN | POLLHUP | POLLERR))) continue;
                uint32_t r = pfd_ranks[i];
                int fd = worker_fds_[r];
                DistPbtReq req{};
                if (!recv_all(fd, &req, sizeof(req)) || req.magic == DIST_MAGIC_BYE) {
                    ::close(fd);
                    worker_fds_[r] = -1;
                    continue;
                }
                if (req.magic != DIST_MAGIC_PBT || req.rank != r) {
                    ::close(fd);
                    worker_fds_[r] = -1;
                    continue;
                }
                if (!recv_all(fd, pbt_tmp_w_.data(), total_w_floats * sizeof(float)) ||
                    (has_obs_rms && !recv_all(fd, pbt_tmp_rms_.data(), rms_floats * sizeof(float)))) {
                    ::close(fd);
                    worker_fds_[r] = -1;
                    continue;
                }
                DistPbtReply rep{};
                process_pbt_request_locked(req, pbt_tmp_w_, pbt_tmp_rms_, rep, rep_w, rep_rms);
                if (!send_all(fd, &rep, sizeof(rep)) ||
                    (rep.exploit != 0u &&
                     (!send_all(fd, rep_w.data(), total_w_floats * sizeof(float)) ||
                      (has_obs_rms && !send_all(fd, rep_rms.data(), rms_floats * sizeof(float)))))) {
                    ::close(fd);
                    worker_fds_[r] = -1;
                }
            }
        }
    }
};

} // namespace mp
