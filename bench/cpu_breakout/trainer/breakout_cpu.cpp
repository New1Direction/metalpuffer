// PufferLib's Breakout trained on the M4's CPU alone, with the short recipe of the direct study.
//
// The games run on upstream's own compiled code, the same object the scorer links. That code keeps its games in global
// variables, so there is one process a core. The learner uses the CPU's matrix unit. Starting weights, losses, Muon,
// AdamW and schedule follow the Metal trainer.
//
// The game reports all 118 observations at every step. The network reads the first kIn of them. The exported network and
// the checkpoint keep their usual size and hold zeros for the rest.
#include "recipe.hpp"

#include <mach/mach_time.h>
#include <pthread/qos.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <csignal>
#include <memory>
extern "C" {
#include "breakout_ref.h"
}

using namespace learner;
namespace {
constexpr int kBlocks = kChunks * kUpdates; // 64 blocks of 8 games
constexpr int kSeen = recipe::kObservations;
static_assert(kIn <= 10, "this player does not follow the bricks, which come after the first 10 observations");

double now_ms() {
    static const double scale = [] {
        mach_timebase_info_data_t t;
        mach_timebase_info(&t);
        return double(t.numer) / t.denom / 1e6;
    }();
    return mach_absolute_time() * scale;
}
[[noreturn]] void fail(const char *what) {
    std::fprintf(stderr, "breakout_cpu: %s\n", what);
    std::_Exit(1);
}

// ---------------------------------------------------------------- random numbers
struct Pcg32 { // as the Metal trainer, so a seed gives the same starting weights
    uint64_t state = 0, inc;
    Pcg32(uint64_t start, uint64_t sequence) : inc(sequence << 1 | 1) { next(), state += start, next(); }
    uint32_t next() {
        const uint64_t old = state;
        state = old * 6364136223846793005ull + inc;
        const uint32_t x = uint32_t((old >> 18 ^ old) >> 27), r = uint32_t(old >> 59);
        return x >> r | x << ((32 - r) & 31);
    }
    float uniform() { return float(next() >> 8) * (1.f / 16777216); }
    double normal() {
        const double a = std::max(double(uniform()), 1e-12), b = uniform();
        return std::sqrt(-2 * std::log(a)) * std::cos(2 * M_PI * b);
    }
};
inline uint64_t mix(uint64_t z) {
    z += 0x9e3779b97f4a7c15ull, z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull, z = (z ^ z >> 27) * 0x94d049bb133111ebull;
    return z ^ z >> 31;
}

// ---------------------------------------------------------------- shared memory
struct Block {
    float x[kSteps][kEnvs][kStride], logp[kSteps][kEnvs], value[kSteps][kEnvs], reward[kSteps][kEnvs], done[kSteps][kEnvs];
    int32_t action[kSteps][kEnvs];
    int finished; // games that ended in this rollout, for the log
    float points[kRows], length[kRows];
};
struct Games {
    BrefState state[kEnvs];
    float obs[kEnvs][kStride], points[kEnvs], length[kEnvs];
};
struct Part { // one block's gradient. They are added in a fixed order, so a seed always gives the same weights
    Net grad;
    Stats stats;
};
enum Phase { kReset, kPlay, kLearn };
struct Shared {
    alignas(128) std::atomic<int> go;
    alignas(128) std::atomic<int> next;
    alignas(128) std::atomic<int> done;
    alignas(128) int phase, first, count, rollout;
    Net net;
    Part part[kChunks];
    Games games[kBlocks];
    Block block[kBlocks];
};

void start_weights(Net &n, uint64_t seed) {
    Pcg32 rng(seed * 6364136223846793005ull + 1442695040888963407ull, 1234567ull);
    auto rows = [&](int count, int length, double gain, auto put) { // orthonormal rows, count <= length
        std::vector<double> a(size_t(count) * length);
        for (auto &v : a) v = rng.normal();
        for (int i = 0; i < count; ++i) {
            double *r = &a[size_t(i) * length], norm = 0;
            for (int j = 0; j < i; ++j) {
                const double *q = &a[size_t(j) * length];
                double dot = 0;
                for (int k = 0; k < length; ++k) dot += r[k] * q[k];
                for (int k = 0; k < length; ++k) r[k] -= dot * q[k];
            }
            for (int k = 0; k < length; ++k) norm += r[k] * r[k];
            norm = std::max(std::sqrt(norm), 1e-12);
            for (int k = 0; k < length; ++k) r[k] /= norm, put(i, k, float(r[k] * gain));
        }
    };
    std::memset(&n, 0, sizeof(n));
    rows(kHid, kSeen, std::sqrt(2.), [&](int out, int in, float v) { if (in < kIn) n.we[in * kHid + out] = v * start_scale(in); });
    Optimizer::mix_pair(n);
    rows(kHid, kHid, std::sqrt(2.), [&](int out, int in, float v) { n.wb[in * kHid + out] = v; });
    rows(kAct, kHid, .01, [&](int out, int in, float v) { n.wh[in * kOut + out] = v; });
    rows(1, kHid, 1., [&](int, int in, float v) { n.wh[in * kOut + kAct] = v; });
}

// ---------------------------------------------------------------- playing
void read_observations(float (*obs)[kStride]) { // upstream keeps them as bf16
    const uint16_t *bits = bref_obs_bits();
    for (int e = 0; e < kEnvs; ++e, bits += kSeen) {
        int i = 0;
        for (; i + 8 <= kIn; i += 8) {
            const uint16x8_t b = vld1q_u16(bits + i);
            vst1q_f32(obs[e] + i, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(b), 16)));
            vst1q_f32(obs[e] + i + 4, vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(b), 16)));
        }
        for (; i < kIn; ++i) {
            const uint32_t b = uint32_t(bits[i]) << 16;
            std::memcpy(obs[e] + i, &b, 4);
        }
    }
}
struct Player {
    BrefState fresh;
    static void outputs(const Net &n, const float *x, float *y) {
        constexpr int kV = kHid / 4;
        float32x4_t h[kV], g[kV], o = vld1q_f32(n.bh);
        float t[kHid];
        for (int j = 0; j < kV; ++j) h[j] = vld1q_f32(n.be + 4 * j), g[j] = vld1q_f32(n.bb + 4 * j);
        for (int i = 0; i < kIn; ++i)
            for (int j = 0; j < kV; ++j) h[j] = vfmaq_n_f32(h[j], vld1q_f32(n.we + i * kHid + 4 * j), x[i]);
        for (int j = 0; j < kV; ++j) vst1q_f32(t + 4 * j, silu4(h[j]));
        for (int i = 0; i < kHid; ++i)
            for (int j = 0; j < kV; ++j) g[j] = vfmaq_n_f32(g[j], vld1q_f32(n.wb + i * kHid + 4 * j), t[i]);
        for (int j = 0; j < kV; ++j) vst1q_f32(t + 4 * j, silu4(g[j]));
        for (int i = 0; i < kHid; ++i) o = vfmaq_n_f32(o, vld1q_f32(n.wh + i * kOut), t[i]);
        vst1q_f32(y, o);
    }
    void reset(Shared &s, int b, uint64_t seed) {
        for (int e = 0; e < kEnvs; ++e) {
            BrefState start = fresh;
            const uint32_t r = uint32_t(mix(mix(seed ^ 0x7ea17ea17ea17ea1ull) ^ uint64_t(b * kEnvs + e)));
            start.rng = r ? r : 1;
            bref_set_state(e, &start);
        }
        bref_reset_all();
        for (int e = 0; e < kEnvs; ++e) bref_get_state(e, &s.games[b].state[e]);
        read_observations(s.games[b].obs);
    }
    // Draws one action a game from the policy's probabilities.
    static void act(const float *y, const float *u, Block &out, int t, float *move) {
        for (int e = 0; e < kEnvs; e += 4) {
            const float32x4x4_t v = vld4q_f32(y + e * kOut);
            const float32x4_t top = vmaxq_f32(v.val[0], vmaxq_f32(v.val[1], v.val[2]));
            const float32x4_t p0 = exp4(vsubq_f32(v.val[0], top)), p1 = exp4(vsubq_f32(v.val[1], top)), p2 = exp4(vsubq_f32(v.val[2], top));
            const float32x4_t two = vaddq_f32(p0, p1), total = vaddq_f32(two, p2), at = vmulq_f32(vld1q_f32(u + e), total);
            const uint32x4_t past0 = vcgeq_f32(at, p0), past1 = vcgeq_f32(at, two);
            const float32x4_t picked = vbslq_f32(past1, v.val[2], vbslq_f32(past0, v.val[1], v.val[0]));
            const int32x4_t action = vnegq_s32(vreinterpretq_s32_u32(vaddq_u32(past0, vandq_u32(past0, past1))));
            vst1q_s32(out.action[t] + e, action), vst1q_f32(move + e, vcvtq_f32_s32(action));
            vst1q_f32(out.logp[t] + e, vsubq_f32(vsubq_f32(picked, top), log4(total))), vst1q_f32(out.value[t] + e, v.val[kAct]);
        }
    }
    void play(Shared &s, int b, uint64_t seed) {
        const Net &n = s.net;
        Games &g = s.games[b];
        Block &out = s.block[b];
        out.finished = 0;
        for (int e = 0; e < kEnvs; ++e) bref_set_state(e, &g.state[e]);
        const uint64_t key = mix(mix(seed ^ 0xac710ac710ac7107ull) ^ uint64_t(b));
        for (int t = 0; t < kSteps; ++t) {
            float y[kEnvs * kOut], u[kEnvs], move[kEnvs];
            std::memcpy(out.x[t], g.obs, sizeof(g.obs));
            for (int e = 0; e < kEnvs; ++e) outputs(n, g.obs[e], y + e * kOut);
            for (int e = 0; e < kEnvs; ++e) u[e] = float(mix(key ^ uint64_t((s.rollout * kSteps + t) * kEnvs + e)) >> 40) * 0x1p-24f;
            act(y, u, out, t, move);
            bref_step_all(move);
            std::memcpy(out.reward[t], bref_rewards(), sizeof(out.reward[t]));
            read_observations(g.obs);
            const float *over = bref_terminals();
            for (int e = 0; e < kEnvs; ++e) {
                const bool ended = over[e] > .5f;
                out.done[t][e] = ended, g.points[e] += out.reward[t][e], g.length[e] += 1;
                if (ended) out.points[out.finished] = g.points[e], out.length[out.finished++] = g.length[e], g.points[e] = g.length[e] = 0;
            }
        }
        for (int e = 0; e < kEnvs; ++e) bref_get_state(e, &g.state[e]);
    }
};

// ---------------------------------------------------------------- one process a core
struct Worker {
    Shared &s;
    uint64_t seed;
    std::unique_ptr<Scratch> scratch = std::make_unique<Scratch>();
    Player player;
    Worker(Shared &shared, uint64_t seed_, const std::string &game) : s(shared), seed(seed_) {
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
        if (bref_create(kEnvs, (game + "/default.ini").c_str(), (game + "/breakout.ini").c_str())) fail("cannot start the reference game");
        BrefConfig c;
        bref_get_config(&c);
        if (c.num_bricks != 108 || c.frameskip != 3) fail("unexpected game settings");
        bref_get_state(0, &player.fresh);
    }
    void share() {
        for (int c; (c = s.next.fetch_add(1, std::memory_order_relaxed)) < s.count;) {
            const int b = s.first + c;
            if (s.phase == kReset) player.reset(s, b, seed);
            else if (s.phase == kPlay) player.play(s, b, seed);
            else {
                const Block &k = s.block[b];
                std::memset(&s.part[c], 0, sizeof(Part));
                gradient({k.x[0][0], k.logp[0], k.value[0], k.reward[0], k.done[0], k.action[0]}, s.net, *scratch, s.part[c].grad, s.part[c].stats);
            }
        }
        s.done.fetch_add(1, std::memory_order_release);
    }
    void follow(pid_t parent) {
        constexpr unsigned kLookUp = 0xfffff; // now and then, stop if the parent is gone
        for (int seen = 0, g;;) {
            for (unsigned spins = 1; (g = s.go.load(std::memory_order_acquire)) == seen; ++spins) {
                __builtin_arm_yield();
                if (!(spins & kLookUp) && getppid() != parent) std::_Exit(1);
            }
            if (g < 0) return;
            seen = g, share();
        }
    }
};
volatile std::sig_atomic_t finishing = 0;
void child_ended(int) { // no worker may stop before the training is over
    if (finishing) return;
    constexpr char what[] = "breakout_cpu: a worker stopped early\n";
    (void)!write(STDERR_FILENO, what, sizeof(what) - 1);
    std::_Exit(1);
}

// ---------------------------------------------------------------- what a run leaves behind
class Results { // averages of the last 512 finished games, as the Metal trainer's log
  public:
    void add(float points, float length) {
        if (count == kWindow) sum_points -= ring_points[head], sum_length -= ring_length[head];
        else ++count;
        ring_points[head] = points, ring_length[head] = length, sum_points += points, sum_length += length;
        head = (head + 1) % kWindow;
    }
    double points() const { return count ? sum_points / count : 0; }
    double length() const { return count ? sum_length / count : 0; }

  private:
    static constexpr int kWindow = 512;
    std::array<float, kWindow> ring_points{}, ring_length{};
    int count = 0, head = 0;
    double sum_points = 0, sum_length = 0;
};
struct Row { // one rollout. Loss numbers are means over its four updates
    double rollout_ms, train_ms, elapsed_ms, policy, value, entropy, kl, clipped, norm, rate;
};
void write_row(std::FILE *log, int iteration, const Row &r, const Results &games) {
    const double steps = double(iteration) * recipe::kBatch, speed = steps / (r.elapsed_ms / 1e3);
    std::fprintf(log,
                 "{\"iter\":%d,\"steps\":%.0f,\"elapsed_s\":%.4f,\"sps\":%.1f,\"trained_sps\":%.1f,\"rollout_ms\":%.3f,\"gae_ms\":0.000,"
                 "\"train_ms\":%.3f,\"sync_ms\":0.000,\"ep_return\":%.5f,\"ep_len\":%.2f,\"pg_loss\":%.5f,\"vf_loss\":%.5f,"
                 "\"entropy\":%.5f,\"kl\":%.6f,\"clipfrac\":%.4f,\"grad_norm\":%.4f,\"lr\":%.6g}\n",
                 iteration, steps, r.elapsed_ms / 1e3, speed, speed, r.rollout_ms, r.train_ms, games.points(), games.length(), r.policy,
                 r.value, r.entropy, r.kl, r.clipped, r.norm, r.rate);
}
std::vector<float> turned(const float *w, int in, int from, int to, int out, int width) { // [output][input], padded with zeros
    std::vector<float> v(size_t(to - from) * width);
    for (int o = from; o < to; ++o)
        for (int i = 0; i < in; ++i) v[size_t(o - from) * width + i] = w[i * out + o];
    return v;
}
void write_file(const std::string &name, const void *header, size_t header_size, const std::vector<float> &body) {
    for (const float weight : body)
        if (!std::isfinite(weight)) fail("the weights are not finite. NaNs=YES");
    std::FILE *f = std::fopen(name.c_str(), "wb");
    if (!f) fail("cannot create an output file");
    if (std::fwrite(header, 1, header_size, f) != header_size || std::fwrite(body.data(), 4, body.size(), f) != body.size() || std::fclose(f))
        fail("cannot write an output file");
}
void write_checkpoint(const Net &n, const std::string &name) { // the Metal trainer's version 9 file, which it can load
    constexpr int kPadded = 120, kAlign = 64;
    std::vector<float> body;
    auto put = [&](const std::vector<float> &v) { body.insert(body.end(), v.begin(), v.end()), body.resize((body.size() + kAlign - 1) / kAlign * kAlign); };
    put(turned(n.we, kIn, 0, kHid, kHid, kPadded)), put({n.be, n.be + kHid});
    put(turned(n.wb, kHid, 0, kHid, kHid, kHid)), put({n.bb, n.bb + kHid});
    put(turned(n.wh, kHid, 0, kAct, kOut, kHid)), put({n.bh, n.bh + kAct});
    put(std::vector<float>(kAct)); // the spread of a continuous action, unused here
    put(turned(n.wh, kHid, kAct, kOut, kOut, kHid)), put({n.bh[kAct]});
    struct {
        uint32_t words[32];
        uint64_t bytes;
    } header{{0x4D505546u, 9, kSeen, kPadded, 0, kHid, 1, 1, 0, 1, kAct}, body.size() * 4};
    header.words[18] = kAct;
    static_assert(sizeof(header) == 136);
    write_file(name, &header, sizeof(header), body);
}
void write_network(const Net &n, const std::string &name) {
    uint32_t header[32] = {0x3157504Du, 5, kSeen, kHid, 1, 0, 1, kAct};
    header[15] = kAct;           // branch sizes take words 7 to 14
    header[23] = header[24] = 1; // unused strides, as the Metal trainer writes them
    header[25] = 1;              // a feed-forward network
    std::vector<float> body;
    auto put = [&](const std::vector<float> &v) { body.insert(body.end(), v.begin(), v.end()); };
    put(turned(n.we, kIn, 0, kHid, kHid, kSeen)), put({n.be, n.be + kHid});
    put(turned(n.wb, kHid, 0, kHid, kHid, kHid)), put({n.bb, n.bb + kHid});
    put(turned(n.wh, kHid, 0, kAct, kOut, kHid)), put({n.bh, n.bh + kAct});
    put(turned(n.wh, kHid, kAct, kOut, kOut, kHid)), put({n.bh[kAct]});
    write_file(name, header, sizeof(header), body);
}

// ---------------------------------------------------------------- the run
class Trainer {
  public:
    Trainer(const recipe::Options &options, Shared &shared) : o(options), s(shared) {
        const pid_t parent = getpid();
        struct sigaction ended {};
        ended.sa_handler = child_ended, ended.sa_flags = SA_NOCLDSTOP | SA_RESTART; // a paused worker has not ended
        if (sigaction(SIGCHLD, &ended, nullptr)) fail("cannot watch the workers");
        for (int id = 1; id < o.workers; ++id) {
            const pid_t pid = fork();
            if (pid < 0) fail("cannot start a worker");
            if (!pid) {
                std::signal(SIGCHLD, SIG_DFL);
                Worker(s, o.seed, o.game).follow(parent);
                std::_Exit(0);
            }
            children.push_back(pid);
        }
        me = std::make_unique<Worker>(s, o.seed, o.game);
        start_weights(s.net, o.seed);
        together(kReset, 0, kBlocks);
    }
    void train(std::FILE *log) {
        const double start = now_ms();
        for (int it = 0; it < o.rollouts; ++it) {
            s.rollout = it;
            const double t0 = now_ms();
            together(kPlay, 0, kBlocks);
            const double t1 = now_ms();
            for (const Block &b : s.block)
                for (int i = 0; i < b.finished; ++i) games.add(b.points[i], b.length[i]);
            Row r = learn(.5f * (1 + float(std::cos(M_PI * it / o.rollouts))));
            const double t2 = now_ms();
            r.rollout_ms = t1 - t0, r.train_ms = t2 - t1, r.elapsed_ms = t2 - start;
            for (const double v : {r.policy, r.value, r.norm})
                if (!std::isfinite(v)) fail("the training numbers are not finite. NaNs=YES");
            write_row(log, it + 1, r, games);
            last = r;
        }
    }
    void finish() {
        finishing = 1;
        s.go.store(-1, std::memory_order_release);
        write_checkpoint(s.net, o.checkpoint), write_network(s.net, o.network);
        for (const pid_t pid : children) {
            int result;
            if (waitpid(pid, &result, 0) != pid || !WIFEXITED(result) || WEXITSTATUS(result)) fail("a worker ended badly");
        }
        const double steps = double(o.rollouts) * recipe::kBatch;
        std::printf("[breakout_cpu] Finished puffer_breakout (cpu-mlp-fp32): steps=%.0f | time=%.4fs | Total SPS=%.0f | inputs=%d of %d | workers=%d | "
                    "final_ep_return=%.3f | ep_len=%.1f | approx_kl=%.5f | NaNs=NO\n",
                    steps, last.elapsed_ms / 1e3, steps / (last.elapsed_ms / 1e3), kIn, kSeen, o.workers, games.points(), games.length(), last.kl);
    }

  private:
    const recipe::Options &o;
    Shared &s;
    std::vector<pid_t> children;
    std::unique_ptr<Worker> me;
    std::unique_ptr<Optimizer> optimizer = std::make_unique<Optimizer>();
    Results games;
    Row last{};
    int turn = 0;

    void together(Phase phase, int first, int count) {
        s.phase = phase, s.first = first, s.count = count;
        s.next.store(0, std::memory_order_relaxed), s.done.store(0, std::memory_order_relaxed);
        s.go.store(++turn, std::memory_order_release);
        me->share();
        while (s.done.load(std::memory_order_acquire) != o.workers) __builtin_arm_yield();
    }
    Row learn(float schedule) {
        constexpr int kSamples = kChunks * kRows;
        Row r{};
        r.rate = kAdamRate * schedule;
        for (int u = 0; u < kUpdates; ++u) {
            together(kLearn, u * kChunks, kChunks);
            Net &sum = s.part[0].grad;
            for (int i = 1; i < kChunks; ++i) vDSP_vadd(sum.we, 1, s.part[i].grad.we, 1, sum.we, 1, kParams);
            for (const Part &p : s.part)
                r.policy += p.stats.policy, r.value += p.stats.value, r.entropy += p.stats.entropy, r.kl += p.stats.kl, r.clipped += p.stats.clipped;
            r.norm += optimizer->step(s.net, sum, kSamples, schedule);
        }
        for (double *v : {&r.policy, &r.value, &r.entropy, &r.kl, &r.clipped}) *v /= double(kUpdates) * kSamples;
        r.norm /= kUpdates;
        return r;
    }
};
} // namespace

int main(int argc, char **argv) {
    const recipe::Options o = recipe::parse(argc, argv);
    std::FILE *log = std::fopen(o.log.c_str(), "w");
    if (!log) fail("cannot create the training log");
    void *memory = mmap(nullptr, sizeof(Shared), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANON, -1, 0);
    if (memory == MAP_FAILED) fail("no shared memory");
    Trainer trainer(o, *static_cast<Shared *>(memory));
    trainer.train(log);
    if (std::fclose(log)) fail("cannot write the training log");
    trainer.finish();
    std::fflush(stdout);
    std::_Exit(0);
}
