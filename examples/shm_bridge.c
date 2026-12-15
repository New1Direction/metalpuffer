// Zero-Copy POSIX Shared-Memory (shm) External Simulator Bridge for metalpuffer (--env-lib, ABI v3)
//
// Connects ANY external simulator process (Python/Gymnasium/MuJoCo/Rust/Go/Godot/Unity/C++)
// to metalpuffer's Apple Silicon Metal RL trainer over:
//   - Data plane:    Zero-copy POSIX shared memory (`shm_open` + `mmap`) for all tensors
//   - Control plane: 1-byte POSIX named pipe doorbells (`/tmp/mp_<name>.req` & `.ack`)
// ZERO serialization, ZERO JSON/HTTP overhead, ZERO third-party dependencies!
//
// Build:
//   make examples   # compiles examples/shm_bridge.dylib
//
// Run:
//   python3 runtime/mp_shm_client.py --name mp_shm --num-envs 64 &
//   MP_SHM_NAME=mp_shm ./metalpuffer --env-lib examples/shm_bridge.dylib \
//       --arch mlp --layers 1 --hidden 64 --num-envs 64 --bptt 16 --total-steps 250000 --no-tui

#include "envs/plugin_abi.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MP_SHM_MAGIC        0x4D505348u // "MPSH"
#define MP_SHM_VERSION      1u
#define MP_SHM_MAX_EP_BATCH 256u

#define MP_SHM_CMD_NONE     0u
#define MP_SHM_CMD_INIT     1u
#define MP_SHM_CMD_STEP     2u
#define MP_SHM_CMD_SHUTDOWN 3u

// Fixed-layout binary header at byte offset 0 of POSIX shared memory segment (408 bytes, 8B-aligned).
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t num_agents;
    uint32_t obs_dim;
    uint32_t critic_obs_dim;
    uint32_t action_type;
    uint32_t action_branches;
    uint32_t branch_sizes[MAX_ACT_BRANCHES]; // 8 x uint32_t
    uint32_t agents_per_env;
    uint32_t has_action_mask;
    uint32_t obs_c;
    uint32_t obs_h;
    uint32_t obs_w;
    uint32_t num_custom_metrics;
    uint32_t actor_out_dim;
    uint32_t pad0;
    uint32_t pad1;

    char     env_name[64];
    char     metric_names[MAX_CUSTOM_METRICS][32]; // 4 x 32 = 128B

    // Dynamic IPC command fields (byte offset 288)
    uint32_t cmd;
    uint32_t start_agent;
    uint32_t count;
    uint32_t step_seq;
    uint64_t seed;
    float    difficulty;
    uint32_t ep_completed;

    // Flat byte offsets into the shared memory segment
    uint64_t off_obs;
    uint64_t off_cobs;
    uint64_t off_actions;
    uint64_t off_rewards;
    uint64_t off_terminals;
    uint64_t off_truncations;
    uint64_t off_masks;
    uint64_t off_ep_returns;
    uint64_t off_ep_lengths;
    uint64_t off_ep_metrics;
    uint64_t total_bytes;
} MpShmHeader;

_Static_assert(sizeof(MpShmHeader) == 408u, "MpShmHeader layout must stay packed at 408 bytes");

typedef struct {
    int             shm_fd;
    int             req_fd;
    int             ack_fd;
    void*           base;
    size_t          mapped_size;
    MpShmHeader*    hdr;
    pthread_mutex_t mu;
    int             connected;
    char            shm_name[32];
    char            env_name_copy[64];
    char            metric_names_copy[MAX_CUSTOM_METRICS][32];
} ShmBridgeCtx;

static ShmBridgeCtx g_shm = {
    .shm_fd = -1, .req_fd = -1, .ack_fd = -1, .base = NULL, .mapped_size = 0, .hdr = NULL,
    .mu = PTHREAD_MUTEX_INITIALIZER, .connected = 0
};

static int shm_doorbell_roundtrip(void) {
    uint8_t tok = 1u;
    for (;;) {
        ssize_t w = write(g_shm.req_fd, &tok, 1);
        if (w == 1) break;
        if (w < 0 && errno == EINTR) continue;
        return -1;
    }
    for (;;) {
        ssize_t r = read(g_shm.ack_fd, &tok, 1);
        if (r == 1) return 0;
        if (r < 0 && errno == EINTR) continue;
        return -1;
    }
}

static int shm_bridge_connect(void) {
    if (g_shm.connected) return 0;
    const char* raw_name = getenv("MP_SHM_NAME");
    if (!raw_name || raw_name[0] == '\0') raw_name = "mp_shm";
    // Accept either "mp_shm" or "/mp_shm"
    const char* bare = (raw_name[0] == '/') ? (raw_name + 1) : raw_name;
    if (bare[0] == '\0' || strlen(bare) > 26 || strchr(bare, '/') != NULL) {
        fprintf(stderr, "[shm_bridge] FATAL: MP_SHM_NAME '%s' must be 1..26 chars without extra '/'\n", raw_name);
        return -1;
    }
    snprintf(g_shm.shm_name, sizeof(g_shm.shm_name), "/%s", bare);

    char req_path[128], ack_path[128];
    snprintf(req_path, sizeof(req_path), "/tmp/mp_%s.req", bare);
    snprintf(ack_path, sizeof(ack_path), "/tmp/mp_%s.ack", bare);

    // Retry briefly (up to 3 seconds) in case the external simulator is still initializing
    int fd = -1;
    for (int tries = 0; tries < 60; ++tries) {
        fd = shm_open(g_shm.shm_name, O_RDWR, 0600);
        if (fd >= 0) break;
        usleep(50000);
    }
    if (fd < 0) {
        fprintf(stderr, "[shm_bridge] FATAL: shm_open('%s') failed: %s\n"
                        "  Start your external simulator first, e.g.:\n"
                        "    python3 runtime/mp_shm_client.py --name %s --num-envs 64 &\n",
                g_shm.shm_name, strerror(errno), bare);
        return -1;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(MpShmHeader)) {
        fprintf(stderr, "[shm_bridge] FATAL: shared memory '%s' too small (%lld bytes)\n",
                g_shm.shm_name, (long long)st.st_size);
        close(fd);
        return -1;
    }

    void* base = mmap(NULL, (size_t)st.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (base == MAP_FAILED) {
        fprintf(stderr, "[shm_bridge] FATAL: mmap('%s') failed: %s\n", g_shm.shm_name, strerror(errno));
        close(fd);
        return -1;
    }

    MpShmHeader* hdr = (MpShmHeader*)base;
    if (hdr->magic != MP_SHM_MAGIC || hdr->version != MP_SHM_VERSION) {
        fprintf(stderr, "[shm_bridge] FATAL: header magic/version mismatch (got 0x%08x v%u, expected 0x%08x v%u)\n",
                hdr->magic, hdr->version, MP_SHM_MAGIC, MP_SHM_VERSION);
        munmap(base, (size_t)st.st_size);
        close(fd);
        return -1;
    }

    int req_fd = -1, ack_fd = -1;
    for (int tries = 0; tries < 60; ++tries) {
        if (req_fd < 0) req_fd = open(req_path, O_RDWR);
        if (ack_fd < 0) ack_fd = open(ack_path, O_RDWR);
        if (req_fd >= 0 && ack_fd >= 0) break;
        usleep(50000);
    }
    if (req_fd < 0 || ack_fd < 0) {
        fprintf(stderr, "[shm_bridge] FATAL: open doorbell FIFOs '%s'/'%s' failed: %s\n",
                req_path, ack_path, strerror(errno));
        if (req_fd >= 0) close(req_fd);
        if (ack_fd >= 0) close(ack_fd);
        munmap(base, (size_t)st.st_size);
        close(fd);
        return -1;
    }

    g_shm.shm_fd      = fd;
    g_shm.req_fd      = req_fd;
    g_shm.ack_fd      = ack_fd;
    g_shm.base        = base;
    g_shm.mapped_size = (size_t)st.st_size;
    g_shm.hdr         = hdr;
    g_shm.connected   = 1;

    memcpy(g_shm.env_name_copy, hdr->env_name, sizeof(g_shm.env_name_copy));
    g_shm.env_name_copy[sizeof(g_shm.env_name_copy) - 1] = '\0';
    for (uint32_t c = 0; c < MAX_CUSTOM_METRICS; ++c) {
        memcpy(g_shm.metric_names_copy[c], hdr->metric_names[c], sizeof(g_shm.metric_names_copy[c]));
        g_shm.metric_names_copy[c][sizeof(g_shm.metric_names_copy[c]) - 1] = '\0';
    }
    return 0;
}

MPPluginSpec mp_plugin_spec(void) {
    MPPluginSpec s;
    memset(&s, 0, sizeof(s));
    if (shm_bridge_connect() != 0) return s;

    const MpShmHeader* h = g_shm.hdr;
    s.abi_version           = MP_PLUGIN_ABI_VERSION;
    s.name                  = g_shm.env_name_copy[0] ? g_shm.env_name_copy : "shm_external";
    s.obs_dim               = h->obs_dim;
    s.critic_obs_dim        = h->critic_obs_dim;
    s.action_type           = h->action_type;
    s.action_branches       = h->action_branches;
    for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) s.branch_sizes[i] = h->branch_sizes[i];
    s.agents_per_env        = h->agents_per_env > 0u ? h->agents_per_env : 1u;
    s.state_bytes_per_agent = 16u;
    s.has_action_mask       = h->has_action_mask;
    s.obs_c                 = h->obs_c;
    s.obs_h                 = h->obs_h;
    s.obs_w                 = h->obs_w;
    s.num_custom_metrics    = h->num_custom_metrics <= MAX_CUSTOM_METRICS ? h->num_custom_metrics : MAX_CUSTOM_METRICS;
    for (uint32_t c = 0; c < s.num_custom_metrics; ++c) {
        s.metric_names[c] = g_shm.metric_names_copy[c];
    }
    return s;
}

void mp_plugin_init(void* states, float* obs0, float* critic_obs0, uint8_t* mask0,
                    uint32_t num_agents, uint64_t seed, float difficulty) {
    (void)states;
    if (!g_shm.connected && shm_bridge_connect() != 0) return;
    pthread_mutex_lock(&g_shm.mu);

    MpShmHeader* h = g_shm.hdr;
    uint32_t n = (num_agents <= h->num_agents) ? num_agents : h->num_agents;
    if (num_agents > h->num_agents) {
        fprintf(stderr, "[shm_bridge] WARNING: metalpuffer requested %u agents, shm capacity is %u (clamping!)\n",
                num_agents, h->num_agents);
    }

    h->cmd          = MP_SHM_CMD_INIT;
    h->start_agent  = 0u;
    h->count        = n;
    h->seed         = seed;
    h->difficulty   = difficulty;
    h->step_seq    += 1u;
    h->ep_completed = 0u;
    __sync_synchronize();

    shm_doorbell_roundtrip();
    __sync_synchronize();

    const uint8_t* base = (const uint8_t*)g_shm.base;
    if (obs0 && h->obs_dim > 0u) {
        memcpy(obs0, base + h->off_obs, (size_t)n * h->obs_dim * sizeof(float));
    }
    if (critic_obs0 && h->critic_obs_dim > 0u) {
        memcpy(critic_obs0, base + h->off_cobs, (size_t)n * h->critic_obs_dim * sizeof(float));
    }
    if (mask0 && h->has_action_mask && h->actor_out_dim > 0u) {
        memcpy(mask0, base + h->off_masks, (size_t)n * h->actor_out_dim);
    }

    pthread_mutex_unlock(&g_shm.mu);
}

void mp_plugin_step(const PufferEnv* env, uint32_t start_agent, uint32_t count) {
    if (!g_shm.connected || count == 0u) return;
    pthread_mutex_lock(&g_shm.mu);

    MpShmHeader* h = g_shm.hdr;
    if (start_agent >= h->num_agents) {
        pthread_mutex_unlock(&g_shm.mu);
        return;
    }
    uint32_t n = count;
    if (start_agent + n > h->num_agents) n = h->num_agents - start_agent;

    uint8_t* base = (uint8_t*)g_shm.base;
    uint32_t K_br = h->action_branches > 0u ? h->action_branches : 1u;

    if (mp_is_continuous(h->action_type)) {
        float* dst_a = (float*)(base + h->off_actions) + (size_t)start_agent * K_br;
        memcpy(dst_a, env->actions_f32 + (size_t)start_agent * K_br, (size_t)n * K_br * sizeof(float));
    } else {
        int32_t* dst_a = (int32_t*)(base + h->off_actions) + (size_t)start_agent * K_br;
        memcpy(dst_a, env->actions + (size_t)start_agent * K_br, (size_t)n * K_br * sizeof(int32_t));
    }

    h->cmd          = MP_SHM_CMD_STEP;
    h->start_agent  = start_agent;
    h->count        = n;
    h->difficulty   = env->difficulty;
    h->step_seq    += 1u;
    h->ep_completed = 0u;
    __sync_synchronize();

    shm_doorbell_roundtrip();
    __sync_synchronize();

    const float*   src_obs  = (const float*)(base + h->off_obs) + (size_t)start_agent * h->obs_dim;
    const float*   src_rew  = (const float*)(base + h->off_rewards) + start_agent;
    const uint8_t* src_term = (const uint8_t*)(base + h->off_terminals) + start_agent;
    const uint8_t* src_trun = (const uint8_t*)(base + h->off_truncations) + start_agent;

    memcpy(env->observations + (size_t)start_agent * h->obs_dim, src_obs, (size_t)n * h->obs_dim * sizeof(float));
    memcpy(env->rewards + start_agent, src_rew, (size_t)n * sizeof(float));
    memcpy(env->terminals + start_agent, src_term, (size_t)n);
    memcpy(env->truncations + start_agent, src_trun, (size_t)n);
    if (env->dones_f32) {
        for (uint32_t i = 0; i < n; ++i) {
            env->dones_f32[start_agent + i] = (src_term[i] || src_trun[i]) ? 1.0f : 0.0f;
        }
    }

    if (env->critic_obs && h->critic_obs_dim > 0u) {
        const float* src_cobs = (const float*)(base + h->off_cobs) + (size_t)start_agent * h->critic_obs_dim;
        memcpy(env->critic_obs + (size_t)start_agent * h->critic_obs_dim,
               src_cobs, (size_t)n * h->critic_obs_dim * sizeof(float));
    }
    if (env->action_masks && h->has_action_mask && h->actor_out_dim > 0u) {
        const uint8_t* src_m = (const uint8_t*)(base + h->off_masks) + (size_t)start_agent * h->actor_out_dim;
        memcpy(env->action_masks + (size_t)start_agent * h->actor_out_dim,
               src_m, (size_t)n * h->actor_out_dim);
    }

    uint32_t ne = h->ep_completed;
    if (ne > MP_SHM_MAX_EP_BATCH) ne = MP_SHM_MAX_EP_BATCH;
    if (ne > 0u && env->stats) {
        const float* ep_r = (const float*)(base + h->off_ep_returns);
        const float* ep_l = (const float*)(base + h->off_ep_lengths);
        const float* ep_m = (const float*)(base + h->off_ep_metrics);
        for (uint32_t e = 0; e < ne; ++e) {
            puffer_record_episode_m(env->stats, ep_r[e], ep_l[e],
                                    ep_m[e * 4u + 0u], ep_m[e * 4u + 1u],
                                    ep_m[e * 4u + 2u], ep_m[e * 4u + 3u]);
        }
    }

    pthread_mutex_unlock(&g_shm.mu);
}

void mp_plugin_close(void* states, uint32_t num_agents) {
    (void)states;
    (void)num_agents;
    pthread_mutex_lock(&g_shm.mu);
    if (g_shm.connected) {
        g_shm.hdr->cmd       = MP_SHM_CMD_SHUTDOWN;
        g_shm.hdr->step_seq += 1u;
        __sync_synchronize();
        shm_doorbell_roundtrip();

        if (g_shm.req_fd >= 0) close(g_shm.req_fd);
        if (g_shm.ack_fd >= 0) close(g_shm.ack_fd);
        if (g_shm.base && g_shm.base != MAP_FAILED) munmap(g_shm.base, g_shm.mapped_size);
        if (g_shm.shm_fd >= 0) close(g_shm.shm_fd);

        g_shm.shm_fd    = -1;
        g_shm.req_fd    = -1;
        g_shm.ack_fd    = -1;
        g_shm.base      = NULL;
        g_shm.hdr       = NULL;
        g_shm.connected = 0;
    }
    pthread_mutex_unlock(&g_shm.mu);
}
