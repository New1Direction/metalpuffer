// Generate on the canonical CPU once. Devices never choose their own next action.
#include <cstdio>
#include <cstdlib>
#include <vector>
extern "C" {
#include "parity_common.h"
}
static_assert(sizeof(BrefState) == 72);

static BrefState edge(int kind, uint64_t seed, int e) {
    BrefState s;
    if (kind < PAR_EDGE_KINDS) {
        par_edge_state(kind, seed, e, &s);
    } else {
        par_base_state(&s, par_key(seed, 1000 + kind, e));
        s.ball_speed = 448;
        if (kind == PAR_EDGE_KINDS) {
            // Ascending at the shared edge, overlap 16 with both bricks in row five.
            // Row-major order decides the tie. Both candidates must be alive.
            const int col = e % 17;
            s.ball_x = 32 * col + 16;
            s.ball_y = 125;
            s.ball_vx = 0;
            s.ball_vy = -448.0f * (1.0f / 60.0f);
            for (int i = col + 90; i <= col + 91; ++i)
                s.brick_mask[i >> 5] &= ~(1u << (i & 31));
        } else {
            s.ball_x = e % 2 ? 540 : 4;
            s.ball_y = 176.0f + (e % 100);
            s.ball_vx = (e % 2 ? 448.0f : -448.0f) * (1.0f / 60.0f);
            s.ball_vy = 0;
        }
    }
    return s;
}
int main(int argc, char** argv) {
    if (argc != 6) return 2;
    const int n = atoi(argv[1]), steps = atoi(argv[2]), kind = atoi(argv[3]);
    const uint64_t seed = strtoull(argv[4], nullptr, 10);
    const int policy = atoi(argv[5]);
    if (bref_create(n, "bench/cross-platform/reference/pufferlib/config/default.ini",
                    "bench/cross-platform/reference/pufferlib/config/breakout.ini")) return 2;
    bref_reset_all();
    if (kind >= 0) for (int e = 0; e < n; ++e) {
        const BrefState s = edge(kind, seed, e);
        bref_set_state(e, &s);
        if (fwrite(&s, sizeof s, 1, stdout) != 1) return 3;
    }
    std::vector<int> prev(n);
    std::vector<float> actions(n);
    for (int t = 0; t < steps; ++t) {
        for (int e = 0; e < n; ++e) {
            BrefState s;
            bref_get_state(e, &s);
            actions[e] = par_action(policy, seed, e, t, &s, &prev[e]);
            if (putchar((int)actions[e]) == EOF) return 3;
        }
        bref_step_all(actions.data());
    }
    bref_destroy();
    return fflush(stdout) ? 3 : 0;
}
