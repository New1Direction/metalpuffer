// CPU-only control. Replay the reference side of native/audit.hpp with
// no emulated GPU and no substitution for host math.
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>
extern "C" {
#include "parity_common.h"
}
#include "fingerprint.hpp"

static uint32_t bits(float value) {
    uint32_t v;
    memcpy(&v, &value, sizeof(v));
    return v;
}

int main(int argc, char** argv) {
    if (argc != 5) return 2;
    const int n = atoi(argv[2]), steps = atoi(argv[3]);
    const bool edge = atoi(argv[4]) != 0;
    if (bref_create(n, "reference/pufferlib/config/default.ini",
                    "reference/pufferlib/config/breakout.ini")) return 2;
    bref_reset_all();
    Fingerprint continuous, discrete;
    std::vector<float> actions(n);
    std::vector<BrefLog> previous(n);
    long episodes = 0;
    uint32_t launch[4] = {};
    static_assert(sizeof(BrefState)==72);
    for (int t=0; t<=steps; ++t) {
        if (t == 1 && edge) for (int i=0; i<n; ++i) {
            BrefState state;
            if (fread(&state, sizeof state, 1, stdin)!=1) return 3;
            bref_set_state(i, &state);
        }
        if (t) {
            for (float &action : actions) {
                int a = getchar();
                if (a < 0 || a > 2) return 4;
                action = (float)a;
            }
            bref_step_all(actions.data());
        }
        std::vector<std::pair<uint64_t,uint64_t>> ended;
        for (int i=0; i<n; ++i) {
            BrefState s;
            bref_get_state(i, &s);
            if (t==1 && i==0) for (int k=0;k<4;k++) launch[k] = par_field_bits(&s, k+2);
            for (int k=0;k<8;k++) continuous.feed(par_field_bits(&s,k));
            for (int k=8;k<PAR_NUM_FIELDS;k++) discrete.feed(par_field_bits(&s,k));
            discrete.feed(bits(bref_rewards()[i]));
            discrete.feed(bits(bref_terminals()[i]));
            if (bref_terminals()[i]) {
                BrefLog log;
                bref_get_log(i, &log);
                if (log.n != previous[i].n+1) return 5;
                ended.emplace_back(log.score-previous[i].score,log.episode_length-previous[i].episode_length);
                previous[i] = log;
            }
        }
        std::sort(ended.begin(),ended.end());
        episodes+=ended.size();
        for (auto p : ended) {discrete.feed(p.first); discrete.feed(p.second);}
    }
    if (getchar()!=EOF) return 6;
    printf("{\"case\":\"%s\",\"transitions\":%ld,\"episodes\":%ld,\"ref_discrete\":\"%s\","
           "\"ref_float\":\"%s\",\"lane0_first_ball_bits\":[%u,%u,%u,%u]}\n",
           argv[1],(long)n*steps,episodes,discrete.str().c_str(),continuous.str().c_str(),
           launch[0],launch[1],launch[2],launch[3]);
    bref_destroy();
    return 0;
}
