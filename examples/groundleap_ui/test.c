// SPDX-License-Identifier: MIT
#include "desktop.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static float step(Desktop *d, Proposal action) {
    View current;
    observe(d, &current);
    float reward = advance(d, &current, action);
    assert(isfinite(reward));
    assert(!d->touched_before_final);
    return reward;
}

static void check_prefixes(void) {
    Desktop a, b;
    fixture(&a, HELD_OUT, 0);
    fixture(&b, HELD_OUT, 1);
    assert(!a.tick && a.scenario.change_at == b.scenario.change_at);
    while (a.tick < a.scenario.change_at) {
        View x, y;
        observe(&a, &x);
        observe(&b, &y);
        assert(memcmp(&x, &y, sizeof x) == 0);
        assert(!a.attempts && !b.attempts);
        Proposal p = heuristic(&x, false);
        assert(step(&a, p) == step(&b, p));
    }
    assert(a.prepared >= 0 && b.prepared == a.prepared);
    View x, y;
    observe(&a, &x);
    observe(&b, &y);
    assert(x.obs[INVALIDATED] && !y.obs[INVALIDATED]);
    assert(x.obs[CHANGING] && !x.obs[ARGUMENT] && y.obs[ARGUMENT]);
    // Even a policy that ignores the correction cannot issue a stale proposal.
    step(&a, (Proposal){WAIT, 0, AX});
    assert(!a.attempts && a.prepared < 0 && a.stale == 1);
    for (int k = 0; k < 2; ++k) {
        Desktop *d = k ? &b : &a;
        while (d->result == RUNNING) {
            View v;
            observe(d, &v);
            step(d, heuristic(&v, false));
        }
        assert(d->result == FINISHED && d->screen.tab == 0);
        assert(d->screen.selection == (k ? 0 : 1));
    }
}

static void check_runtime(void) {
    Desktop d;
    fixture(&d, HELD_OUT, 1);
    step(&d, (Proposal){PREPARE, 0, AX});
    assert(d.result == ILLEGAL && d.invalid && !d.attempts);
    fixture(&d, HELD_OUT, 1);
    while (!d.result) step(&d, (Proposal){WAIT, 0, AX});
    assert(d.result == TIMEOUT && d.tick == MAX_TICKS);
    fixture(&d, HELD_OUT, 1);
    d.scenario.flags = INTERRUPT;
    while (!d.result) step(&d, (Proposal){WAIT, 0, AX});
    assert(d.result == FORCED_STOP && !d.attempts);
    fixture(&d, HELD_OUT, 1);
    while (d.tick < d.scenario.final_at) step(&d, (Proposal){WAIT, 0, AX});
    View o;
    observe(&d, &o);
    Proposal wrong = heuristic(&o, false);
    wrong.slot = (wrong.slot + 1) % SLOTS;
    step(&d, wrong);
    while (!d.result) step(&d, (Proposal){WAIT, 0, AX});
    assert(d.result == WRONG && d.attempts == 1 && d.wrong);
    assert(d.screen.selection != d.scenario.first);
}

static void check_oracle(void) {
    unsigned coverage[3] = {0};
    for (int split = TRAIN; split <= HELD_OUT; ++split) {
        for (uint64_t id = 0; id < 2048; ++id) {
            Desktop d;
            fixture(&d, split, id);
            coverage[split] |= 1u << d.scenario.app;
            while (!d.result) {
                View v;
                observe(&d, &v);
                for (int j = 0; j < OBS; ++j)
                    assert(isfinite(v.obs[j]) && v.obs[j] >= 0 && v.obs[j] <= 1);
                assert(v.mask[WAIT] && v.mask[TIMING_COUNT + SLOTS + AX]);
                unsigned slots = 0;
                for (int j = 0; j < SLOTS; ++j) slots += v.mask[TIMING_COUNT + j];
                assert(slots);
                step(&d, heuristic(&v, id % 2));
            }
            assert(!d.wrong && !d.invalid && d.tick <= MAX_TICKS);
            const Scenario *s = &d.scenario;
            if (s->flags & INTERRUPT) {
                assert(d.result == STOPPED && !d.attempts);
            } else if (s->flags & UNAVAILABLE) {
                assert(d.result == ABSTAINED && !d.attempts);
            } else {
                assert(d.result == FINISHED && d.completions == 2);
                assert(d.screen.selection == (s->flags & CORRECTION ? s->revised : s->first));
                assert(d.attempts == 2 + !!(s->flags & RETRY));
                assert(d.stale == d.discarded);
                assert(d.clarified == !!(s->flags & DUPLICATES));
            }
        }
    }
    assert(coverage[0] == 63 && coverage[1] == 192 && coverage[2] == 768);
}

static void check_abi(void) {
    MPPluginSpec spec = mp_plugin_spec();
    assert(spec.has_action_mask && spec.obs_dim == OBS && spec.abi_version == 3);
    assert(spec.state_bytes_per_agent == sizeof(UIState));
    enum { N = 13 };
    uint8_t masks[N * ACTORS], term[N], trunc[N];
    int32_t actions[N * 3];
    float obs[N * OBS], rewards[N], done[N];
    UIState states[N], copy[N];
    static EpisodeStatsBuf stats;
    const bool joint = spec.action_branches == 3;
    const int width = joint ? ACTORS : TIMING_COUNT;
    mp_plugin_init(states, obs, NULL, masks, N, 1, 1);
    memcpy(copy, states, sizeof copy);
    PufferEnv env = {
        .observations = obs, .action_masks = masks, .actions = actions,
        .terminals = term, .truncations = trunc, .dones_f32 = done,
        .rewards = rewards, .state = states, .num_envs = N,
        .obs_dim = OBS, .action_stride = spec.action_branches, .difficulty = 1,
        .stats = &stats
    };
    uint32_t ends = 0;
    for (int tick = 0; tick < 120; ++tick) {
        for (int i = 0; i < N; ++i) {
            View expected;
            observe(&copy[i].d, &expected);
            assert(memcmp(&obs[i*OBS], expected.obs, sizeof expected.obs) == 0);
            assert(memcmp(&masks[i*width], expected.mask, width) == 0);
            Proposal p = heuristic(&expected, false);
            int32_t *a = &actions[i * env.action_stride];
            a[0] = p.timing;
            if (joint) { a[1] = p.slot; a[2] = p.perception; }
        }
        mp_plugin_step(&env, 5, N-5);
        mp_plugin_step(&env, 0, 5);
        for (int i = 0; i < N; ++i) {
            View expected;
            observe(&copy[i].d, &expected);
            float r = advance(&copy[i].d, &expected, heuristic(&expected, false));
            assert(rewards[i] == r);
            assert(done[i] == (copy[i].d.result != RUNNING));
            assert(done[i] == (term[i] || trunc[i]));
            if (done[i]) {
                ends++;
                generate(&copy[i].d, &copy[i].rng, TRAIN, 1.f);
            }
            assert(!memcmp(&states[i].d, &copy[i].d, sizeof(Desktop)));
        }
        assert(stats.write_idx == ends);
    }
    uint8_t rgba[37 * 61 * 4];
    mp_plugin_render(states, rgba, 37, 61, 1.f);
    for (size_t i = 3; i < sizeof rgba; i += 4) assert(rgba[i] == 255);
    printf("PASS %s: ABI v%u, %zu B/agent, %u episodes. Prefix, mask, identity, latency and 6144 scripted rollouts passed.\n",
           spec.name, spec.abi_version, sizeof(UIState), ends);
}

int main(void) {
    check_prefixes();
    check_runtime();
    check_oracle();
    check_abi();
    return 0;
}
