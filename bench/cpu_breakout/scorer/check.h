// Additional *untimed* checks. Compare every populated SIMD lane, including
// a slot when it is recycled. Keep a separate recurrent state per slot.
#pragma once
static MPInferState expected_states[LANES];
static MPInferOut expected_heads[LANES];

static void same_bits(const void* a, const void* b, size_t size, int lane, const char* field) {
    if (memcmp(a,b,size)) {
        fprintf(stderr, "slot %d, different bits in %s\n", lane, field);
        _exit(77);
    }
}

static EvalPolicy *independent;
static void check_init(const Scorer* p,const char* spec) {
    if (p->fallback) _exit(78);
    EvalPolicyOptions options={(int)p->net.hdr.hidden_size,1};
    char err[512]={0};
    independent=eval_policy_open(spec,LANES,&options,err,sizeof err);
    if (!independent) _exit(78);
    for (int i=0; i<LANES; ++i)
        if (!mp_infer_state_init(&p->net, &expected_states[i], i+1)) _exit(78);
}

static void check_free(const Scorer* p) {
    if (p->fallback) return;
    eval_policy_close(independent);
    for (int i=0; i<LANES; ++i) mp_infer_state_free(&expected_states[i]);
}

static void check_policy(const Scorer* p, const float* obs, const uint8_t* first, const float* logits) {
    if (p->fallback) return;
    float original[LANES*EVAL_ACTIONS];
    eval_policy_forward(independent,obs,first,original);
    same_bits(logits,original,sizeof original,-1,"frozen policy object logits");
    mp_infer_step_batch(&p->net, expected_states, obs, NULL, first, LANES, 1, expected_heads);
    for (int i=0; i<LANES; ++i) {
        same_bits(p->state[i], expected_states[i].h, p->net.hdr.hidden_size*sizeof(float), i, "recurrent state");
        same_bits(logits+3*i, expected_heads[i].head_out, sizeof(float)*3, i, "logits");
    }
}

typedef struct {
    BrefState state;
    BrefLog log;
    float reward, terminal;
} Snapshot;

static void capture(Snapshot* v) {
    for (int i=0; i<LANES; ++i) {
        bref_get_state(i,&v[i].state);
        bref_get_log(i,&v[i].log);
        v[i].reward = bref_rewards()[i];
        v[i].terminal = bref_terminals()[i];
    }
}

static void compare(const Snapshot* actual, int i, const float* obs) {
    BrefState state;
    BrefLog log;
    bref_get_state(i,&state);
    bref_get_log(i,&log);
    same_bits(&actual->state, &state, sizeof(state), i, "environment");
    same_bits(&actual->log, &log, sizeof(log), i, "log");
    same_bits(&actual->reward, bref_rewards()+i, sizeof(float), i, "reward");
    same_bits(&actual->terminal, bref_terminals()+i, sizeof(float), i, "terminal");
    for (int j=0; j<EVAL_OBS; ++j) {
        uint32_t bits = (uint32_t)bref_obs_bits()[i*EVAL_OBS+j] << 16;
        same_bits(obs+i*EVAL_OBS+j, &bits, sizeof(bits), i, "observation");
    }
}

static void check_step(const float* actions, float* obs) {
    Snapshot initial[LANES], actual[LANES];
    capture(initial);
    step_slots(actions, obs);
    capture(actual);
    for (int i=0; i<LANES; ++i) {
        bref_set_state(i,&initial[i].state);
        bref_set_log(i,&initial[i].log);
    }
    bref_step_all(actions);
    for (int i=0; i<LANES; ++i) compare(actual+i, i, obs);
}

#define step_slots check_step
