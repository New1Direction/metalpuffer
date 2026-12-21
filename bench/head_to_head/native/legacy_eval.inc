// Included inside the historical run_ppo_eval after weight and env setup.
// No training, timing endpoints, custom physics or generated reference scores.
if (const char* condition = std::getenv("PROBE_CONDITION")) {
    const bool seq = !std::strcmp(condition, "sequential");
    const bool common = !std::strcmp(condition, "common");
    const bool held = common || !std::strcmp(condition, "held");
    auto check = [](bool value, const char* msg) {
        if (!value) {
            std::fprintf(stderr, "probe failure: %s\n", msg);
            std::exit(2);
        }
    };
    check(seq || held || !std::strcmp(condition, "first"), "condition");
    check(B == (seq ? 64u : 4096u) && gpu_obs_f16 && !h2h && !has_mask &&
          !has_cobs && !has_frontend && !net.has_obs_rms && O == 3 && act_stride == 1 &&
          obs_dim == 118 && espec.state_bytes == 80 && cfg.seed == 900003 &&
          !cfg.eval_deterministic && !eval_io_private, "setup");
    if (net.is_mlp()) check(!net.can_fused_mlp_rollout() && H == 256 && L == 7, "MLP");
    else check(H == 128 && L == 5, "MinGRU");

    struct Game {
        uint32_t index=0, points=0, steps=0, initial_tick=0;
        uint64_t signature=14695981039346656037ull;
        void mix(uint32_t x) { signature = (signature ^ x) * 1099511628211ull; }
    };
    auto state = [&](uint32_t b) { return env_states.u32_ptr() + 20 * b; };
    std::vector<Game> games(B);
    for (uint32_t b=0; b<B; ++b) {
        // PufBreakoutState words 8, 12 and 13 are score, frame and RNG.
        check(state(b)[8] == 0 && state(b)[12] == 0 && state(b)[13] == b+1, "initial state");
        if (held) state(b)[13] = eval_env_rng(cfg.seed, b);
    }
    EpisodeStatsBuf* sb = stats_tensor.ptr<EpisodeStatsBuf>();
    FILE* csv = std::fopen(std::getenv("PROBE_CSV"), "wx");
    check(csv != nullptr, "output");
    std::fputs("lane,episode,initial_tick,score,steps,frames,truncated,end_decision,signature\n",csv);
    auto emit = [&](uint32_t b, uint32_t frames, bool trunc, uint32_t clock) {
        Game& g = games[b];
        if (seq || !g.index)
            std::fprintf(csv, "%u,%u,%u,%u,%u,%u,%d,%u,%016llx\n",
                         b,g.index,g.initial_tick,g.points,g.steps,frames,int(trunc),clock,
                         (unsigned long long)g.signature);
    };
    std::vector<uint32_t> ended;
    uint32_t played=0, matches=0, remaining=B;
    auto finish = [&](id<MTLCommandBuffer> command) {
        [command commit];
        [command waitUntilCompleted];
        check(command.status == MTLCommandBufferStatusCompleted, "command failure");
    };
    while (remaining) {
        @autoreleasepool {
            check(++played <= (seq ? 1000000u : 36000u), "decision limit");
            id<MTLCommandBuffer> cmd = [ctx.queue commandBufferWithUnretainedReferences];
            if (net.is_mlp()) {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                const Tensor* xf = net.encode_rollout_mlp_in_enc(enc, obs_buf.buf, obs_buf.offset_bytes);
                net.encode_rollout_heads_sample(
                    enc, xf, rng_buf.buf, rng_buf.offset_bytes, act_buf.buf, act_buf.offset_bytes,
                    lp_buf.buf, lp_buf.offset_bytes, val_buf.buf, val_buf.offset_bytes,
                    mask_buf.buf, mask_buf.offset_bytes, has_mask, cfg.eval_deterministic);
                [enc endEncoding];
            } else eval_gpu_half(cmd, net, -1, cfg.eval_deterministic);
            finish(cmd);
            for (uint32_t b=0; b<B; ++b) {
                Game& g = games[b];
                int32_t& a = act_buf.i32_ptr()[b];
                if (!seq && g.index) { a=0; continue; }
                const float* logits = lp_buf.host_ptr + B + 3*b;
                check(eval_logits_finite(logits) && 0 <= a && a < 3, "policy output");
                if (common) a = eval_sample_action(logits, eval_unit_draw(cfg.seed,b,g.steps));
                g.mix(a);
            }
            cmd = [ctx.queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:env_states.buf   offset:env_states.offset_bytes   atIndex:0];
            [enc setBuffer:act_buf.buf      offset:act_buf.offset_bytes      atIndex:1];
            [enc setBuffer:obs_buf.buf      offset:obs_buf.offset_bytes      atIndex:2];
            [enc setBuffer:rew_buf.buf      offset:rew_buf.offset_bytes      atIndex:3];
            [enc setBuffer:done_buf.buf     offset:done_buf.offset_bytes     atIndex:4];
            [enc setBuffer:stats_tensor.buf offset:stats_tensor.offset_bytes atIndex:5];
            [enc setBytes:&ep length:sizeof(ep) atIndex:6];
            [enc setBuffer:mask_buf.buf     offset:mask_buf.offset_bytes     atIndex:7];
            [enc setBuffer:cobs_buf.buf     offset:cobs_buf.offset_bytes     atIndex:8];
            dispatch_1d(enc, lenv.pso_env_step, gpu_step_threads);
            [enc endEncoding];
            finish(cmd);
            ended.clear();
            for (uint32_t b=0; b<B; ++b) {
                Game& g = games[b];
                float reward = rew_buf.host_ptr[b], done = done_buf.host_ptr[b];
                check((done==0 || done==1) && reward>=0 && reward<=864 &&
                      reward==std::floor(reward), "reward or terminal");
                g.points += uint32_t(reward);
                ++g.steps;
                for (uint32_t i=0; i<19; ++i) g.mix(state(b)[i]);
                if (done) {
                    check(state(b)[12] <= 2 && state(b)[8] == 0, "automatic reset");
                    ended.push_back(b);
                } else {
                    check(state(b)[8] == g.points && state(b)[12] == g.initial_tick + 3*g.steps,
                          "score or frame accumulation");
                }
            }
            // Match the unchanged stats buffer as a multiset within each
            // decision. If lane IDs are ambiguous, all emitted scores,
            // durations and frame counts in that tied group are identical.
            const uint32_t next = __atomic_load_n(&sb->write_idx,__ATOMIC_RELAXED);
            check(next - matches == ended.size(), "terminal count");
            while (matches < next) {
                const uint32_t slot = matches++ & STATS_RING_MASK;
                const auto it = std::find_if(ended.begin(),ended.end(),[&](uint32_t b) {
                    const Game& g=games[b];
                    return g.points==sb->returns[slot] && g.steps==sb->lengths[slot] &&
                           g.initial_tick + 3*g.steps - state(b)[12] == sb->metrics[1][slot];
                });
                check(it!=ended.end(), "logged score, length or frames");
                const uint32_t b=*it;
                ended.erase(it);
                emit(b,uint32_t(sb->metrics[1][slot]),false,played);
                Game fresh;
                fresh.initial_tick=state(b)[12];
                fresh.index=games[b].index+1;
                if (fresh.index == (seq ? 200u : 1u)) --remaining;
                games[b]=fresh;
            }
            if (!seq && played==36000) {
                for (uint32_t b=0; b<B; ++b) {
                    if (!games[b].index) { emit(b,state(b)[12],true,played); --remaining; }
                }
            }
        }
    }
    check(std::fclose(csv)==0, "closing output");
    std::printf("PROBE %s checks=%u decisions=%u\n",condition,matches,played);
    res.success=true;
    return res;
}
