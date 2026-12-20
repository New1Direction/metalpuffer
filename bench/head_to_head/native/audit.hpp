// Compare every state and observation even after trajectories diverge.
// A separate process per tape keeps all backend globals in their initial state.
#pragma once
#include <utility>
#include <iomanip>
#include <sstream>

namespace replay_audit {
using namespace parity;
using Pair = std::pair<double,double>;

struct Error {
    double mx = 0, sum = 0;
    long count = 0, different = 0;
    double add(float ref, float dev) {
        ++count;
        double a = std::abs((double)ref - dev);
        if (!std::isfinite(a)) die("non-finite state or observation");
        mx = std::max(mx, a);
        sum += a;
        different += a != 0;
        return a;
    }
    std::string json() const {
        std::ostringstream b;
        b << std::setprecision(17) << "{\"n\":" << count << ",\"different\":" << different
          << ",\"sum_abs\":" << sum << ",\"max_abs\":" << mx << ",\"mean_abs\":"
          << (count ? sum / count : 0) << '}';
        return b.str();
    }
};

struct First {
    int t = -1, env = -1, action = -1;
    std::string field;
    double ref = 0, got = 0;
    void note(int step, int e, int a, const std::string& key, double expected, double actual) {
        if (t >= 0) return;
        t = step; env = e; action = a; field = key; ref = expected; got = actual;
    }
    std::string json() const {
        if (t < 0) return "null";
        std::ostringstream b;
        b << std::setprecision(17) << "{\"step\":" << t << ",\"lane\":" << env << ",\"action\":" << action
          << ",\"field\":\"" << field << "\",\"reference\":" << ref << ",\"device\":" << got << '}';
        return b.str();
    }
};

// Reproducibility fingerprints only. Local comparisons are exhaustive, never hash-only.
struct Fingerprint {
    uint64_t a = 0x243f6a8885a308d3ull, b = 0x13198a2e03707344ull;
    void feed(uint64_t u) {
        a = (a ^ u) * 1099511628211ull;
        b = par_mix(b + u);
    }
    std::string str() const {
        char result[40];
        snprintf(result, sizeof result, "%016" PRIx64 "%016" PRIx64, a, b);
        return result;
    }
};

template<class M>
int replay(M& m, int argc, char** argv) {
    const Opts o = parse(argc, argv);
    if (o.trig_sub || o.ref_ftz) die("audit requires unmodified reference arithmetic");
    init_both(o, m);
    const int n = m.n;
    std::vector<float> af(n);
    std::vector<int32_t> a(n, -1);
    std::vector<BrefState> pre(n);
    std::vector<BrefLog> prev(n);
    std::vector<int> differs(n), failed(n);
    long discrete = 0, obs_bad = 0, log_bad = 0, episodes = 0, native_episodes = 0;
    long reset_fail = 0, field_bad[PAR_NUM_FIELDS+2]{}, cov[COV_N]{}, max_speed = 0;
    Error state, observation, last, field[8];
    First first, first_bad, first_discrete;
    Fingerprint discrete_ref, discrete_dev, continuous_ref;
    const bool half_obs = m.obs_fp16();
    for (int t = 0; t <= o.steps; ++t) {
        if (t == 1 && o.mode == "edge") {
            for (int e = 0; e < n; ++e) {
                BrefState s;
                if (std::fread(&s, sizeof s, 1, stdin) != 1) die("short initial state tape");
                bref_set_state(e, &s);
                m.fresh_state(e, s);
            }
            m.commit_states();
        }
        if (t) {
            for (int e = 0; e < n; ++e) {
                bref_get_state(e, &pre[e]);
                a[e] = std::getchar();
                if (a[e] < 0 || a[e] > 2) die("missing or invalid action");
                af[e] = a[e];
            }
            bref_step_all(af.data());
            m.step(a);
        }
        std::vector<Pair> scores, actual;
        for (int e = 0; e < n; ++e) {
            BrefState r;
            bref_get_state(e, &r);
            auto& s = m.st(e);
            float rr = bref_rewards()[e], rt = bref_terminals()[e];
            // Metal's reset kernel has no reward/terminal outputs.
            float dr = !t && !strcmp(m.kind(),"metal") ? 0 : m.reward(e);
            float dt = !t && !strcmp(m.kind(),"metal") ? 0 : m.terminal(e);
            if (!std::isfinite(dr) || !std::isfinite(dt)) die("non-finite feedback");
            auto note = [&](const std::string& name, double want, double got, bool bad, bool disc) {
                differs[e] = 1;
                first.note(t,e,a[e],name,want,got);
                if (bad) {
                    failed[e] = 1;
                    first_bad.note(t,e,a[e],name,want,got);
                }
                if (disc) first_discrete.note(t,e,a[e],name,want,got);
            };
            for (int f = 0; f < 8; ++f) {
                float x = par_field_float(&r,f), y = par_field_float(&s,f);
                continuous_ref.feed(float_bits(x));
                double err = state.add(x,y);
                field[f].add(x,y);
                if (t == o.steps) last.add(x,y);
                if (err) note(PAR_FIELDS[f].name,x,y,err > 0x1p-13,false);
            }
            bool d = false;
            for (int f = 8; f < PAR_NUM_FIELDS+2; ++f) {
                auto bits = [&](const BrefState& st, float reward, float terminal) {
                    return f < PAR_NUM_FIELDS ? par_field_bits(&st,f) :
                           float_bits(f==PAR_NUM_FIELDS ? reward : terminal);
                };
                uint32_t x = bits(r,rr,rt), y = bits(s,dr,dt);
                discrete_ref.feed(x); discrete_dev.feed(y);
                if (x == y) continue;
                d = true;
                ++field_bad[f];
                if (f < PAR_NUM_FIELDS) note(PAR_FIELDS[f].name,x,y,true,true);
                else if (f==PAR_NUM_FIELDS) note("reward",rr,dr,true,true);
                else note("terminal",rt,dt,true,true);
            }
            discrete += d;
            for (int k = 0; k < BREF_OBS_SIZE; ++k) {
                float x = bf16_value(bref_obs_bits()[(size_t)e*BREF_OBS_SIZE + k]);
                float y = m.obs_value(e,k);
                double err = observation.add(x,y);
                if (!err) continue;
                float target = x;
#if defined(__APPLE__)
                if (half_obs) target = (float)(_Float16)x;
#else
                if (half_obs) die("unexpected fp16 backend");
#endif
                bool bad = target != y || err > 0x1p-25;
                obs_bad += bad;
                if (first.t < 0 || (bad && first_bad.t < 0))
                    note("obs_" + std::to_string(k),x,y,bad,false);
                differs[e] = 1;
                failed[e] |= bad;
            }
            if (!t) reset_fail += failed[e];
            else {
                auto mask = coverage(pre[e],r,rr,rt);
                for (int k=0; k<COV_N; ++k) cov[k] += (mask >> k) & 1;
                max_speed += r.ball_speed == 448.0f;
                if (rt) {
                    BrefLog l;
                    bref_get_log(e,&l);
                    if (l.n != prev[e].n+1) die("reference terminal/log inconsistency");
                    scores.emplace_back(l.score-prev[e].score,l.episode_length-prev[e].episode_length);
                    prev[e]=l;
                }
            }
            if (o.mode=="lockstep") s = r;
        }
        std::vector<Episode> logs;
        m.drain_episodes(logs);
        for (const auto& row : logs) actual.emplace_back(row.score,row.frames);
        std::sort(actual.begin(),actual.end());
        std::sort(scores.begin(),scores.end());
        episodes += scores.size(); native_episodes += actual.size();
        for (auto p : scores) {discrete_ref.feed((uint64_t)p.first); discrete_ref.feed((uint64_t)p.second);}
        for (auto p : actual) {discrete_dev.feed((uint64_t)p.first); discrete_dev.feed((uint64_t)p.second);}
        if (actual != scores) {
            ++log_bad;
            first_bad.note(t,-1,-1,"episode_score_frames_multiset",scores.size(),actual.size());
            first_discrete.note(t,-1,-1,"episode_score_frames_multiset",scores.size(),actual.size());
        }
        if (o.mode=="lockstep") m.commit_states();
    }
    if (std::getchar() != EOF) die("trailing tape data");
    std::ostringstream out;
    out << "{\"device\":\"" << m.device_name() << "\",\"obs\":\"" << m.obs_name()
        << "\",\"transitions\":" << (long)n*o.steps << ",\"initial_states\":" << n << ",\"reset_fail\":" << reset_fail
        << ",\"first_difference\":" << first.json() << ",\"first_violation\":" << first_bad.json()
        << ",\"first_discrete\":" << first_discrete.json()
        << ",\"lanes_different\":" << std::count(differs.begin(),differs.end(),1)
        << ",\"lanes_violating\":" << std::count(failed.begin(),failed.end(),1)
        << ",\"discrete_mismatch_steps\":" << discrete << ",\"obs_violations\":" << obs_bad
        << ",\"log_mismatch_batches\":" << log_bad << ",\"episodes\":" << episodes
        << ",\"native_episodes\":" << native_episodes << ",\"state\":" << state.json()
        << ",\"observations\":" << observation.json() << ",\"final_state\":" << last.json()
        << ",\"ref_discrete\":\"" << discrete_ref.str() << "\",\"device_discrete\":\"" << discrete_dev.str()
        << "\",\"ref_float\":\"" << continuous_ref.str() << "\",\"state_fields\":{";
    for (int f=0; f<8; ++f) out << (f?",":"") << '"' << PAR_FIELDS[f].name << "\":" << field[f].json();
    out << "},\"discrete_fields\":{";
    for (int f=8; f<PAR_NUM_FIELDS; ++f)
        out << (f>8?",":"") << '"' << PAR_FIELDS[f].name << "\":" << field_bad[f];
    out << ",\"reward\":" << field_bad[PAR_NUM_FIELDS] << ",\"terminal\":" << field_bad[PAR_NUM_FIELDS+1]
        << "},\"coverage\":{\"max_speed\":" << max_speed;
    for (int k=0; k<COV_N; ++k) out << ",\"" << COV_NAMES[k] << "\":" << cov[k];
    out << "}}";
    std::puts(out.str().c_str());
    bref_destroy();
    return 0;
}
} // namespace replay_audit
