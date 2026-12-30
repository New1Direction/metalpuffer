// The planner has two disjoint batches. Only the first can choose the action.
// Kept portable so the exact same policy and output format can be tested off Mac.
#pragma once
#include "physics.hpp"
#include "proposals.hpp"
#include <fstream>
#include <iomanip>

namespace drive {
constexpr uint32_t kResponses = DRIVE_PLAN_SCENARIOS, kUnseen = 16;

struct Outcomes {
    uint32_t failures = 0, goals = 0, stops = 0;
    int64_t score = 0;
    float clearance = DRIVE_CLEAR_MAX;

    void add(const DriveResult& r) {
        failures += r.event == host::DRIVE_CRASH || r.event == host::DRIVE_OFFROAD;
        goals += r.event == host::DRIVE_GOAL;
        stops += r.event == host::DRIVE_LIVE && r.v < 0.05f;
        score += r.score;
        clearance = std::min(clearance, r.min_clear);
    }
    bool better(const Outcomes& b) const {
        return failures == b.failures ? score > b.score : failures < b.failures;
    }
};

inline std::ostream& operator<<(std::ostream& out, const Outcomes& x) {
    return out << "{\"failures\":" << x.failures << ",\"goals\":" << x.goals << ",\"stops\":" << x.stops
               << ",\"score_sum\":" << x.score << ",\"min_clearance\":" << x.clearance << "}";
}

struct Decision {
    DriveWorld root{};
    float back = 0;
    std::vector<Proposal> proposals;
    std::vector<DriveAction> actions;
    std::vector<Outcomes> totals;
    uint32_t chosen = 0;

    bool prepare(const std::string& policy, uint32_t seed, float shift, uint32_t count, std::string* err) {
        back = shift;
        host::drive_plan_root(root, seed, back);
        if (root.status != host::DRIVE_LIVE || !host::drive_plan_neighbor(root)) {
            *err = "no live decision point with adjacent traffic";
            return false;
        }
        float obs[DRIVE_PLAN_OBS];
        host::drive_plan_obs(root, obs);
        if (!propose(policy, obs, count, &proposals, err)) return false;
        actions.clear();
        for (const Proposal& p : proposals) actions.push_back(host::drive_plan_action(p.action));
        return true;
    }

    // Recompute the GPU reduction in candidate order. A tie retains the
    // earlier candidate (higher logit, then lower action ID, then fallbacks).
    bool select(const DriveResult* rows) {
        if (!rows || actions.empty()) return false;
        totals.assign(actions.size(), Outcomes{});
        chosen = 0;
        for (uint32_t c = 0; c < actions.size(); ++c) {
            for (uint32_t s = 0; s < kResponses; ++s) {
                const uint32_t id = c * kResponses + s;
                const auto& r = rows[id];
                if (r.id != id || r.event > host::DRIVE_GOAL || r.steps > DRIVE_PLAN_HORIZON ||
                    r.accel != actions[c].accel || r.steer != actions[c].steer || !std::isfinite(r.min_clear)) return false;
                totals[c].add(r);
            }
            if (totals[c].better(totals[chosen])) chosen = c;
        }
        return true;
    }

    bool save(const std::string& out, const DriveResult* rows, const DriveResult* unseen) const {
        std::ofstream csv(out + "/branches.csv"), json(out + "/summary.json");
        if (!csv || !json) return false;
        const char* names[] = {"live", "crash", "offroad", "goal"};
        const uint32_t neighbor = host::drive_plan_neighbor(root);
        csv << std::setprecision(9) << "phase,candidate,action,scenario,actor,headway,preferred_speed,accel,steer,event,hit,time,x,y,v,min_clear,score\n";
        const auto record = [&](const char* phase, uint32_t c, uint32_t s, const DriveResult& r) {
            DriveWorld w = root;
            host::drive_plan_response(w, s);
            const auto& actor = w.a[neighbor];
            csv << phase << ',' << c << ',' << proposals[c].action << ',' << s << ',' << actor.id << ','
                << actor.headway << ',' << actor.v_des << ',' << r.accel << ',' << r.steer << ',' << names[r.event]
                << ',' << r.hit << ',' << r.time << ',' << r.x << ',' << r.y << ',' << r.v << ',' << r.min_clear << ',' << r.score << '\n';
        };
        json << std::setprecision(9) << "{\"seed\":" << root.seed << ",\"back\":" << back
             << ",\"responses\":" << kResponses << ",\"chosen\":" << chosen << ",\"action\":" << proposals[chosen].action
             << ",\"candidates\":[";
        for (uint32_t i = 0; i < actions.size(); ++i) {
            const auto& p = proposals[i];
            json << (i ? "," : "") << "{\"action\":" << p.action << ",\"logit\":" << p.logit
                 << ",\"fallback\":" << (p.fallback ? "true" : "false") << ",\"accel\":" << actions[i].accel
                 << ",\"steer\":" << actions[i].steer << ",\"planning\":" << totals[i] << "}";
            for (uint32_t s = 0; s < kResponses; ++s) record("plan", i, s, rows[i * kResponses + s]);
        }
        Outcomes held;
        for (uint32_t j = 0; j < kUnseen; ++j) {
            const auto& r = unseen[j];
            if (r.id != kResponses + j || r.event > host::DRIVE_GOAL || r.accel != actions[chosen].accel ||
                r.steer != actions[chosen].steer || !std::isfinite(r.min_clear)) return false;
            held.add(r);
            record("held_out", chosen, kResponses + j, r);
        }
        json << "],\"held_out_responses\":" << kUnseen << ",\"held_out\":" << held << "}\n";
        csv.close();
        json.close();
        return csv && json;
    }
};
}  // namespace drive
