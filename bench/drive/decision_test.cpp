// Exercise the same proposal, grouping and reporting path as drive plan.
#include "../../src/drive/decision.hpp"
#include <cstdio>

int main(int argc, char** argv) {
    using namespace drive;
    if (argc != 3) return 2;
    Decision d;
    std::string err;
    if (!d.prepare(argv[1], 202, 6, 6, &err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    std::vector<DriveResult> rows;
    const auto before = d.root;
    for (const auto& p : d.proposals) {
        for (uint32_t s = 0; s < kResponses; ++s) {
            DriveResult r = host::drive_plan_rollout(d.root, p.action, s);
            r.id = uint32_t(rows.size());
            rows.push_back(r);
        }
    }
    if (!d.select(rows.data())) return 1;
    const uint32_t chosen = d.chosen;
    DriveResult unseen[kUnseen];
    for (uint32_t i = 0; i < kUnseen; ++i)
        unseen[i] = host::drive_plan_rollout(d.root, d.proposals[chosen].action, kResponses + i);
    if (std::memcmp(&before, &d.root, sizeof before) || !d.save(argv[2], rows.data(), unseen)) return 1;

    // Make the first nominal winner fail only in its final scenario.
    // Make the second and third tie after aggregation.
    for (auto& r : rows) { r.event = host::DRIVE_LIVE; r.score = 0; }
    rows[0].score = 500;
    rows[kResponses - 1].event = host::DRIVE_CRASH;
    rows[kResponses + 1].score = 3;
    rows[2 * kResponses].score = 3;
    if (!d.select(rows.data()) || d.chosen != 1) return 1;
    rows[kResponses].id = 0;
    if (d.select(rows.data())) return 1;
    std::printf("PASS  Drive decision, held-out batch and failure-first ranking\n");
}
