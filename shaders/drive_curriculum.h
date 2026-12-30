// One decision per episode. Each environment owns its own short list of hard
// scenes. Only the inputs for rebuilding a scene and its priority survive.
#ifndef METALPUFFER_DRIVE_CURRICULUM_H
#define METALPUFFER_DRIVE_CURRICULUM_H

#define DRIVE_CURRICULUM_SLOTS 8u

struct DriveCase {
    uint32_t seed;
    float back, priority;
};

struct DriveCurriculum {
    uint32_t seed;
    float back;
    uint32_t replay;
    uint32_t stream, fresh, completed, count;
    float priority_cap;
    DriveCase pool[DRIVE_CURRICULUM_SLOTS];  // highest priority first
};  // 128 bytes

struct DriveFeedback {
    float reward, failures, goals, difficulty;
};

// Count fresh draws separately so replay cannot change their sequence. The
// high bit reserves the lower half of the seed space for evaluation. Keep the
// original traffic once per four draws and otherwise shift it back 0.25 to 12 m.
MP_INLINE void drive_curriculum_fresh(MP_THREAD DriveCurriculum& c) {
    const uint32_t i = c.fresh++;
    const uint32_t key = drive_mix(c.stream ^ drive_mix(i + 0x9e3779b9u));
    c.seed = key | 0x80000000u;
    c.back = ((i + c.stream) & 3u) == 0u ? 0.0f : 0.25f * float(1u + drive_mix(key ^ 0x85ebca6bu) % 48u);
    c.replay = 0u;
    c.priority_cap = 1.0f;
}

MP_INLINE void drive_curriculum_init(MP_THREAD DriveCurriculum& c, uint32_t stream) {
    c = DriveCurriculum{};
    c.stream = stream;
    drive_curriculum_fresh(c);
}

// Score only the action sampled by the current policy. Even a single failure
// costs more than the full progress and goal bonuses. The additional rate
// penalty distinguishes proposals when every proposal fails in some cases.
MP_INLINE DriveFeedback drive_curriculum_feedback(MP_THREAD const DriveWorld& root, uint32_t action) {
    const float start = root.a[0].x + DRIVE_REAR_TO_CENTER * cos(root.a[0].yaw);
    const float distance = max(1.0f, root.goal_x - start);
    uint32_t failures = 0u, goals = 0u;
    float gain = 0.0f, closest = DRIVE_CLEAR_MAX;
    for (uint32_t i = 0u; i < DRIVE_PLAN_SCENARIOS; ++i) {
        const DriveResult r = drive_plan_rollout(root, action, i);
        if (r.event == DRIVE_CRASH || r.event == DRIVE_OFFROAD) {
            ++failures;
            continue;
        }
        if (r.event == DRIVE_GOAL) ++goals;
        const bool stopped = r.event == DRIVE_LIVE && r.v < 0.05f;
        gain += clamp((r.x - start) / distance, 0.0f, 1.0f)
              - 0.25f * max(0.0f, 1.0f - r.min_clear) - (stopped ? 0.25f : 0.0f);
        closest = min(closest, r.min_clear);
    }
    const float n = float(DRIVE_PLAN_SCENARIOS);
    const float f = float(failures) / n, g = float(goals) / n;
    const float reward = gain / n + g - 3.0f * f - (failures ? 3.0f : 0.0f);

    // A failure flip outranks a goal flip, then consistent failures, then
    // near misses within a metre. Balanced splits get the highest priority.
    float difficulty = 0.4f * max(0.0f, 1.0f - closest);
    if (failures == DRIVE_PLAN_SCENARIOS) difficulty = 0.5f;
    else if (failures) difficulty = 0.8f + 0.8f * f * (1.0f - f);
    else if (goals && goals < DRIVE_PLAN_SCENARIOS) difficulty = 0.7f;
    return DriveFeedback{reward, f, g, difficulty};
}

MP_INLINE void drive_curriculum_next(MP_THREAD DriveCurriculum& c, float difficulty) {
    // Age the sorted list and discard stale cases. Reinsert a replay only
    // on fresh evidence of difficulty, at most at half its previous priority.
    const float threshold = 0.05f;
    for (uint32_t i = 0u; i < c.count; ++i) c.pool[i].priority *= 0.9375f;
    while (c.count && c.pool[c.count - 1u].priority < threshold) --c.count;
    const float p = min(c.priority_cap, difficulty);
    if (p >= threshold) {
        uint32_t at = 0u;
        while (at < c.count && c.pool[at].priority >= p) ++at;
        if (at < DRIVE_CURRICULUM_SLOTS) {
            if (c.count < DRIVE_CURRICULUM_SLOTS) ++c.count;
            for (uint32_t j = c.count - 1u; j > at; --j) c.pool[j] = c.pool[j - 1u];
            c.pool[at] = DriveCase{c.seed, c.back, p};
        }
    }

    // Reserve one episode in four for the hardest available case. Pop it
    // before play so a solved replay disappears without a second lookup.
    ++c.completed;
    if ((c.completed & 3u) == 3u && c.count) {
        c.seed = c.pool[0].seed;
        c.back = c.pool[0].back;
        c.replay = 1u;
        c.priority_cap = 0.5f * c.pool[0].priority;
        --c.count;
        for (uint32_t i = 0u; i < c.count; ++i) c.pool[i] = c.pool[i + 1u];
    } else {
        drive_curriculum_fresh(c);
    }
}

#endif
