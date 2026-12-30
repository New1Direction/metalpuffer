// One decision at a stopped car. Include after drive.h on both the host and GPU.
#ifndef METALPUFFER_DRIVE_PLAN_H
#define METALPUFFER_DRIVE_PLAN_H

#define DRIVE_PLAN_ACTIONS 24u
#define DRIVE_PLAN_OBS 32u
#define DRIVE_PLAN_SCENARIOS 25u
#define DRIVE_PLAN_HOLD 4u
#define DRIVE_PLAN_HORIZON 60u

// Move the whole passing lane before the approach so the reaction queues and
// applied accelerations at the pause come from the actual traffic history.
MP_INLINE void drive_plan_root(MP_THREAD DriveWorld& w, uint32_t seed, float back) {
    drive_spawn(w, DRIVE_STOPPED_LEAD_TRAFFIC, seed, 0u, DRIVE_COAST);
    for (uint32_t i = 1u; i < w.actors; ++i)
        if (w.a[i].lane != w.a[0].lane) w.a[i].x -= back;
    const DriveAction coast = { 0.0f, 0.0f };
    for (uint32_t t = 0u; t < 40u && w.status == DRIVE_LIVE; ++t) {
        DriveScan q;
        drive_scan(w, q);
        drive_tick(w, q, coast);
    }
}

// Return the array index, or zero if there is no eligible traffic. Array
// order never settles ties. Every car is parallel at this decision point.
MP_INLINE uint32_t drive_plan_closest(MP_THREAD const DriveWorld& w, uint32_t used, bool adjacent) {
    uint32_t best = 0u;
    float distance = 0.0f;
    for (uint32_t i = 1u; i < w.actors; ++i) {
        MP_THREAD const DriveActor& a = w.a[i];
        if (a.kind != DRIVE_TRAFFIC || (used & (1u << i)) || (adjacent && a.lane == w.a[0].lane)) continue;
        const float dx = a.x - w.a[0].x, dy = a.y - w.a[0].y;
        const float d = dx * dx + dy * dy;
        if (!best || d < distance || (d == distance && a.id < w.a[best].id)) {
            best = i;
            distance = d;
        }
    }
    return best;
}

MP_INLINE uint32_t drive_plan_neighbor(MP_THREAD const DriveWorld& w) {
    return drive_plan_closest(w, 0u, true);
}

// Apply once to a fresh copy of the root. Match bench/drive/responses:
// unchanged first, then the 5 x 5 grid without its centre, then 4 x 4
// held-out midpoints. Change preferences only, leaving queued decisions intact.
MP_INLINE void drive_plan_response(MP_THREAD DriveWorld& w, uint32_t scenario) {
    if (scenario == 0u || scenario >= DRIVE_PLAN_SCENARIOS + 16u) return;
    const uint32_t i = drive_plan_neighbor(w);
    if (!i) return;
    const bool midpoint = scenario >= DRIVE_PLAN_SCENARIOS;
    const uint32_t side = midpoint ? 4u : 5u;
    const uint32_t cell = midpoint ? scenario - DRIVE_PLAN_SCENARIOS : (scenario <= 12u ? scenario - 1u : scenario);
    w.a[i].headway = float((midpoint ? 55u : 40u) + 30u * (cell / side)) / 100.0f;
    w.a[i].v_des += float(2u * (cell % side)) - float(side - 1u);
}

// Start with the three straight baselines. The parked car is in the right
// lane, so all passing attempts turn left. Sample near the scripted driver's
// lane-change threshold and near full lock, with finer braking steps where
// slowing down can buy enough time to clear the parked car.
MP_INLINE DriveAction drive_plan_action(uint32_t id) {
    DriveAction u = { -1.0f, 0.0f };
    if (id == 1u) u.accel = 0.0f;
    if (id == 2u) u.accel = -0.2f;
    if (id >= 3u && id < DRIVE_PLAN_ACTIONS) {
        const float brakes[7] = { 0.0f, 0.2f, 0.4f, 0.55f, 0.7f, 0.85f, 1.0f };
        const float turns[3] = { 0.57f, 0.9f, 1.0f };
        u.accel = -brakes[(id - 3u) / 3u];
        u.steer = turns[(id - 3u) % 3u];
    }
    return u;
}

// The ego and parked car start every decision in the same state. Encode the
// six moving neighbors, nearest first, then the passing lane's front and rear
// bumper gaps at 0, 1, 2 and 3 seconds if everyone coasts. Use only observable
// motion, never the seed, placement parameter or a future driver's preference.
MP_INLINE void drive_plan_obs(MP_THREAD const DriveWorld& w, MP_THREAD float* obs) {
    for (uint32_t i = 0u; i < 24u; ++i) obs[i] = 0.0f;
    for (uint32_t i = 24u; i < DRIVE_PLAN_OBS; ++i) obs[i] = 1.0f;
    uint32_t used = 0u;
    for (uint32_t k = 0u; k < 6u; ++k) {
        const uint32_t i = drive_plan_closest(w, used, false);
        if (!i) break;
        used |= 1u << i;
        MP_THREAD const DriveActor& a = w.a[i];
        const float dx = a.x - w.a[0].x, dy = a.y - w.a[0].y, dv = a.v - w.a[0].v;
        obs[4u * k] = clamp(dx / 64.0f, -1.0f, 1.0f);
        obs[4u * k + 1u] = dy / DRIVE_LANE;
        obs[4u * k + 2u] = clamp(dv / 4.0f, -1.0f, 1.0f);
        obs[4u * k + 3u] = a.accel / DRIVE_BRAKE;
        if (a.lane == w.a[0].lane) continue;
        for (uint32_t t = 0u; t < 4u; ++t) {
            const float x = dx + dv * float(t);
            const uint32_t j = 24u + 2u * t + (x < 0.0f ? 1u : 0u);
            obs[j] = min(obs[j], (fabs(x) - 2.0f * DRIVE_HALF_LENGTH) / 20.0f);
        }
    }
}

#endif
