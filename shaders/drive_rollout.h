// Included after drive.h and drive_plan.h. Both the PPO task and the futures
// kernels must execute the very same branch, including the first-event stop.
#ifndef METALPUFFER_DRIVE_ROLLOUT_H
#define METALPUFFER_DRIVE_ROLLOUT_H

struct DriveBranch {
    DriveWorld w;
    DriveScan scan;
    float start_x, effort, time, impact, last_accel;
    uint32_t hit;
};

// The caller has already copied the immutable snapshot into s.w.
MP_INLINE bool drive_branch_begin(MP_THREAD DriveBranch& s, uint32_t scenario) {
    if (scenario) drive_plan_response(s.w, scenario);
    s.w.min_clear = DRIVE_CLEAR_MAX;
    drive_scan(s.w, s.scan);
    s.start_x = s.scan.cx[0];
    s.effort = 0.0f; s.time = 0.0f; s.impact = 0.0f;
    s.last_accel = s.w.a[0].accel;
    s.hit = 0u;
    if (s.w.status != DRIVE_LIVE) return false;
    if (drive_touching(s.w, s.hit)) { s.w.status = DRIVE_CRASH; s.w.min_clear = 0.0f; return false; }
    return true;
}

MP_INLINE bool drive_branch_step(MP_THREAD DriveBranch& s, DriveAction act, DriveConfig cfg, uint32_t t) {
    const DriveAction u = (cfg.driver == DRIVE_HOLD || t < cfg.hold) ? act : drive_scripted(s.w, s.scan);
    const float steer = s.w.a[0].steer;
    const DriveTick r = drive_tick(s.w, s.scan, u);
    s.effort += fabs(s.w.a[0].accel - s.last_accel) + 20.0f * fabs(s.w.a[0].steer - steer);
    s.last_accel = s.w.a[0].accel;
    s.time += r.frac * DRIVE_DT;
    s.hit = r.hit; s.impact = r.impact;
    drive_scan(s.w, s.scan);
    return r.event == DRIVE_LIVE;
}

MP_INLINE DriveResult drive_branch_finish(MP_THREAD const DriveBranch& s, DriveAction act, uint32_t id, uint32_t steps) {
    const DriveActor e = s.w.a[0];
    DriveResult r = { id, s.w.status, steps, s.hit, s.time, s.scan.cx[0], s.scan.cy[0], e.yaw, e.v,
                      s.w.min_clear, s.impact, s.effort,
                      drive_score(s.w.status, s.scan.cx[0] - s.start_x, s.w.min_clear, s.effort),
                      act.accel, act.steer, drive_fingerprint(s.w) };
    return r;
}

MP_INLINE DriveResult drive_plan_rollout(MP_THREAD const DriveWorld& root, uint32_t action, uint32_t scenario) {
    DriveBranch state;
    state.w = root;
    const DriveAction act = drive_plan_action(action);
    const DriveConfig cfg = { DRIVE_PLAN_HOLD, DRIVE_SCRIPTED };
    uint32_t steps = 0u;
    bool live = drive_branch_begin(state, scenario);
    while (live && steps < DRIVE_PLAN_HORIZON) {
        live = drive_branch_step(state, act, cfg, steps);
        ++steps;
    }
    return drive_branch_finish(state, act, scenario, steps);
}
#endif
