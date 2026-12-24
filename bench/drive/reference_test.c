/* Portable checks of the CPU reference on its own. Needs only a C11 compiler:
 *   cc -std=c11 -O2 bench/drive/reference_test.c src/drive/reference.c -lm -o reference_test */
#include <stdio.h>
#include "../../src/drive/reference.h"

static int failed;
static void check(int ok, const char* what, double got) {
    printf("%s  reference: %s (%.6f)\n", ok ? "PASS" : "FAIL", what, got);
    failed += !ok;
}
static DriveWorld scene(float gap) {
    DriveWorld w = { .actors = 2, .lanes = 2, .goal_x = 1e6f, .min_clear = DRIVE_CLEAR_MAX };
    w.a[0] = (DriveActor){ .x = -DRIVE_REAR_TO_CENTER, .v = 12, .v_des = 13, .headway = 1 };
    w.a[1] = (DriveActor){ .x = gap + 4.5f - DRIVE_REAR_TO_CENTER, .v_des = 1, .headway = 1, .id = 1, .kind = DRIVE_PARKED };
    return w;
}
int main(void) {
    const DriveConfig held = { 4, DRIVE_HOLD };
    DriveWorld w = scene(12);
    RefResult r;
    drive_ref_f64(&w, (DriveAction){ 0, 0 }, held, 60, &r, 0);
    check(r.event == DRIVE_CRASH && r.steps == 20 && fabs(r.time - 1) < 1e-4, "coasting 12 m at 12 m/s is contact at 1 s", r.time);
    drive_ref_f64(&w, (DriveAction){ -1, 0 }, held, 60, &r, 0);
    check(r.event == DRIVE_LIVE && r.v == 0 && fabs(r.x - 9) < 1e-5, "braking at 8 m/s^2 stops in 9 m", r.x);
    w = scene(8.99f);
    drive_ref_f64(&w, (DriveAction){ -1, 0 }, held, 60, &r, 0);
    check(r.event == DRIVE_CRASH && r.impact < 0.5, "an 8.99 m gap is just too short, at walking pace", r.impact);
    w = scene(100);
    RefTrace path[61];
    drive_ref_f64(&w, (DriveAction){ 0, 1 }, held, 60, &r, path);
    check(r.event == DRIVE_OFFROAD && r.y < 5.75, "a held full turn leaves the road by a corner first", r.y);
    check(fabs((path[12].yaw - path[8].yaw) / 0.2 - 0.5) < 1e-6, "12 m/s at 6 m/s^2 sideways turns at 0.5 rad/s", (path[12].yaw - path[8].yaw) / 0.2);
    /* Two bodies crossing at a right angle graze 0.3 ms into the tick, before the first sample. */
    w = scene(100);
    w.a[1] = (DriveActor){ .x = 2.25f + 0.9f + 0.00365f, .y = 0.9f + 2.25f - DRIVE_REAR_TO_CENTER - 0.00355f, .yaw = 1.5707963f, .v = 12, .v_des = 1, .headway = 1, .id = 1, .kind = DRIVE_PARKED };
    drive_ref_f64(&w, (DriveAction){ 0, 0 }, held, 1, &r, 0);
    check(r.event == DRIVE_CRASH && r.time < 0.0005, "a graze before the first sample is still contact", r.time);
    return failed != 0;
}
