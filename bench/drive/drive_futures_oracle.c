/*
 * MetalPuffer Drive | portable, exact, independent 1-D branching fixture.
 * cc -std=c11 -O2 -Wall -Wextra -pedantic drive_futures_oracle.c -o drive-oracle
 * ./drive-oracle
 * ./drive-oracle --csv inspect > expected.csv
 * ./drive-oracle --check plan actual-plan.csv
 *
 * A test of fork indexing, integration, first contact, early exits and reduction.
 * The candidate implementation must generate its own rows from its compute path.
 * This program has no simulator, renderer, policy or Apple dependencies.
 * No safety, performance or full-physics inference can be made from the results.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 10000, SIDE = 100, H = 60, GAP = 104001 };
enum Mode { INSPECT, PLAN };
static const char header[] =
    "id,candidate,scenario,steps,hit,ego_x,lead_x,ego_v,lead_v,min_gap";
static const char *name(enum Mode m) { return m == INSPECT ? "inspect" : "plan"; }

typedef struct {
    int id, candidate, scenario, steps, hit, ego_x, lead_x, ego_v, lead_v, min_gap;
} Row;
typedef struct { int hits; int64_t progress; } Group;
typedef struct {
    int hits;
    int64_t steps, ego_x, lead_x, min_gap;
    int winner, winner_hits;
    int64_t winner_progress;
} Totals;

/* Position is in 1/8000 m, velocity in position units per 50 ms tick.
 * A command of 1 means braking at 0.1 m/s^2, hence a decrement of 2.
 * x coordinates refer to ego front and leader rear. Zero gap is contact.
 * A half-grid offset at t=0 keeps the contact predicate off the tie boundary.
 */
static int slow(int v, int command) {
    int next = v - 2 * command;
    return next > 0 ? next : 0;
}
static Row simulate(enum Mode m, int id) {
    const int c = m == INSPECT ? id : id / SIDE;
    const int s = m == INSPECT ? 0 : id % SIDE;
    Row r = {id, c, s, 0, 0, 0, GAP, 8000, 4800, GAP};
    for (int t = 0; t < H; ++t) {
        int a, b;
        if (m == INSPECT) {
            /* All 100 x 100 two-phase brake schedules, one fixed lead car. */
            a = (t < 10 ? c / SIDE : c % SIDE) + 1;
            b = 40;
        } else {
            /* 100 ego programs x the very same 100 lead behaviors for each. */
            a = t < 2 * (c / 10) ? 0 : 10 * (1 + c % 10);
            b = t < 2 * (s / 10) ? 0 : 10 * (1 + s % 10);
        }
        r.ego_v = slow(r.ego_v, a);
        r.lead_v = slow(r.lead_v, b);
        r.ego_x += r.ego_v;
        r.lead_x += r.lead_v;
        r.steps = t + 1;
        int gap = r.lead_x - r.ego_x;
        if (gap < r.min_gap) r.min_gap = gap;
        if (gap <= 0) { r.hit = 1; break; }
    }
    return r;
}

/* Compare canonical rows exactly, accepting LF, CRLF and a missing last EOL.
 * No permissive number conversion, missing IDs, duplicates or trailing records.
 */
static int match_line(FILE *in, const char *expected, int line) {
    size_t i = 0;
    for (;;) {
        int ch = fgetc(in);
        if (ch == '\r') {
            ch = fgetc(in);
            if (ch != '\n') {
                fprintf(stderr, "line %d: expected CRLF after CR\n", line);
                return 0;
            }
        }
        if (ch == '\n' || ch == EOF) {
            if (!ferror(in) && expected[i] == '\0') return 1;
            fprintf(stderr, "line %d short or unreadable. Expected %s\n", line, expected);
            return 0;
        }
        if (ch != (unsigned char)expected[i] || expected[i] == '\0') {
            fprintf(stderr, "line %d, column %zu differs. Expected %s\n", line, i+1, expected);
            return 0;
        }
        ++i;
    }
}

/* Fixture tie order: fewest hits, greatest summed ego progress, lowest ID.
 * Equal group sizes make sums equivalent to means. This is a test reducer.
 */
static int run(enum Mode m, int emit, FILE *in, Totals *total) {
    Totals t = {0};
    const int width = m == INSPECT ? 1 : SIDE;
    Group group = {0};
    char buf[192];
    if (in && !match_line(in, header, 1)) return 0;
    if (emit && puts(header) == EOF) return 0;
    for (int i = 0; i < N; ++i) {
        Row r = simulate(m, i);
        if (emit || in) {
            int k = snprintf(buf, sizeof buf, "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",
                r.id, r.candidate, r.scenario, r.steps, r.hit, r.ego_x, r.lead_x,
                r.ego_v, r.lead_v, r.min_gap);
            if (k < 0 || (size_t)k >= sizeof buf) return 0;
            if (emit && puts(buf) == EOF) return 0;
            if (in && !match_line(in, buf, i+2)) return 0;
        }
        t.steps += r.steps;
        t.hits += r.hit;
        t.ego_x += r.ego_x;
        t.lead_x += r.lead_x;
        t.min_gap += r.min_gap;
        group.hits += r.hit;
        group.progress += r.ego_x;
        if ((i + 1) % width == 0) {
            if (r.candidate == 0 || group.hits < t.winner_hits ||
                (group.hits == t.winner_hits && group.progress > t.winner_progress)) {
                t.winner = r.candidate;
                t.winner_hits = group.hits;
                t.winner_progress = group.progress;
            }
            group = (Group){0};
        }
    }
    if (in && (fgetc(in) != EOF || ferror(in))) {
        fprintf(stderr, "unexpected data or read error after %d rows\n", N);
        return 0;
    }
    *total = t;
    return 1;
}

static void report(enum Mode m, const Totals *t) {
    printf("%s n=%d steps=%" PRId64 " hits=%d survived=%d sum_ego_x=%" PRId64
           " sum_lead_x=%" PRId64 " sum_min_gap=%" PRId64
           " winner=%d winner_hits=%d winner_progress=%" PRId64 "\n",
           name(m), N, t->steps, t->hits, N - t->hits, t->ego_x, t->lead_x,
           t->min_gap, t->winner, t->winner_hits, t->winner_progress);
}
int main(int argc, char **argv) {
    Totals t;
    if (argc == 1) {
        for (int i = 0; i < 2; ++i) {
            enum Mode m = i == 0 ? INSPECT : PLAN;
            if (!run(m, 0, NULL, &t)) return 1;
            report(m, &t);
        }
        return fflush(stdout) == 0 ? 0 : 1;
    }
    int emit = argc == 3 && strcmp(argv[1], "--csv") == 0;
    int check = argc == 4 && strcmp(argv[1], "--check") == 0;
    if (!(emit || check) || (strcmp(argv[2], "inspect") && strcmp(argv[2], "plan"))) {
        fprintf(stderr, "usage: %s [--csv inspect|plan | --check inspect|plan output.csv]\n", argv[0]);
        return 2;
    }
    enum Mode m = !strcmp(argv[2], "inspect") ? INSPECT : PLAN;
    FILE *in = check ? fopen(argv[3], "rb") : NULL;
    if (check && !in) { perror(argv[3]); return 2; }
    int ok = run(m, emit, in, &t);
    if (in && fclose(in)) ok = 0;
    if (!ok) return 1;
    if (check) {
        report(m, &t);
        puts("PASS: header and all 10000 result rows match the reference.");
    }
    return fflush(stdout) == 0 ? 0 : 1;
}
