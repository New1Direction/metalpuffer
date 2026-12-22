#ifndef V_PROBE
#define V_PROBE
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include <math.h>
enum Piece {ARGS, INIT, LOAD, RESET, OBS, FORWARD, SAMPLE, ENV, FINISH, REPORT, CSV, RELEASE,
            ENC, PROJ, REC, HEAD, EXP_TIME, EXP_N, PADDED, ACTIVE, NF, NT, TOTAL};
typedef struct { uint64_t begin, end, slots[TOTAL], groups; } Profile;
extern Profile pm;
static inline uint64_t stamp(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
#define BEGIN_P uint64_t prev_p = stamp()
#define SEG_P(k) do {uint64_t now = stamp(); pm.slots[k] += now-prev_p; prev_p = now;} while(0)
#define expf(x) (pm.slots[NF]++, expf(x))
#define tanhf(x) (pm.slots[NT]++, tanhf(x))
#endif
