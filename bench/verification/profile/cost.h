// Included only in the generated measurement binaries, never in the scorer.
#pragma once
#include <stdint.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint64_t wall, cpu, live, slots;
    uint64_t calls[3], samples[3], ticks[3], control[3];
} Cost;
extern Cost cost;
static inline uint64_t wall_tick(void) { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW); }
static inline uint64_t cpu_tick(void) { return clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID); }

#ifdef MATH_TRACE
enum { CAP = 8192, REPEATS = 32 };
// One contiguous triplet every 509 draws, retaining the exp(0) calls.
// For sin/cos, take every eighth argument including the first.
#define DEFINE_TAP(fn,T,i,period,block) \
    static T args_##fn[CAP], results_##fn[CAP], replay_##fn[CAP]; \
    static inline T tap_##fn(T a) { \
        T v = fn(a); \
        if (cost.calls[i]++ % (period) < (block) && cost.samples[i] < CAP) { \
            unsigned j = cost.samples[i]++; \
            args_##fn[j] = a; results_##fn[j] = v; \
        } \
        return v; \
    } \
    static __attribute__((noinline)) void run_##fn(void) { \
        size_t n = cost.samples[i]; \
        if (!n) return; \
        uint64_t t = cpu_tick(); \
        for (unsigned j=0; j<REPEATS; ++j) { \
            for (unsigned k=0; k<n; ++k) replay_##fn[k] = args_##fn[k]; \
            __asm__ volatile("" ::: "memory"); \
        } \
        cost.control[i] = cpu_tick()-t; \
        t = cpu_tick(); \
        for (unsigned j=0; j<REPEATS; ++j) { \
            for (unsigned k=0; k<n; ++k) replay_##fn[k] = fn(args_##fn[k]); \
            __asm__ volatile("" ::: "memory"); \
        } \
        cost.ticks[i] = cpu_tick()-t; \
        if (memcmp(replay_##fn,results_##fn,n*sizeof(T))) abort(); \
    }

#ifdef MATH_ENV
DEFINE_TAP(sinf,float,1,8,1)
DEFINE_TAP(cosf,float,2,8,1)
void finish_trig(void) { run_sinf(); run_cosf(); }
#else
DEFINE_TAP(exp,double,0,509*3,3)
void finish_trig(void);
#endif
#endif
