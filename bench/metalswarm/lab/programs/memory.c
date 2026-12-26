// CPU memory traffic by working set. Every byte read enters a checksum that the evaluator
// predicts, so skipped work shows up as a wrong answer.
//   run bytes=N passes=N threads=N op=read|copy
#include <pthread.h>
#include <stdint.h>
#include <sys/mman.h>

#include "lab_host.h"

enum { MOST = 64 };
typedef uint64_t v8 __attribute__((vector_size(64)));
typedef struct { v8 *from, *to; size_t n; long passes; int copy; uint64_t sum; } job;

static char *memory;
static size_t have;

static void *work(void *arg) {
    job *j = arg;
    v8 a = {0}, b = {0}, c = {0}, d = {0};
    for (long p = 0; p < j->passes; ++p) {
        if (j->copy) {
            for (size_t i = 0; i < j->n; ++i) j->to[i] = j->from[i];
            __asm__ volatile("" ::: "memory");  // a repeated copy must not be merged into one
        } else {
            for (size_t i = 0; i < j->n; i += 4) a += j->from[i], b += j->from[i + 1], c += j->from[i + 2], d += j->from[i + 3];
            __asm__ volatile("" ::: "memory");
        }
    }
    if (j->copy) for (size_t i = 0; i < j->n; ++i) a += j->to[i];
    a += b + c + d;
    for (int i = 0; i < 8; ++i) j->sum += a[i];
    return NULL;
}

static int run(const char *args, char *reply, size_t cap) {
    const size_t bytes = (size_t)lab_long(args, "bytes", 1 << 20);
    const long threads = lab_long(args, "threads", 1), passes = lab_long(args, "passes", 1);
    const int copy = lab_is(args, "op", "copy");
    if (threads < 1 || threads > MOST || bytes % (size_t)(threads * 512)) return 1;
    const size_t need = bytes * 2;
    if (need > have) {
        if (memory) munmap(memory, have);
        memory = mmap(NULL, need, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (memory == MAP_FAILED) return 1;
        have = need;
        for (size_t i = 0; i < need / 8; ++i) ((uint64_t *)memory)[i] = i;  // also touches every page
    }
    if (copy) memset(memory + bytes, 0, bytes);
    job jobs[MOST];
    pthread_t id[MOST];
    const size_t each = bytes / (size_t)threads / sizeof(v8);
    for (long t = 0; t < threads; ++t) {
        jobs[t] = (job){(v8 *)memory + t * (long)each, (v8 *)(memory + bytes) + t * (long)each, each, passes, copy, 0};
        if (t && pthread_create(&id[t], NULL, work, &jobs[t])) return 1;
    }
    work(&jobs[0]);
    uint64_t sum = jobs[0].sum;
    for (long t = 1; t < threads; ++t) pthread_join(id[t], NULL), sum += jobs[t].sum;
    snprintf(reply, cap, "{\"work\": %zu, \"sum\": %llu}", bytes * (size_t)passes, (unsigned long long)sum);
    return 0;
}

int main(void) { return lab_serve("{}", run); }
