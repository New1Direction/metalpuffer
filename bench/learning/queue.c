// Each process runs the original scorer on a four-lane group. An atomic
// counter assigns the next group as soon as a core is free. Processes have
// separate evaluator state and keep the exact global episode IDs.
#define _DARWIN_C_SOURCE
#include "shard_entry.c"
#include <stdatomic.h>
#include <errno.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

static int work(atomic_uint* next, unsigned groups, int argc, char** argv) {
    char lane[32], stride[32];
    snprintf(stride, sizeof(stride), "%u", groups);
    argv[1] = lane;
    argv[2] = stride;
    for (;;) {
        unsigned j = atomic_fetch_add_explicit(next, 1, memory_order_relaxed);
        if (j >= groups) return 0;
        snprintf(lane, sizeof(lane), "%u", j);
        int rc = score_groups(argc, argv);
        if (rc) return rc;
    }
}

int main(int argc, char** argv) {
    if (argc != 9) return 2;
    int workers = atoi(argv[2]), episodes = atoi(argv[3]);
    if (workers < 1 || workers > 32 || episodes < 4 || episodes%4) return 2;
    atomic_uint* next = mmap(NULL, sizeof(*next), PROT_READ|PROT_WRITE, MAP_SHARED|MAP_ANON, -1, 0);
    if (next == MAP_FAILED) return 2;
    atomic_init(next, 0u);
    if (!atomic_is_lock_free(next)) return 2;
    int started = 0, rc = 0;
    for (int i=0; i<workers; ++i) {
        pid_t pid = fork();
        if (pid == -1) { rc = 3; break; }
        if (!pid) {
            int r = work(next, (unsigned)episodes/4, argc, argv);
            if (fflush(stdout)) r = 4;
            _exit(r);
        }
        started++;
    }
    while (started) {
        int result;
        pid_t p = wait(&result);
        if (p < 0 && errno == EINTR) continue;
        if (p < 0) return 4;
        if (!WIFEXITED(result) || WEXITSTATUS(result)) rc = 4;
        --started;
    }
    munmap(next, sizeof(*next));
    return rc;
}
