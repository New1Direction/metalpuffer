// The conversation between the evaluator and a benchmark process. The evaluator writes one line
// and stops its own clock when the reply arrives, so nothing in this process can touch the timing.
//   run ARGS   ->  ok JSON     do the work described by ARGS
//   ping       ->  ok {}       do nothing, which shows what the conversation itself costs
//   (startup)  ->  ready JSON  facts about this process
// End of input ends the process.
#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef int (*lab_run)(const char *args, char *reply, size_t cap);

static int lab_serve(const char *facts, lab_run run) {
    static char line[4096], reply[65536];
    printf("ready %s\n", facts);
    fflush(stdout);
    while (fgets(line, sizeof line, stdin)) {
        line[strcspn(line, "\n")] = 0;
        if (!strcmp(line, "ping")) {
            puts("ok {}");
            fflush(stdout);
            continue;
        }
        if (strncmp(line, "run ", 4)) return 2;
        strcpy(reply, "{}");
        const int failed = run(line + 4, reply, sizeof reply);
        printf("%s %s\n", failed ? "failed" : "ok", reply);
        fflush(stdout);
        if (failed) return 1;
    }
    return 0;
}

// The integer after "key=" in a space-separated list, or a default.
static inline long lab_long(const char *args, const char *key, long missing) {
    const size_t n = strlen(key);
    for (const char *p = args; (p = strstr(p, key)); p += n)
        if ((p == args || p[-1] == ' ') && p[n] == '=') return strtol(p + n + 1, NULL, 10);
    return missing;
}

static inline int lab_is(const char *args, const char *key, const char *value) {
    const size_t n = strlen(key), v = strlen(value);
    for (const char *p = args; (p = strstr(p, key)); p += n)
        if ((p == args || p[-1] == ' ') && p[n] == '=')
            return !strncmp(p + n + 1, value, v) && (p[n + 1 + v] == 0 || p[n + 1 + v] == ' ');
    return 0;
}
