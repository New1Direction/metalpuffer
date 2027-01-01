// Only include in translation units which own a complete upstream C game.
#pragma once
#include <assert.h>
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// Use the same generator as the Linux trainer, including on macOS.
// See ../cross-platform/reference/squared_ref.c for the bit selection.
_Static_assert(UINT_MAX == 4294967295u && RAND_MAX == 2147483647, "expected a 32-bit unsigned and 31-bit rand_r");
#ifndef __GLIBC__
static inline int ocean_rand_r(unsigned *seed) {
    unsigned result = 0;
    for (int i = 0; i < 3; ++i) {
        *seed = *seed * 1103515245u + 12345u;
        result = (result << 10) | ((*seed >> 16) & (i ? 1023u : 2047u));
    }
    return (int)result;
}
#define rand_r ocean_rand_r
#endif

#define OCEAN_STRING_(x) #x
#define OCEAN_STRING(x) OCEAN_STRING_(x)
#define OCEAN_GAME_HEADER(g) OCEAN_STRING(g/g.h)
#include OCEAN_GAME_HEADER(GAME)
#undef rand_r

#ifdef MAX_DRONES
#define GROUP_SIZE 64
#else
#define GROUP_SIZE 1
#endif

// The build generates this list from the upstream [env] options.
static Dict ocean_config(void) {
    Dict kwargs = {0};
#include "kwargs.h"
    return kwargs;
}
