// FourRooms levels prepared before the rollout that will need them.
//
// Every FourRooms board shares the same walls. A level only chooses four
// gaps, a goal and a start. Keep those as a patch on the shared walls, so
// that starting the next game changes ten cells and not the whole board.
// mg::reset in envs/minigrid/levels.h stays the definition of a level.
// bench/learners/tests/warm.py compares the two byte for byte.
#pragma once
#ifndef __METAL_VERSION__
#include "../../envs/minigrid/levels.h"
#endif

namespace learners {
#ifndef __METAL_VERSION__
using ushort = mg::ushort;
using ulong = mg::ulong;
#endif

// The current level and the next seven of one game.
enum { LevelRing = 8 };

struct Level {
    ulong tag;      // the level's game seed plus one, or zero when empty
    mg::Random rng;     // the generator after the level is built
    ushort gaps[4], goal, start, dir, unused;
};

// A tag names one seed, lane and episode. A slot that holds a level of
// another policy, for example after an evolution round, never matches.
inline bool ready(MG_GLOBAL const Level& level, ulong seed) {
    return level.tag == seed+1;
}

// Same draws in the same order as mg::fourRooms, without a board.
inline int openCell(mg::Spec s, MG_GLOBAL Level& level) {
    for (int tries = 0; tries < 10001; ++tries) {
        int x = mg::draw(level.rng,0,s.w);
        int y = mg::draw(level.rng,0,s.h);
        int a = mg::idx(s,x,y);
        bool outside = x == 0 || y == 0 || x == s.w-1 || y == s.h-1;
        bool gap = a == level.gaps[0] || a == level.gaps[1] || a == level.gaps[2] || a == level.gaps[3];
        if (!outside && ((x != 9 && y != 9) || gap)) return a;
    }
    return -1;
}

// Leaves the slot empty if the bounded search for a cell runs out. The
// game then builds the level itself and reports the same error as before.
inline void prepare(mg::Spec s, MG_GLOBAL Level& level, ulong seed) {
    if (ready(level,seed)) return;
    level.tag = 0;
    mg::seed(level.rng,seed);
    level.gaps[0] = ushort(mg::idx(s,9,mg::draw(level.rng,1,9)));
    level.gaps[1] = ushort(mg::idx(s,mg::draw(level.rng,1,9),9));
    level.gaps[2] = ushort(mg::idx(s,mg::draw(level.rng,10,18),9));
    level.gaps[3] = ushort(mg::idx(s,9,mg::draw(level.rng,10,18)));
    int start = openCell(s,level);
    if (start < 0) return;
    level.start = ushort(start);
    level.dir = ushort(mg::draw(level.rng,0,4));
    for (int tries = 0; tries < 10001; ++tries) {
        int goal = openCell(s,level);
        if (goal < 0) return;
        if (goal == start) continue;
        level.goal = ushort(goal);
        level.tag = seed+1;
        return;
    }
}

// Both levels must be ready. Close the old gaps before opening the new
// ones, because a gap or a goal can be in the same cell in both levels.
inline void swapLevel(mg::Spec s, MG_GLOBAL mg::World& g, MG_GLOBAL const Level& old,
                      MG_GLOBAL const Level& next) {
    g.cells[old.goal] = mg::Empty;
    for (int i = 0; i < 4; ++i) g.cells[old.gaps[i]] = mg::tile(mg::Wall,mg::Grey);
    for (int i = 0; i < 4; ++i) g.cells[next.gaps[i]] = mg::Empty;
    g.cells[next.goal] = mg::tile(mg::Goal,mg::Green);
    g.rng = next.rng;
    g.x = next.start%s.w;
    g.y = next.start/s.w;
    g.dir = next.dir;
    // Nothing else in a FourRooms world ever changes.
    g.t = g.term = g.trunc = g.result = g.error = 0;
}
} // namespace learners
