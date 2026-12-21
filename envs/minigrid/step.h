#pragma once
#ifndef __METAL_VERSION__
#include "levels.h"
#endif

namespace mg {

inline void moveObstacles(Spec s, MG_GLOBAL World& g) {
    for (int i = 0; i < 4; ++i) {
        int a = g.balls[i];
        if (a < 0) { g.error = 7; return; }
        // The old position is occupied during the rejection sampling.
        int b = place(s,g,tile(Ball,Blue),a%s.w-1,a/s.w-1,3,3,-1,false,101,true);
        if (b >= 0) {
            g.cells[a] = Empty;
            g.balls[i] = b;
        }
    }
}

// No automatic reset and no artificial step at the episode boundary.
// Callers observe both flags and the final board before resetting.
inline void step(Spec s, MG_GLOBAL World& g, int action) {
    if (g.error || g.term || g.trunc || uint(action) >= uint(s.actions)) {
        g.error = 8;
        return;
    }
    int a = front(s,g);
    if (uint(a) >= uint(s.w*s.h)) { g.error = 9; return; }
    ++g.t;
    g.trunc = g.t >= s.limit;
    g.result = 0;
    bool hazard = false;
    if (s.task == DynamicObstacles) {
        int before = kind(g.cells[a]);
        hazard = action == Forward && before != Empty && before != Goal;
        moveObstacles(s,g);
    }
    if (s.task == Memory && action == Pickup) action = Toggle;
    bool red = s.task == RedBlueDoors && state(g.cells[g.p]) == Open;
    bool blue = s.task == RedBlueDoors && state(g.cells[g.q]) == Open;
    int held = g.carried;
    ushort obj = g.cells[a];
    int type = kind(obj);
    switch (action) {
    case Left:  g.dir = (g.dir+3) & 3; break;
    case Right: g.dir = (g.dir+1) & 3; break;
    case Forward:
        if (walkable(obj)) {
            g.x += dx(g.dir);
            g.y += dy(g.dir);
        }
        if (type == Goal || type == Lava) {
            g.term = 1;
            g.result = type == Goal;
        }
        break;
    case Pickup:
        if (!held && type >= Key && type <= Box) {
            g.carried = obj;
            g.cells[a] = Empty;
        }
        break;
    case Drop:
        if (held && type == Empty) {
            g.cells[a] = ushort(held);
            g.carried = 0;
        }
        break;
    case Toggle:
        if (type == Door) {
            bool valid = state(obj) != Locked || held == tile(Key,color(obj));
            if (valid) g.cells[a] = tile(Door,color(obj),state(obj) == Open ? Closed : Open);
        } else if (type == Box) {
            int contents = obj >> 9;
            g.cells[a] = contents ? tile(Key,contents-1) : ushort(Empty);
        }
        break;
    }
    switch (s.task) {
    case DynamicObstacles:
        if (hazard) { g.term = 1; g.result = -1; }
        break;
    case KeyCorridor: case ObstructedMaze:
        if (action == Pickup && g.carried == g.target) g.term = g.result = 1;
        break;
    case Memory: {
        int pos = idx(s,g.x,g.y);
        if (pos == g.p || pos == g.q) { g.term = 1; g.result = pos == g.p; }
        break;
    }
    case Unlock:
        if (action == Toggle && state(g.cells[g.p]) == Open) g.term = g.result = 1;
        break;
    case Fetch:
        if (g.carried) { g.term = 1; g.result = g.carried == g.target; }
        break;
    case PutNear:
        if (action == Pickup && g.carried && g.carried != g.target) g.term = 1;
        if (action == Drop && held) {
            g.term = 1;
            g.result = !g.carried && nearCell(s,a,g.p);
        }
        break;
    case RedBlueDoors:
        if (state(g.cells[g.q]) == Open) {
            g.term = 1;
            g.result = red;
        } else if (blue && state(g.cells[g.p]) == Open) g.term = 1;
        break;
    }
}
} // namespace mg
