// Portable state and geometry for the Farama task registry. See NOTICE.md.
#pragma once
#ifndef __METAL_VERSION__
#include "random.h"
#endif
namespace mg {
enum Task {
    Empty5, Empty8, Empty16, DoorKey, FourRooms, KeyCorridor, SimpleCrossing,
    LavaGap, DynamicObstacles, MultiRoom, Memory, Unlock, Fetch, PutNear,
    RedBlueDoors, ObstructedMaze, Tasks
};
struct Spec {
    int task, w, h, limit, actions, transparent;
};
#ifndef __METAL_VERSION__
struct Entry { const char* name; const char* upstream; Spec spec; };
inline constexpr Entry registry[Tasks] = {
    {"empty-5x5", "Empty-5x5",             {Empty5,             5,  5,  100, 7, 1}},
    {"empty-8x8", "Empty-8x8",             {Empty8,             8,  8,  256, 7, 1}},
    {"empty-16x16", "Empty-16x16",         {Empty16,           16, 16, 1024, 7, 1}},
    {"doorkey-8x8", "DoorKey-8x8",         {DoorKey,            8,  8,  640, 7, 0}},
    {"fourrooms", "FourRooms",            {FourRooms,         19, 19,  100, 7, 0}},
    {"keycorridor", "KeyCorridorS3R3",    {KeyCorridor,        7,  7,  270, 7, 0}},
    {"simplecrossing", "SimpleCrossingS9N1", {SimpleCrossing,   9,  9,  324, 7, 0}},
    {"lavagap", "LavaGapS7",              {LavaGap,            7,  7,  196, 7, 0}},
    {"dynamicobstacles", "Dynamic-Obstacles-8x8", {DynamicObstacles, 8, 8, 256, 3, 1}},
    {"multiroom", "MultiRoom-N2-S4",      {MultiRoom,         25, 25,   40, 7, 0}},
    {"memory", "MemoryS9",                {Memory,             9,  9,  405, 7, 0}},
    {"unlock", "Unlock",                  {Unlock,            11,  6,  288, 7, 0}},
    {"fetch", "Fetch-8x8-N3",             {Fetch,              8,  8,  320, 7, 1}},
    {"putnear", "PutNear-6x6-N2",         {PutNear,            6,  6,   30, 7, 1}},
    {"redbluedoors", "RedBlueDoors-8x8",  {RedBlueDoors,      16,  8, 1280, 7, 0}},
    {"obstructedmaze", "ObstructedMaze-1Dlhb", {ObstructedMaze, 11, 6, 288, 7, 0}},
};
#endif

enum Kind { Unseen, Empty, Wall, Floor, Door, Key, Ball, Box, Goal, Lava, Agent };
enum Color { Red, Green, Blue, Purple, Yellow, Grey };
enum Action { Left, Right, Forward, Pickup, Drop, Toggle, Done };
enum { Open, Closed, Locked };
enum { MaxCells = 625, View = 7, MaxLimit = 1280 };

// Bits 0..8 are the three observation channels. Higher bits are private
// (the color+1 of a key inside a box) and must never enter an observation.
inline ushort tile(int type, int color = Red, int state = 0) {
    return ushort(type | (color << 4) | (state << 7));
}
inline int kind(int t) { return t & 15; }
inline int color(int t) { return (t >> 4) & 7; }
inline int state(int t) { return (t >> 7) & 3; }
inline ushort symbol(int t) { return ushort(t & 511); }
inline bool opaque(int t) { return kind(t) == Wall || (kind(t) == Door && state(t) != Open); }
inline bool walkable(int t) {
    int type = kind(t);
    return type == Empty || type == Goal || type == Lava || type == Floor ||
           (type == Door && state(t) == Open);
}
inline int dx(int d) { return (d == 0) - (d == 2); }
inline int dy(int d) { return (d == 1) - (d == 3); }
inline int idx(Spec s, int x, int y) { return y*s.w + x; }
inline int mag(int v) { return v < 0 ? -v : v; }
inline bool nearCell(Spec s, int a, int b) {
    return mag(a%s.w - b%s.w) <= 1 && mag(a/s.w - b/s.w) <= 1;
}

struct World {
    Random rng;
    int x, y, dir, t;
    int carried, term, trunc, result; // +1 success, -1 collision, 0 otherwise
    int target, other, syntax;       // mission arguments, never private coordinates
    int p, q, balls[4];             // task-specific state
    int error;
    ushort cells[MaxCells];
};
inline int front(Spec s, MG_GLOBAL const World& g) {
    return idx(s, g.x + dx(g.dir), g.y + dy(g.dir));
}
inline ushort at(Spec s, MG_GLOBAL const World& g, int x, int y) {
    if (uint(x) >= uint(s.w) || uint(y) >= uint(s.h)) return tile(Wall, Grey);
    return g.cells[idx(s,x,y)];
}

#ifndef __METAL_VERSION__
// The reference uses Python doubles. Compute the small table once in
// double and round once at the FP32 interface (Metal has no double).
inline double successReward(Spec s, int t) {
    volatile double cost = 0.9 * (double(t) / double(s.limit));
    return 1.0 - cost;
}
#endif
} // namespace mg
