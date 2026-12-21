// Procedural generators for the concrete Farama registrations in grid.h.
// All coordinates are in cells. Sampling order is part of seeded parity.
#pragma once
#ifndef __METAL_VERSION__
#include "grid.h"
#endif
namespace mg {

inline int drawColor(MG_GLOBAL Random& r) {
    int i = draw(r,0,6); // sorted names, distinct from symbol order
    return i == 0 ? Blue : i == 1 ? Green : i == 2 ? Grey :
           i == 3 ? Purple : i == 4 ? Red : Yellow;
}

inline void rect(Spec s, MG_GLOBAL World& g, int x, int y, int w, int h) {
    ushort wall = tile(Wall, Grey);
    for (int a = x; a < x+w; ++a) {
        g.cells[idx(s,a,y)] = wall;
        g.cells[idx(s,a,y+h-1)] = wall;
    }
    for (int b = y+1; b < y+h-1; ++b) {
        g.cells[idx(s,x,b)] = wall;
        g.cells[idx(s,x+w-1,b)] = wall;
    }
}

// Bounded rejections fail the run visibly. Moving obstacles alone may stay
// in their original positions on exhaustion, as in DynamicObstaclesEnv.
inline int place(Spec s, MG_GLOBAL World& g, ushort obj, int x0, int y0, int w, int h,
                 int avoid = -1, bool inRoom = false, int attempts = 10001,
                 bool moving = false) {
    if (x0 < 0) x0 = 0;
    if (y0 < 0) y0 = 0;
    int x1 = x0+w < s.w ? x0+w : s.w;
    int y1 = y0+h < s.h ? y0+h : s.h;
    for (int tries = 0; tries < attempts; ++tries) {
        int x = draw(g.rng,x0,x1);
        int y = draw(g.rng,y0,y1);
        int a = idx(s,x,y);
        if (g.cells[a] != Empty || (g.x == x && g.y == y)) continue;
        if (inRoom && mag(g.x-x) + mag(g.y-y) < 2) continue;
        if (avoid >= 0 && nearCell(s,a,avoid)) continue;
        g.cells[a] = obj;
        return a;
    }
    if (!moving) g.error = 1;
    return -1;
}

inline void start(Spec s, MG_GLOBAL World& g, int x, int y, int w, int h, bool room = false) {
    for (int i = 0; i <= 1000; ++i) {
        g.x = -1;
        g.y = -1;
        int a = place(s,g,Empty,x,y,w,h,-1,false,room ? 1001 : 10001);
        if (a < 0) { g.x = g.y = 1; return; }
        g.x = a % s.w;
        g.y = a / s.w;
        g.dir = draw(g.rng,0,4);
        if (!room) return;
        int k = kind(g.cells[front(s,g)]);
        if (k == Empty || k == Wall) return;
    }
    g.error = 2;
}

inline void fourRooms(Spec s, MG_GLOBAL World& g) {
    for (int y = 0; y <= 9; y += 9) {
        for (int x = 0; x <= 9; x += 9) {
            if (x == 0) {
                for (int j = y; j < y+9; ++j) g.cells[idx(s,9,j)] = tile(Wall,Grey);
                g.cells[idx(s,9,draw(g.rng,y+1,y+9))] = Empty;
            }
            if (y == 0) {
                for (int i = x; i < x+9; ++i) g.cells[idx(s,i,9)] = tile(Wall,Grey);
                g.cells[idx(s,draw(g.rng,x+1,x+9),9)] = Empty;
            }
        }
    }
    start(s,g,0,0,s.w,s.h);
    place(s,g,tile(Goal,Green),0,0,s.w,s.h);
}

inline void corridor(Spec s, MG_GLOBAL World& g) {
    // S3R3 has a single possible entrance per wall. A bitset per
    // component lets us implement connect_all without recursive DFS.
    for (int y = 0; y <= 4; y += 2)
        for (int x = 0; x <= 4; x += 2) rect(s,g,x,y,3,3);
    g.cells[idx(s,3,2)] = Empty;
    g.cells[idx(s,3,4)] = Empty;
    g.x = 3;
    g.y = 3;
    int row = draw(g.rng,0,3);
    int lock = 2+row*3;
    int c = drawColor(g.rng);
    g.cells[idx(s,4,1+row*2)] = tile(Door,c,Locked);
    g.target = tile(Ball,drawColor(g.rng));
    place(s,g,ushort(g.target),4,2*row,3,3,-1,true,1001);
    int keyRoom = draw(g.rng,0,3);
    place(s,g,tile(Key,c),0,2*keyRoom,3,3,-1,true,1001);
    start(s,g,2,2,3,3,true);

    int component[9];
    int connected = 0x92 | (1 << lock); // middle column + locked room
    for (int i = 0; i < 9; ++i)
        component[i] = (connected & (1 << i)) ? connected : (1 << i);
    for (int i = 0; i < 5000; ++i) {
        if (component[4] == 511) return;
        int u = draw(g.rng,0,3);
        int v = draw(g.rng,0,3);
        int d = draw(g.rng,0,4);
        int x = u + dx(d), y = v + dy(d);
        if (uint(x) >= 3 || uint(y) >= 3) continue;
        int a = v*3+u, b = y*3+x;
        int door = idx(s,u+1+x,v+1+y);
        if (a == lock || b == lock || kind(g.cells[door]) != Wall) continue;
        g.cells[door] = tile(Door,drawColor(g.rng),Closed);
        int merged = component[a] | component[b];
        for (int j = 0; j < 9; ++j)
            if (merged & (1 << j)) component[j] = merged;
    }
    g.error = 3;
}

inline void twoRooms(Spec s, MG_GLOBAL World& g) {
    rect(s,g,0,0,6,6);
    g.x = 8;
    g.y = 3;
    g.p = idx(s,5,draw(g.rng,1,5));
    int c = drawColor(g.rng);
    g.cells[g.p] = tile(Door,c,Locked);
    ushort key = tile(Key,c);
    if (s.task == ObstructedMaze) {
        // First of a without-replacement color permutation was drawn above.
        for (int i = 5; i >= 2; --i) draw(g.rng,0,i);
        g.cells[g.p-1] = tile(Ball,Green);
        key = tile(Box,Grey) | ushort((c+1) << 9);
    }
    place(s,g,key,0,0,6,6,-1,true,1001);
    if (s.task == ObstructedMaze) {
        g.target = tile(Ball,Blue);
        place(s,g,ushort(g.target),5,0,6,6,-1,true,1001);
    }
    start(s,g,0,0,6,6,true);
}

inline bool fits(int x, int y) {
    // Preserve the asymmetric lower boundary in MultiRoom._placeRoom.
    return x >= 0 && y >= 0 && x+4 <= 25 && y+4 < 25;
}

inline void multiRoom(Spec s, MG_GLOBAL World& g) {
    // Exact specialization of two rooms of size four, no recursion in MSL.
    for (int i = 0; i < 10001; ++i) {
        int x = draw(g.rng,0,23);
        int y = draw(g.rng,0,23);
        if (!fits(x,y)) continue;
        for (int j = 0; j < 8; ++j) {
            int wall = draw(g.rng,0,3); // east, south, north
            int pos = draw(g.rng,1,3);
            int u = x + (wall == 0 ? 3 : pos);
            int v = y + (wall == 0 ? pos : wall == 1 ? 3 : 0);
            int off = draw(g.rng,-2,0);
            int a = wall == 0 ? u : u+off;
            int b = wall == 0 ? v+off : wall == 1 ? v : v-3;
            if (!fits(a,b)) continue;
            rect(s,g,x,y,4,4);
            rect(s,g,a,b,4,4);
            g.cells[idx(s,u,v)] = tile(Door,drawColor(g.rng),Closed);
            start(s,g,x,y,4,4);
            place(s,g,tile(Goal,Green),a,b,4,4);
            return;
        }
    }
    g.error = 4;
}

inline void remember(Spec s, MG_GLOBAL World& g) {
    for (int x = 1; x <= 4; ++x) {
        g.cells[idx(s,x,2)] = tile(Wall,Grey);
        g.cells[idx(s,x,6)] = tile(Wall,Grey);
    }
    for (int x = 4; x < 6; ++x) {
        g.cells[idx(s,x,3)] = tile(Wall,Grey);
        g.cells[idx(s,x,5)] = tile(Wall,Grey);
    }
    for (int y = 0; y < 9; ++y)
        if (y != 4) g.cells[idx(s,6,y)] = tile(Wall,Grey);
    g.x = draw(g.rng,1,7);
    g.y = 4;
    int cue = Key+draw(g.rng,0,2);
    int top = Ball-draw(g.rng,0,2);
    g.cells[idx(s,1,3)] = tile(cue,Green);
    g.cells[idx(s,7,2)] = tile(top,Green);
    g.cells[idx(s,7,6)] = tile(Ball+Key-top,Green);
    g.p = idx(s,7,cue == top ? 3 : 5);
    g.q = idx(s,7,cue == top ? 5 : 3);
}

inline void objects(Spec s, MG_GLOBAL World& g) {
    bool put = s.task == PutNear;
    int n = put ? 2 : 3;
    ushort items[3];
    int pos[3];
    int i = 0;
    for (int attempt = 0; attempt < 10001 && i < n; ++attempt) {
        int type = draw(g.rng,Key,put ? Box+1 : Ball+1);
        ushort obj = tile(type,drawColor(g.rng));
        if (put && i && obj == items[0]) continue;
        items[i] = obj;
        pos[i] = place(s,g,obj,0,0,s.w,s.h,put && i ? pos[0] : -1);
        ++i;
    }
    if (i != n) { g.error = 5; return; }
    start(s,g,0,0,s.w,s.h);
    int a = draw(g.rng,0,n);
    g.target = items[a];
    if (put) {
        int b;
        do { b = draw(g.rng,0,2); } while (b == a);
        g.other = items[b];
        g.p = pos[b];
    } else {
        g.syntax = draw(g.rng,0,5);
    }
}

inline void reset(Spec s, MG_GLOBAL World& g, ulong episodeSeed) {
    seed(g.rng,episodeSeed);
    g.x = 1;
    g.y = 1;
    g.dir = g.t = g.term = g.trunc = g.result = g.error = 0;
    g.carried = g.target = g.other = g.syntax = 0;
    g.p = g.q = 0;
    for (int i = 0; i < 4; ++i) g.balls[i] = 0;
    for (int j = 0; j < s.w*s.h; ++j) g.cells[j] = Empty;
    if (s.task != MultiRoom) rect(s,g,0,0,s.w,s.h);
    if (s.task <= DoorKey || s.task == SimpleCrossing ||
        s.task == LavaGap || s.task == DynamicObstacles)
        g.cells[idx(s,s.w-2,s.h-2)] = tile(Goal,Green);

    switch (s.task) {
    case Empty5: case Empty8: case Empty16: break;
    case DoorKey: {
        int split = draw(g.rng,2,s.w-2);
        for (int y = 0; y < s.h; ++y) g.cells[idx(s,split,y)] = tile(Wall,Grey);
        start(s,g,0,0,split,s.h);
        int y = draw(g.rng,1,s.h-2);
        g.cells[idx(s,split,y)] = tile(Door,Yellow,Locked);
        place(s,g,tile(Key,Yellow),0,0,split,s.h);
        break;
    }
    case FourRooms:
        g.x = g.y = -1;
        fourRooms(s,g);
        break;
    case KeyCorridor: corridor(s,g); break;
    case SimpleCrossing: {
        int rivers[6] = {0,1,2,3,4,5};
        for (int i = 5; i > 0; --i) {
            int a = shuffleIndex(g.rng,uint(i));
            int swap = rivers[a];
            rivers[a] = rivers[i];
            rivers[i] = swap;
        }
        int line = 2 + (rivers[0] % 3)*2;
        int hole = draw(g.rng,1,8);
        for (int a = 1; a < 8; ++a) if (a != hole)
            g.cells[rivers[0] < 3 ? idx(s,line,a) : idx(s,a,line)] = tile(Wall,Grey);
        break;
    }
    case LavaGap: {
        int line = draw(g.rng,2,s.w-2);
        int hole = draw(g.rng,1,s.h-1);
        for (int a = 1; a < s.h-1; ++a)
            if (a != hole) g.cells[idx(s,line,a)] = Lava;
        break;
    }
    case DynamicObstacles:
        for (int i = 0; i < 4; ++i)
            g.balls[i] = place(s,g,tile(Ball,Blue),0,0,s.w,s.h,-1,false,101);
        break;
    case MultiRoom: multiRoom(s,g); break;
    case Memory: remember(s,g); break;
    case Unlock: case ObstructedMaze: twoRooms(s,g); break;
    case Fetch: case PutNear:
        g.x = g.y = -1;
        objects(s,g);
        break;
    case RedBlueDoors:
        rect(s,g,4,0,8,8);
        start(s,g,4,0,8,8);
        g.p = idx(s,4,draw(g.rng,1,7));
        g.q = idx(s,11,draw(g.rng,1,7));
        g.cells[g.p] = tile(Door,Red,Closed);
        g.cells[g.q] = tile(Door,Blue,Closed);
        break;
    default: g.error = 6;
    }
}
} // namespace mg
