#pragma once
#ifndef __METAL_VERSION__
#include "../../../envs/minigrid/observe.h"
#endif

namespace mg {
struct Replay { Spec s; int length; int width; ulong base; };

inline void replay(Replay p, MG_GLOBAL World& g, MG_GLOBAL const unsigned char* tape,
                   MG_GLOBAL ushort* out, MG_GLOBAL const float* rewards, int lane) {
    for (int t = 0; t < p.length; ++t) {
        int offset = lane * p.length + t;
        int action = tape[offset];
        if (action == 254) break;
        if (action == 255) reset(p.s,g,p.base+ulong(offset));
        else step(p.s,g,action);
        MG_GLOBAL ushort* dest = out + offset*p.width;
        dest[0] = ushort(g.error);
        dest[1] = ushort(g.x);
        dest[2] = ushort(g.y);
        dest[3] = ushort(g.dir);
        dest[4] = ushort(g.t);
        dest[5] = ushort(g.term);
        dest[6] = ushort(g.trunc);
        dest[7] = ushort(g.result+1);
        dest[8] = ushort(g.carried);
        dest[9] = ushort(g.target);
        dest[10] = ushort(g.other);
        dest[11] = ushort(g.syntax);
        dest[12] = ushort(g.p);
        dest[13] = ushort(g.q);
        for (int j = 0; j < 4; ++j) dest[14+j] = ushort(g.balls[j]);
        float r = g.result == 1 ? rewards[g.t] : float(g.result);
#ifdef __METAL_VERSION__
        uint packed = as_type<uint>(r);
#else
        uint packed = __builtin_bit_cast(uint,r);
#endif
        dest[18] = ushort(packed);
        dest[19] = ushort(packed >> 16);
        ulong rng[4] = {g.rng.lo,g.rng.hi,g.rng.incLo,g.rng.incHi};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) dest[20+i*4+j] = ushort(rng[i] >> (16*j));
        dest[36] = ushort(g.rng.pending);
        dest[37] = g.rng.pending ? ushort(g.rng.spare) : 0;
        dest[38] = g.rng.pending ? ushort(g.rng.spare >> 16) : 0;
        ushort pov[49];
        egocentric(p.s,g,pov);
        for (int j = 0; j < 49; ++j) dest[39+j] = pov[j];
        for (int j = 0; j < p.s.w*p.s.h; ++j) dest[88+j] = g.cells[j];
    }
}
} // namespace mg

#ifdef __METAL_VERSION__
kernel void run_tape(constant mg::Replay& spec [[buffer(0)]],
                     device mg::World* worlds [[buffer(1)]],
                     device const uchar* tape [[buffer(2)]],
                     device ushort* out [[buffer(3)]],
                     device const float* table [[buffer(4)]],
                     uint i [[thread_position_in_grid]]) {
    mg::replay(spec,worlds[i],tape,out,table,int(i));
}
#endif
