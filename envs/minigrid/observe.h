#pragma once
#ifndef __METAL_VERSION__
#include "step.h"
#endif

namespace mg {
// Internally x changes fastest. For Python grid.encode()[x,y,channel]
// transpose the two grid axes before unpacking the symbol.
inline ushort full(Spec s, MG_GLOBAL const World& g, int i) {
    return i == idx(s,g.x,g.y) ? tile(Agent,Red,g.dir) : symbol(g.cells[i]);
}

inline ushort projected(Spec s, MG_GLOBAL const World& g, int u, int v) {
    int f = View-1-v, r = u-View/2;
    int a = dx(g.dir), b = dy(g.dir);
    return symbol(at(s,g,g.x+f*a-r*b,g.y+f*b+r*a));
}

// Visibility propagates horizontally in both directions and then
// diagonally to the next row. A visible closed door obscures what is
// behind it. Occlusion must be resolved before inserting the inventory.
inline void egocentric(Spec s, MG_GLOBAL const World& g, MG_LOCAL ushort* out) {
    uint visible = 1u << (View/2);
    for (int v = View-1; v >= 0; --v) {
        int row = v*View;
        uint open = 0;
        for (int u = 0; u < View; ++u) {
            ushort t = projected(s,g,u,v);
            out[row+u] = t;
            if (!opaque(t)) open |= 1u << u;
        }
        if (!s.transparent) {
            uint above = 0;
            for (int u = 0; u < View-1; ++u) {
                if (visible & open & (1u << u)) {
                    visible |= 2u << u;
                    above |= 3u << u;
                }
            }
            for (int u = View-1; u > 0; --u) {
                if (visible & open & (1u << u)) {
                    visible |= 1u << (u-1);
                    above |= 3u << (u-1);
                }
            }
            for (int u = 0; u < View; ++u)
                if (!(visible & (1u << u))) out[row+u] = Unseen;
            visible = above;
        }
    }
    out[(View-1)*View+View/2] = g.carried ? symbol(g.carried) : ushort(Empty);
}
} // namespace mg
