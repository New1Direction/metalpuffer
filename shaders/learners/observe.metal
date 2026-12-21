// Policy preprocessing operates only on the declared camera, compass
// and mission. Coordinates, occluded tiles, rewards and future states
// are never provided to the egocentric policy.
inline float scalarTile(int t) {
    switch (mg::kind(t)) {
    case mg::Unseen: return -1.f;
    case mg::Empty: return 0.f;
    case mg::Wall: return -.75f;
    case mg::Lava: return -.625f;
    case mg::Goal: return 1.f;
    case mg::Door: return (.25f - .375f*mg::state(t)) + mg::color(t)/64.f;
    case mg::Key: return .625f + mg::color(t)/64.f;
    case mg::Ball: return .5f + mg::color(t)/64.f;
    case mg::Box: return .75f + mg::color(t)/64.f;
    case mg::Agent: return .875f + mg::state(t)/64.f;
    default: return .125f + mg::color(t)/64.f;
    }
}

inline void objectFeatures(device real* out, int slot, int f, int r, int t, thread int* best) {
    int dist = mg::mag(f)+mg::mag(r);
    if (dist >= best[slot]) return;
    best[slot] = dist;
    device real* a = out+48+slot*6;
    a[0] = real(float(f)/float(dist+1));
    a[1] = real(float(r)/float(dist+1));
    a[2] = real((f > 0)-(f < 0));
    a[3] = real((r > 0)-(r < 0));
    a[4] = real(1.f/float(dist+1));
    a[5] = real(scalarTile(t));
}

// Keep the original 96 dimensions unchanged. An optional richer basis
// also distinguishes doors by color and state. All inputs are visible
// symbols, including the symbol in the forward cell.
enum { SlotsByType = LP_ENC == Objects ? 17 : 8 };
inline void frontFeatures(device real* out, int t) {
    out[37+mg::kind(t)] = real(1);
    if (LP_ENC == Objects) {
        out[150+mg::color(t)] = real(1);
        if (mg::kind(t) == mg::Door) out[156+mg::state(t)] = real(1);
    }
}
inline void relativeObject(device real* out, thread int* best, int f, int r, int obj, int target, int other) {
    int k = mg::kind(obj);
    int slot = k == mg::Goal ? 0 : k == mg::Door ? 1 : k == mg::Key ? 2 :
               k == mg::Ball ? 3 : k == mg::Box ? 4 : 5;
    objectFeatures(out,slot,f,r,obj,best);
    if (obj == target) objectFeatures(out,6,f,r,obj,best);
    if (obj == other) objectFeatures(out,7,f,r,obj,best);
    if (LP_ENC == Objects && k == mg::Door) {
        objectFeatures(out,8+mg::color(obj),f,r,obj,best);
        objectFeatures(out,14+mg::state(obj),f,r,obj,best);
    }
}

inline void features(mg::Spec s, device const mg::World& g, device real* out,
                     device const uchar* atlas) {
    const bool partial = LP_OBS == Ego || LP_OBS == EgoRGB;
    const bool pixel = LP_OBS == RGB || LP_OBS == EgoRGB;
    const int w = partial ? 7 : s.w, h = partial ? 7 : s.h;
    ushort view[49];
    if (partial || pixel) mg::egocentric(s,g,view);
    for (int j = 0; j < D; ++j) out[j] = real(0);
    out[g.dir] = real(1);
    out[4] = real(mg::kind(g.target)/8.f);
    out[5] = real(mg::color(g.target)/5.f);
    out[6] = real(mg::kind(g.other)/8.f);
    out[7] = real(mg::color(g.other)/5.f);
    out[8] = real(g.syntax*.25f);
    if (!partial && !pixel) {
        out[9] = real(2.f*g.x/float(w-1)-1);
        out[10] = real(2.f*g.y/float(h-1)-1);
    }
    if (LP_ENC == Compact) {
        for (int j = 0; j < w*h; ++j) {
            if (pixel) {
                // A fixed area pool of actual RGB intensities, one
                // triplet per tile. Raw frames are available in grid_rgb.
                int k = partial ? mg::viewPicture(view,j) : mg::worldPicture(s,g,view,j);
                uint3 value(0);
                for (int p = 0; p < 64; ++p) {
                    int z = k*mg::TileBytes+3*p;
                    value += uint3(atlas[z],atlas[z+1],atlas[z+2]);
                }
                for (int c = 0; c < 3; ++c) out[12+3*j+c] = real(value[c]/16320.f);
            } else {
                ushort obj = partial ? view[j] : mg::full(s,g,j);
                out[12+j] = real(scalarTile(obj));
            }
        }
        return;
    }

    // Relative encoder: egocentric 5x5 patch, front-cell affordances
    // and nearest visible representatives by type or mission argument.
    // This is a fixed spatial basis. No path search, planner or action mask.
    int best[SlotsByType];
    for (int i = 0; i < SlotsByType; ++i) best[i] = 1000;
    int a = mg::dx(g.dir), b = mg::dy(g.dir);
    for (int v = 0; v < h; ++v) {
        for (int u = 0; u < w; ++u) {
            int j = v*w+u;
            ushort obj = partial ? view[j] : mg::full(s,g,j);
            int f = partial ? 6-v : a*(u-g.x)+b*(v-g.y);
            int r = partial ? u-3 : a*(v-g.y)-b*(u-g.x);
            int k = mg::kind(obj);
            if (f >= -1 && f <= 3 && mg::mag(r) <= 2)
                out[12+(3-f)*5+r+2] = real(scalarTile(obj));
            if (f == 1 && r == 0)
                frontFeatures(out,obj);
            if (k <= mg::Floor || k == mg::Agent) continue;
            relativeObject(out,best,f,r,obj,g.target,g.other);
        }
    }
}

// Per-environment index of non-wall objects for full symbolic views.
// Rebuild on reset or object motion. Read current door state directly,
// skip the obscured agent cell and preserve row-major distance tie order.
struct ObjectIndex {
    int n;
    ushort pos[16];
};

inline void reindex(mg::Spec s, device const mg::World& g, threadgroup ObjectIndex& index) {
    int n = 0;
    for (int j = 0; j < s.w*s.h; ++j) {
        if (mg::kind(g.cells[j]) < mg::Door) continue;
        if (n == 16) {
            index.n = -1;
            return;
        }
        index.pos[n++] = ushort(j);
    }
    index.n = n;
}

inline void indexedFeatures(mg::Spec s, device const mg::World& g, device real* out,
                            device const uchar* atlas, threadgroup ObjectIndex& index) {
    if (index.n < 0) {
        features(s,g,out,atlas);
        return;
    }
    for (int i = 0; i < D; ++i) out[i] = real(0);
    out[g.dir] = real(1);
    out[4] = real(mg::kind(g.target)/8.f);
    out[5] = real(mg::color(g.target)/5.f);
    out[6] = real(mg::kind(g.other)/8.f);
    out[7] = real(mg::color(g.other)/5.f);
    out[8] = real(g.syntax*.25f);
    out[9] = real(2.f*g.x/float(s.w-1)-1);
    out[10] = real(2.f*g.y/float(s.h-1)-1);
    int a = mg::dx(g.dir), b = mg::dy(g.dir);
    for (int f = -1; f <= 3; ++f) {
        for (int r = -2; r <= 2; ++r) {
            int u = g.x+a*f-b*r, v = g.y+b*f+a*r;
            if (uint(u) >= uint(s.w) || uint(v) >= uint(s.h)) continue;
            int obj = mg::full(s,g,mg::idx(s,u,v));
            out[12+(3-f)*5+r+2] = real(scalarTile(obj));
        }
    }
    frontFeatures(out,mg::symbol(g.cells[mg::front(s,g)]));
    int best[SlotsByType];
    for (int i = 0; i < SlotsByType; ++i) best[i] = 1000;
    for (int i = 0; i < index.n; ++i) {
        int j = index.pos[i];
        if (j == mg::idx(s,g.x,g.y)) continue;
        int obj = mg::symbol(g.cells[j]);
        int x = j%s.w-g.x, y = j/s.w-g.y;
        int f = a*x+b*y, r = a*y-b*x;
        relativeObject(out,best,f,r,obj,g.target,g.other);
    }
}

#if LP_HISTORY
// Fixed episodic memory of the policy's own observations. This code
// only sees the relative encoder output. Each slot describes one type
// of visible object. Query context from the first and most recent
// nonempty views and the empirical distribution over all past views.
inline void recall(device real* x, device Context& context, bool reset, bool commit) {
    Context h{};
    if (!reset) h = context;
    int offset = D-32;
    uint mask = 0;
    uint count = 0;
    for (int i = 0; i < 6; ++i) {
        count += h.counts[i];
        if (x[48+i*6+4] > real(0)) mask |= 1u << i;
    }
    for (int j = 0; j < 6; ++j) {
        float3 query = 0;
        for (int i = 0; i < 6; ++i) {
            float first = float((h.first >> i)&1u);
            float recent = float((h.recent >> i)&1u);
            float freq = float(h.counts[i])/float(max(1u,count));
            query += float3(first,recent,freq)*float(x[48+i*6+j]);
        }
        x[offset+  j] = real((h.first >> j)&1u);
        x[offset+6+j] = real(float(h.counts[j])/float(max(1u,count)));
        x[offset+12+j] = real(query.x);
        x[offset+18+j] = real(query.y);
        x[offset+24+j] = real(query.z);
    }
    // Bootstrap rows can read this history but cannot advance it.
    if (commit) {
        if (mask) {
            if (!h.first) h.first = mask;
            h.recent = mask;
            for (int i = 0; i < 6; ++i) h.counts[i] += (mask >> i)&1u;
        }
        context = h;
    }
}
#endif

#if LP_ITEMS
// Infer a held object by comparing visible front tiles before and
// after the previous primitive. No access to inventory or world state.
inline void itemBelief(device real* x, device ItemTrace& prior, bool first, bool commit) {
    ItemTrace h{};
    if (!first) h = prior;
    int tag = 0, color = 0;
    for (int k = mg::Key; k <= mg::Box; ++k)
        if (x[37+k] > 0) tag = k;
    for (int c = 0; c < 6; ++c) if (x[150+c] > 0) color = c;
    bool empty = x[37+mg::Empty] > 0;
    if (h.action == mg::Pickup && h.front && empty)
        h.belief = h.front;
    if (h.action == mg::Drop && h.open && tag)
        h.belief = 0;
    int held = h.belief%16;
    int hue = h.belief/16;
    x[160] = real(!held);
    x[161] = real(held != 0);
    if (held) {
        x[162+held-mg::Key] = real(1);
        x[165+hue] = real(1);
    }
    x[171] = real(tag && !held);
    x[172] = real(held && empty);
    x[173] = real(held == mg::Key && x[37+mg::Door] > 0 && color == hue);
    if (commit) {
        h.front = tag ? tag+16*color : 0;
        h.open = empty;
        prior = h;
    }
}
#endif
