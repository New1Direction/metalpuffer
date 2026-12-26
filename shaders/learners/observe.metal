// Policy preprocessing operates only on the declared camera, compass
// and mission. Coordinates, occluded tiles, rewards and future states
// are never provided to the egocentric policy.
// Store all lanes of a feature together in selected FP32 batches.
// The first-layer multiplication still visits columns in the same
// order. Other activations retain their per-sample row-major format.
enum { Strip = LP_OBS_LANES };

struct ObservationRow {
    device real* base;
    device real& operator[](int j) const thread { return base[j*Strip]; }
    ObservationRow operator+(int j) const thread { return {base+j*Strip}; }
};

inline int element(int row,int col) {
    return (row/Strip)*Strip*X+(row%Strip)+col*Strip;
}
inline ObservationRow observationRow(device real* buffer,int row) {
    return {buffer+element(row,0)};
}

inline void loadObservation(thread Fragment& f,device const real* input,int row,int col) {
    if (Strip == 1) simdgroup_load(f,input+row*X+col,X);
    else simdgroup_load(f,input+element(row,col),Strip,ulong2(0),true);
}

inline float scalarTile(int t) {
#if LP_ITEMS && LP_HALF
    // The input is a public MiniGrid symbol, from Unseen through Agent.
    constexpr float base[11] = {-1.f,0.f,-.75f,.125f,.25f,.625f,.5f,.75f,1.f,-.625f,.875f};
    int k = mg::kind(t);
    float value = base[k];
    if (k == mg::Door) value -= .375f * mg::state(t);
    if (k >= mg::Floor && k <= mg::Box) value += mg::color(t)/64.f;
    if (k == mg::Agent) value += mg::state(t)/64.f;
    return value;
#else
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
#endif
}

struct ObjectVector {
    int dist;
    real2 displacement, direction, description;
};

template<typename Out>
inline void objectFeatures(Out out, int slot, ObjectVector v, thread int* best) {
    if (v.dist >= best[slot]) return;
    best[slot] = v.dist;
    auto a = out+48+slot*6;
    a[0] = v.displacement.x;
    a[1] = v.displacement.y;
    a[2] = v.direction.x;
    a[3] = v.direction.y;
    a[4] = v.description.x;
    a[5] = v.description.y;
}

// Keep the original 96 dimensions unchanged. An optional richer basis
// also distinguishes doors by color and state. All inputs are visible
// symbols, including the symbol in the forward cell.
enum { SlotsByType = LP_ENC == Objects ? 17 : 8 };
template<typename Out>
inline void frontFeatures(Out out, int t) {
    out[37+mg::kind(t)] = real(1);
    if (LP_ENC == Objects) {
        out[150+mg::color(t)] = real(1);
        if (mg::kind(t) == mg::Door) out[156+mg::state(t)] = real(1);
    }
}
template<typename Out>
inline void relativeObject(Out out, thread int* best, int f, int r, int obj, int target, int other) {
    int k = mg::kind(obj);
    int slot = k == mg::Goal ? 0 : k == mg::Door ? 1 : k == mg::Key ? 2 :
               k == mg::Ball ? 3 : k == mg::Box ? 4 : 5;
    // A door can fill three slots. Compute its geometry exactly once,
    // updating each distance threshold separately in the original order.
    int dist = mg::mag(f)+mg::mag(r);
    ObjectVector v = {dist,real2(float2(f,r)/float(dist+1)),
                      real2((f>0)-(f<0),(r>0)-(r<0)),
                      real2(real(1.f/float(dist+1)),real(scalarTile(obj)))};
    objectFeatures(out,slot,v,best);
    if (obj == target) objectFeatures(out,6,v,best);
    if (obj == other) objectFeatures(out,7,v,best);
    if (LP_ENC == Objects && k == mg::Door) {
        objectFeatures(out,8+mg::color(obj),v,best);
        objectFeatures(out,14+mg::state(obj),v,best);
    }
}

template<typename Out>
inline void features(mg::Spec s, device const mg::World& g, Out out,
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

// The four moving balls and the goal are the complete set of objects
// on Dynamic Obstacles. Preserve row-major ties. Read the actual tile
// when emitting features, including the occlusion by the agent itself.
inline void movingIndex(mg::Spec s, device const mg::World& g, threadgroup ObjectIndex& index) {
    int a = min(g.balls[0],g.balls[1]), b = max(g.balls[0],g.balls[1]);
    int c = min(g.balls[2],g.balls[3]), d = max(g.balls[2],g.balls[3]);
    if (min(a,c) < 0) {
        index.n = -1;
        return;
    }
    index.pos[0] = ushort(min(a,c));
    index.pos[1] = ushort(min(max(a,c),min(b,d)));
    index.pos[2] = ushort(max(max(a,c),min(b,d)));
    index.pos[3] = ushort(max(b,d));
    index.pos[4] = ushort(mg::idx(s,s.w-2,s.h-2));
    index.n = 5;
}

inline void reindex(mg::Spec s, device const mg::World& g, threadgroup ObjectIndex& index) {
    int n = 0;
#ifdef LP_ROOM_INDEX
    // In N2-S4 each room has a 2x2 interior. Both interiors are
    // within two cells of the shared door on each axis. Preserve
    // the full scan's row-major order, including the agent cell.
    int left = max(0,g.x-4), right = min(s.w,g.x+5);
    int top = max(0,g.y-4), bottom = min(s.h,g.y+5);
    for (int y = top; y < bottom; ++y) {
        for (int x = left; x < right; ++x) {
            int j = y*s.w+x;
            if (mg::kind(g.cells[j]) < mg::Door) continue;
            if (n < 2) index.pos[n] = ushort(j);
            ++n;
        }
    }
    if (n == 2) {
        index.n = n;
        return;
    }
    n = 0;
#endif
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

template<typename Out>
inline void indexedFeatures(mg::Spec s, device const mg::World& g, Out out,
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

#if LP_COMPACT
// The same values as indexedFeatures, in the order of liveColumn. The
// board holds only empty cells, walls and one goal. Two lanes share each
// game and run the same instructions: the first writes columns 0..19,
// the second 20..39.
inline void liveFeatures(mg::Spec s, device const mg::World& g, device real* out, int goal, bool second) {
    constexpr int Cells = 14;
    int a = mg::dx(g.dir), b = mg::dy(g.dir);
    real cell[Cells];
    #pragma unroll
    for (int i = 0; i < Cells; ++i) {
        int k = i+(second ? Cells : 0);
        int f = 3-k/5, r = k%5-2;
        int u = g.x+a*f-b*r, v = g.y+b*f+a*r;
        real value = real(0);
        if (k < 25 && uint(u) < uint(s.w) && uint(v) < uint(s.h)) {
            int kind = mg::kind(g.cells[mg::idx(s,u,v)]);
            value = kind == mg::Wall ? real(-.75f) : real(kind == mg::Goal);
        }
        cell[i] = value;
    }
    real x[20];
    if (!second) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = real(i == g.dir);
        x[4] = real(2.f*g.x/float(s.w-1)-1);
        x[5] = real(2.f*g.y/float(s.h-1)-1);
        #pragma unroll
        for (int i = 0; i < Cells; ++i) x[6+i] = cell[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 11; ++i) x[i] = cell[i];
        x[3] = real(.875f+g.dir/64.f);      // the agent covers its own cell
        int ahead = mg::kind(g.cells[mg::front(s,g)]);
        x[11] = real(ahead == mg::Empty);
        x[12] = real(ahead == mg::Wall);
        x[13] = real(ahead == mg::Goal);
        int across = goal%s.w-g.x, down = goal/s.w-g.y;
        int f = a*across+b*down, r = a*down-b*across;
        float near = float(mg::mag(f)+mg::mag(r)+1);
        bool visible = f != 0 || r != 0;
        x[14] = real(float(f)/near);
        x[15] = real(float(r)/near);
        x[16] = real((f>0)-(f<0));
        x[17] = real((r>0)-(r<0));
        x[18] = visible ? real(1.f/near) : real(0);
        x[19] = real(visible);
    }
    out += second ? 20 : 0;
    #pragma unroll
    for (int i = 0; i < 20; i += 4)
        *(device vec<real,4>*)(out+i) = vec<real,4>(x[i],x[i+1],x[i+2],x[i+3]);
}
#endif

#if LP_HISTORY
// Fixed episodic memory of the policy's own observations. This code
// only sees the relative encoder output. Each slot describes one type
// of visible object. Query context from the first and most recent
// nonempty views and the empirical distribution over all past views.
template<typename Out>
inline void recall(Out x, device Context& context, bool reset, bool commit) {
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
template<typename Out>
inline void itemBelief(Out x, device ItemTrace& prior, bool first, bool commit) {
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
