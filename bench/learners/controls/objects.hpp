// Extra experiment for both engines. Include from bridge.cpp after the
// public tile conversion. The item trace is part of each lane's vmap state.
static_assert(D==176 && H==32 && K==8 && Size==5928);

inline void fullView(mg::Spec spec, Lane& lane, float* x) {
    const auto& w = lane.world;
    x[9] = 2.f*w.x/(spec.w-1)-1.f;
    x[10] = 2.f*w.y/(spec.h-1)-1.f;
    const int dx = mg::dx(w.dir), dy = mg::dy(w.dir);
    std::array<int,17> nearest;
    nearest.fill(1000);
    int front = mg::Unseen;
    for (int i = 0; i < spec.w*spec.h; ++i) {
        const int obj = mg::full(spec,w,i);
        const int k = mg::kind(obj);
        const int a = i%spec.w-w.x, b = i/spec.w-w.y;
        const int f = a*dx+b*dy, r = b*dx-a*dy;
        if (f >= -1 && f <= 3 && std::abs(r) <= 2)
            x[12+(3-f)*5+r+2] = scalar(obj);
        if (f == 1 && r == 0) {
            front = obj;
            x[37+k] = 1.f;
            x[150+mg::color(obj)] = 1.f;
            if (k == mg::Door) x[156+mg::state(obj)] = 1.f;
        }
        if (k < mg::Door || k == mg::Agent) continue;
        auto record = [&](int slot) {
            const int d = std::abs(f)+std::abs(r);
            if (nearest[slot] <= d) return;
            nearest[slot] = d;
            float* out = x+48+6*slot;
            out[0] = float(f)/(d+1);
            out[1] = float(r)/(d+1);
            out[2] = (f > 0)-(f < 0);
            out[3] = (r > 0)-(r < 0);
            out[4] = 1.f/(d+1);
            out[5] = scalar(obj);
        };
        constexpr int category[] = {1,2,3,4,0,5};
        record(category[k-mg::Door]);
        if (obj == w.target) record(6);
        if (obj == w.other) record(7);
        if (k == mg::Door) {
            record(8+mg::color(obj));
            record(14+mg::state(obj));
        }
    }

    // A visible object disappearing after pickup, or appearing after
    // drop, is the only source of information about the carried item.
    auto& trace = lane.trace;
    if (w.t == 0) trace = {};
    const int type = mg::kind(front);
    const bool portable = type >= mg::Key && type <= mg::Box;
    if (trace.action==mg::Pickup && trace.front && type==mg::Empty)
        trace.belief = trace.front;
    if (trace.action==mg::Drop && trace.open && portable)
        trace.belief = 0;
    const int held = mg::kind(trace.belief);
    x[160+int(held!=0)] = 1.f;
    if (held) {
        x[162+held-mg::Key] = 1.f;
        x[165+mg::color(trace.belief)] = 1.f;
    }
    x[171] = portable && !held;
    x[172] = held && type==mg::Empty;
    x[173] = held==mg::Key && type==mg::Door && mg::color(trace.belief)==mg::color(front);
    trace.front = portable ? front : 0;
    trace.open = type==mg::Empty;
}

inline void initializeObjectChannels(float* w, int task) {
    // This prior is part of both initial models, including the pre-training
    // control. The scored policy uses the exported weights unchanged.
    if (task!=mg::DoorKey && task!=mg::KeyCorridor) return;
    std::fill_n(w,4*D,0.f);
    for (int k : {mg::Empty,mg::Goal,mg::Floor,mg::Lava}) w[37+k] = 2.f;
    w[156+mg::Open] = 2.f;
    w[D+171] = 2.f;
    w[2*D+172] = 2.f;
    w[3*D+37+mg::Box] = 2.f;
    w[3*D+156+mg::Closed] = w[3*D+156+mg::Locked] = 2.f;
    auto out = w+H*(D+1);
    for (int a = mg::Forward; a <= mg::Done; ++a) out[K*H+a] = -2.f;
    const float gains[2][4] = {{3.2f,4.f,1.f,4.f},{5.f,3.f,4.f,5.f}};
    for (int j = 0; j < 4; ++j) out[(mg::Forward+j)*H+j] = gains[task==mg::KeyCorridor][j];
}
