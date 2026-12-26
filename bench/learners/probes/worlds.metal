// Change the transport of the world only. The step, reset and RNG are
// the same functions used for training, with the same task specification.
kernel void steps(device uint* data [[buffer(0)]],
                  device uint4* audit [[buffer(1)]],
                  constant mg::Spec& game [[buffer(2)]],
                  constant uint& seed [[buffer(3)]],
                  uint i [[thread_position_in_grid]], uint n [[threads_per_grid]]) {
    constexpr uint words = sizeof(mg::World)/sizeof(uint);
#if PRIVATE_WORLD
    mg::World state;
    thread uint* part = (thread uint*) &state;
    for (uint j = 0; j < words; ++j)
        part[j] = data[TRANSPOSE ? j*n+i : i*words+j];
    thread mg::World& w = state;
#else
    device mg::World& w = ((device mg::World*) data)[i];
#endif
    uint4 check = audit[i];
    uint policy = seed+i/16, lane = i%16;
    for (int t = 0; t < 64; ++t) {
        int a = int(learners::sample01(policy,lane,check.x++)*game.actions);
        mg::step(game,w,a);
        check.z = 31u*check.z + uint(w.result+1+4*w.term+8*w.trunc+16*w.t);
        check.w |= uint(w.error);
        if (w.term || w.trunc) {
            mg::reset(game,w,learners::gameSeed(policy,lane,++check.y,false));
            check.w |= uint(w.error);
        }
    }
    audit[i] = check;
#if PRIVATE_WORLD
    for (uint j = 0; j < words; ++j)
        data[TRANSPOSE ? j*n+i : i*words+j] = part[j];
#endif
}
