// Expand each cell into the same RGB bytes as the 8px Farama wrappers.
// One group per frame. First-person and full observations use the same
// visibility computation as the symbolic policy inputs.
kernel void grid_rgb(constant mg::Spec& spec [[buffer(0)]],
                     device const mg::World* worlds [[buffer(1)]],
                     device const uchar* atlas [[buffer(2)]],
                     device uchar* images [[buffer(3)]],
                     constant uint& partial [[buffer(4)]],
                     uint n [[threadgroup_position_in_grid]],
                     uint t [[thread_position_in_threadgroup]],
                     uint group [[threads_per_threadgroup]]) {
    device const mg::World& g = worlds[n];
    ushort view[49];
    mg::egocentric(spec,g,view);
    int w = partial ? 7 : spec.w;
    int h = partial ? 7 : spec.h;
    for (int i = int(t); i < w*h; i += int(group)) {
        ushort key = partial ? mg::viewPicture(view,i) : mg::worldPicture(spec,g,view,i);
        for (int y = 0; y < mg::Pixels; ++y) {
            int start = ((i/w*mg::Pixels+y)*w+i%w)*mg::Pixels;
            for (int x = 0; x < mg::Pixels*3; ++x)
                images[n*w*h*mg::TileBytes + 3*start+x] =
                    atlas[key*mg::TileBytes + y*mg::Pixels*3+x];
        }
    }
}
