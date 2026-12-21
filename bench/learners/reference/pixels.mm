#include "../../../envs/minigrid/rgb.h"
#ifdef __APPLE__
#include "../../../src/learners/source.hpp"
#include <cstring>
#endif

extern "C" int frame(const char* root, int task, uint64_t seed, const unsigned char* actions,
                     int count, int pov, int gpu, unsigned char* out) {
    static const auto atlas = mg::makeAtlas();
    auto s = mg::registry[task].spec;
    mg::World g{};
    mg::reset(s,g,seed);
    for (int t = 0; t < count; ++t) mg::step(s,g,actions[t]);
    if (g.error) return 1;
    if (!gpu) {
        mg::render(s,g,atlas,pov,out);
        return 0;
    }
#ifdef __APPLE__
    @autoreleasepool {
        static auto dev = MTLCreateSystemDefaultDevice();
        static auto q = [dev newCommandQueue];
        static id<MTLComputePipelineState> kernel;
        auto mode = MTLResourceStorageModeShared;
        static auto lut = [dev newBufferWithBytes:atlas.data() length:atlas.size() options:mode];
        if (!kernel) {
            auto dir = [NSString stringWithUTF8String:root];
            auto src = learners::gridSource(dir);
            if (!q || !src || !learners::appendFile(src,dir,@"envs/minigrid/rgb.metal"))
                return 2;
            kernel = learners::pipeline(dev,learners::compile(dev,src),@"grid_rgb");
            if (!kernel) return 3;
        }
        auto input = [dev newBufferWithBytes:&g length:sizeof(g) options:mode];
        int bytes = mg::TileBytes*(pov ? 49 : s.w*s.h);
        auto output = [dev newBufferWithLength:bytes options:mode];
        auto cmd = [q commandBuffer];
        auto e = [cmd computeCommandEncoder];
        if (!e || !lut || !input || !output) return 4;
        [e setComputePipelineState:kernel];
        [e setBytes:&s length:sizeof(s) atIndex:0];
        [e setBuffer:input offset:0 atIndex:1];
        [e setBuffer:lut offset:0 atIndex:2];
        [e setBuffer:output offset:0 atIndex:3];
        [e setBytes:&pov length:sizeof(pov) atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return 5;
        std::memcpy(out,output.contents,bytes);
        return 0;
    }
#else
    (void)root;
    return 6;
#endif
}
