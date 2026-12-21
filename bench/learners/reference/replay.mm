#include "replay.h"
#include <vector>
#ifdef __APPLE__
#include "../../../src/learners/source.hpp"
#include <cstring>
#endif

extern "C" int spec(int i, mg::Spec* s, const char** id) {
    if (i < 0 || i >= mg::Tasks) return 0;
    *s = mg::registry[i].spec;
    *id = mg::registry[i].upstream;
    return 1;
}

extern "C" int run(int gpu, const char* root, int task, int n, int len,
                   uint64_t base, const unsigned char* tape, uint16_t* out) {
    if (task < 0 || task >= mg::Tasks || n < 1 || len < 1 || int64_t(n)*len > 262144)
        return 1;
    auto s = mg::registry[task].spec;
    mg::Replay p{s,len,88+s.w*s.h,base};
    float table[mg::MaxLimit+1] = {};
    for (int t = 0; t <= s.limit; ++t) table[t] = float(mg::successReward(s,t));
    if (!gpu) {
        std::vector<mg::World> worlds(n);
        for (int i = 0; i < n; ++i) mg::replay(p,worlds[i],tape,out,table,i);
        return 0;
    }
#ifdef __APPLE__
    @autoreleasepool {
        static auto dev = MTLCreateSystemDefaultDevice();
        static auto q = [dev newCommandQueue];
        static id<MTLComputePipelineState> kernel;
        if (!kernel) {
            auto dir = [NSString stringWithUTF8String:root];
            auto src = learners::gridSource(dir);
            if (!q || !src || !learners::appendFile(src,dir,@"bench/learners/reference/replay.h"))
                return 2;
            kernel = learners::pipeline(dev,learners::compile(dev,src),@"run_tape");
            if (!kernel) return 3;
        }
        size_t bytes = n*len*p.width*sizeof(uint16_t);
        auto mode = MTLResourceStorageModeShared;
        auto worlds = [dev newBufferWithLength:n*sizeof(mg::World) options:mode];
        auto input = [dev newBufferWithBytes:tape length:n*len options:mode];
        auto output = [dev newBufferWithLength:bytes options:mode];
        auto rewards = [dev newBufferWithBytes:table length:sizeof(table) options:mode];
        auto cmd = [q commandBuffer];
        auto e = [cmd computeCommandEncoder];
        if (!e || !worlds || !input || !output || !rewards) return 4;
        [e setComputePipelineState:kernel];
        [e setBytes:&p length:sizeof(p) atIndex:0];
        [e setBuffer:worlds offset:0 atIndex:1];
        [e setBuffer:input offset:0 atIndex:2];
        [e setBuffer:output offset:0 atIndex:3];
        [e setBuffer:rewards offset:0 atIndex:4];
        [e dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr,"%s\n",cmd.error.localizedDescription.UTF8String);
            return 5;
        }
        std::memcpy(out,output.contents,bytes);
        return 0;
    }
#else
    (void)root;
    return 6;
#endif
}
