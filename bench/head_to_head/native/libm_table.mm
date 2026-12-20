// Host libm semantics for device fp32 sin/cos. Generate for *all* binary32
// magnitudes in [2^-13,4), independent of Breakout trajectories and policies.
// Each byte holds the two small signed corrections in units of the last place.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <atomic>
#include <vector>
#include <dispatch/dispatch.h>

static const char* kernel = R"msl(
#include <metal_stdlib>
using namespace metal;
kernel void trig(constant uint& start [[buffer(0)]], device float2* sc [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    float x = as_type<float>(start + i);
    sc[i] = float2(precise::sin(x), precise::cos(x));
}
)msl";
static uint32_t bits(float a) { uint32_t b; memcpy(&b,&a,4); return b; }
static float value(uint32_t b) { float a; memcpy(&a,&b,4); return a; }
static void check(bool ok, const char* msg) {
    if (!ok) { fprintf(stderr, "%s\n", msg); exit(3); }
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc != 2) return 2;
        auto device = MTLCreateSystemDefaultDevice();
        auto queue = [device newCommandQueue];
        auto opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        }
        NSError* err = nil;
        auto lib = [device newLibraryWithSource:@(kernel) options:opts error:&err];
        check(lib != nil, err ? err.localizedDescription.UTF8String : "failed to compile");
        auto pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"trig"] error:&err];
        check(pipeline != nil,"pipeline");
        FILE* f = fopen(argv[1],"wb");
        check(f != nullptr,"cannot create math table");
        const uint32_t block = 1u << 20, first = bits(0x1p-13f), end = bits(4.0f);
        auto gpu = [device newBufferWithLength:block*8 options:MTLResourceStorageModeShared];
        std::vector<uint8_t> host(block);
        long hist[2][16]{};
        for (uint32_t start=first; start<end; start+=block) {
            @autoreleasepool {
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pipeline];
                [enc setBytes:&start length:4 atIndex:0];
                [enc setBuffer:gpu offset:0 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(block,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                check(cb.error == nil,"trig dispatch");
                const auto* native = (const float*)gpu.contents;
                auto* dest = host.data();
                dispatch_apply(64, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), ^(size_t k){
                    for (uint32_t i=k*(block/64); i<(k+1)*(block/64); ++i) {
                        float x = value(start+i);
                        int a = (int)(bits(sinf(x)) - bits(native[2*i]));
                        int b = (int)(bits(cosf(x)) - bits(native[2*i+1]));
                        check(a>=-8 && a<8 && b>=-8 && b<8, "trig correction does not fit");
                        dest[i] = (uint8_t)((a+8) | ((b+8)<<4));
                    }
                });
                for (uint8_t d : host) { ++hist[0][d&15]; ++hist[1][d>>4]; }
                check(fwrite(dest,1,block,f)==block,"short write");
            }
        }
        check(fclose(f)==0,"write failure");
        printf("{\"inputs\":%u,\"start_bits\":%u,\"end_bits_exclusive\":%u",end-first,first,end);
        for(int j=0;j<2;++j) {
            printf(",\"%s_ulp_corrections\":{", j ? "cos" : "sin");
            for(int i=0;i<16;++i) printf("%s\"%d\":%ld",i?",":"",i-8,hist[j][i]);
            printf("}");
        }
        float launch = 3.14159265358979323846f/3.25f;
        printf(",\"launch_sin_bits\":%u,\"launch_cos_bits\":%u}\n",bits(sinf(launch)),bits(cosf(launch)));
    }
}
