// Use the trainer's own evaluation PufferNet. The trace shader only adds
// stores after heads_sample_rollout computes the action.
#include "metal_ctx.hpp"
#include "eval_protocol.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>

using namespace mp;
static void check(bool ok, const char* msg) {
    if (!ok) { std::fprintf(stderr,"%s\n",msg);std::exit(3); }
}
static double stamp() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static float get(id<MTLBuffer> b, size_t i, bool half) {
    return half ? (float)((_Float16*)b.contents)[i] : ((float*)b.contents)[i];
}
static void put(id<MTLBuffer> b, size_t i, float value, bool half) {
    if (half) ((_Float16*)b.contents)[i]=(_Float16)value;
    else ((float*)b.contents)[i]=value;
}
int main(int argc, char** argv) {
    if (argc!=6) return 2;
    @autoreleasepool {
        const bool timing=!strcmp(argv[2],"speed");
        FILE* f=fopen(argv[1],"rb");
        FILE* out=timing ? nullptr : fopen(argv[2],"wb");
        const uint32_t L=atoi(argv[3]), B=timing?4096:64, H=32, K=120;
        const bool half=!strcmp(argv[4],"fp16");
        check(f && (out||timing) && L<=5,"invalid args");
        MetalCtx ctx;
        check(ctx.init(false),"no Metal");
        PufferNet net;
        net.init(ctx,118,H,L,ActionSpec::discrete(3u),B,0u,0u,0u,half,false,
                 ConvSpec{},false,0u,ARCH_MINGRU,false);
        check(net.load_checkpoint(argv[5]),"native weights");
        if (half) net.sync_weights_to_fp16(ctx);
        const size_t bytes=half?2:4, stride=B*H*bytes;
        auto alloc=[&](size_t len) {
            auto b=[ctx.device newBufferWithLength:len options:MTLResourceStorageModeShared];
            check(b!=nil,"trace allocation");
            std::memset(b.contents,0,len);
            return b;
        };
        auto obs=alloc(B*K*bytes), done=alloc(B*4), rng=alloc(B*sizeof(Pcg32));
        auto act=alloc(4*B), lp=alloc(4*B*4), val=alloc(4*B), mask=alloc(4*B);
        auto carry=alloc(stride*L);
        auto mat=make_mps_matrix(obs,0,B,K,half?MPSDataTypeFloat16:MPSDataTypeFloat32);
        std::vector<float> h(B*H*L);
        long long rounded=0; double max_input=0;
        for(int t=0;t<(timing?6:64);t++) @autoreleasepool {
            float x[64*118], d[64];
            check(fread(x,sizeof x,1,f)==1 && fread(d,sizeof d,1,f)==1,"input");
            for (uint32_t e=0;e<B;++e) {
                ((float*)done.contents)[e]=d[e%64];
                for (int j=0;j<118;++j) {
                    float ref=x[(e%64)*118+j];
                    put(obs,e*K+j,ref,half);
                    double diff=std::fabs((double)ref-get(obs,e*K+j,half));
                    rounded+=diff>0;
                    max_input=std::max(max_input,diff);
                }
            }
            double start=stamp();
            auto cmd=[ctx.queue commandBuffer];
            for (int r=0;r<(timing?128:1);++r) {
                const Tensor* xf=net.encode_rollout_body(cmd,obs,0,K,mat,done,0,carry,0,stride,carry,0);
                auto enc=[cmd computeCommandEncoder];
                net.encode_rollout_heads_sample(enc,xf,rng,0,act,0,lp,0,val,0,mask,0,false,true);
                [enc endEncoding];
            }
            [cmd commit]; [cmd waitUntilCompleted];
            check(!cmd.error,"GPU trace");
            if (timing) {
                printf("%.9f\n",stamp()-start);
                continue;
            }
            float* logits=(float*)lp.contents+B;
            for (size_t i=0;i<h.size();++i) h[i]=get(carry,i,half);
            int32_t sampled[64];
            for (int e=0;e<64;e++) sampled[e]=eval_sample_action(logits+3*e,eval_unit_draw(610003,e,t));
            check(fwrite(logits,12*B,1,out)==1 && fwrite(h.data(),4*h.size(),1,out)==1,"trace write");
            check(fwrite(act.contents,B*4,1,out)==1 && fwrite(sampled,sizeof sampled,1,out)==1,"action write");
        }
        if (!timing) {
            check(!fclose(out),"trace flush");
            printf("inputs %lld %.17g\n",rounded,max_input);
        }
        fclose(f);
    }
}
