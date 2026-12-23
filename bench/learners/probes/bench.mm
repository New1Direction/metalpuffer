// Research-only kernels. Production speed and quality use the native CLI.
#include "../../../src/learners/source.hpp"
#include "../../../src/learners/types.h"
#include "../../../src/sme2_gemm.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include <dispatch/dispatch.h>

namespace {
using Word = std::uint32_t;
using Half = std::uint16_t;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
constexpr int M = 16, K = 96;

void expect(bool ok, const char* msg) {
    if (ok) return;
    std::fprintf(stderr,"%s\n",msg);
    std::exit(1);
}

double clockNow() {
    auto t = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t.time_since_epoch()).count();
}

struct GPU {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [device newCommandQueue];
    NSString* root = NSFileManager.defaultManager.currentDirectoryPath;

    GPU() { expect(queue!=nil,"No Metal queue"); }

    Buffer make(size_t size, const void* src = nullptr) {
        auto b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
        expect(b!=nil,"Buffer allocation");
        if (src) std::memcpy(b.contents,src,size);
        return b;
    }

    Pipeline build(NSMutableString* src, NSString* file, NSString* name) {
        expect(learners::appendFile(src,root,file),"Read shader");
        auto lib = learners::compile(device,src);
        expect(lib!=nil,"Build probe");
        auto pipeline = learners::pipeline(device,lib,name);
        expect(pipeline && pipeline.threadExecutionWidth==32,"32-lane execution");
        return pipeline;
    }

    template<class Prepare>
    double measure(Pipeline pipeline, MTLSize groups, unsigned threads, int times, Prepare prepare) {
        // Keep individual command buffers short. Include encoding and the
        // synchronization after each chunk in the reported interval.
        double before = clockNow();
        for (int done = 0; done < times; done += 256) {
            @autoreleasepool {
                auto cb = [queue commandBuffer];
                auto enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pipeline];
                prepare(enc);
                for (int j = done; j < std::min(done+256,times); ++j)
                    [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                expect(cb.status==MTLCommandBufferStatusCompleted,"Probe execution");
            }
        }
        return clockNow()-before;
    }
};

struct Work {
    int count, width, stride;
    std::vector<Half> x, weights, transposed, packed, temp;
    std::vector<float> c, ref;

    explicit Work(int n, int h) : count(n), width(h), stride(std::max(h,32)),
        x(n*M*K),weights(n*h*K),transposed(n*h*K),packed(n*stride*K),temp(n*M*K),
        c(n*M*stride),ref(n*M*h) {
        // Dyadic inputs put all partial sums within the FP32 integer
        // significand. Require bitwise identity to the FP64 dot products.
        std::mt19937 rng(20261221);
        std::vector<float> a(x.size()), b(weights.size());
        for (auto& f : a) f = (int(rng()%63)-31)/64.f;
        for (auto& f : b) f = (int(rng()%63)-31)/64.f;
        mp::sme2::f32_to_f16_bits(a.data(),x.data(),a.size());
        mp::sme2::f32_to_f16_bits(b.data(),weights.data(),b.size());
        for (int p = 0; p < n; ++p) {
            auto w = weights.data()+p*h*K;
            mp::sme2::transpose_rm_u16(w,h,K,transposed.data()+p*h*K);
            mp::sme2::pack_rows_u16(w,h,K,packed.data()+p*stride*K);
            for (int i = 0; i < M; ++i) for (int j = 0; j < h; ++j) {
                double sum = 0;
                for (int k = 0; k < K; ++k)
                    sum += double(a[(p*M+i)*K+k])*double(b[(p*h+j)*K+k]);
                ref[(p*M+i)*h+j] = float(sum);
            }
        }
    }

    void validate(const float* data, int columns) const {
        for (int i = 0; i < count*M; ++i) {
            expect(!std::memcmp(data+i*columns,ref.data()+i*width,width*4),"Dot product mismatch");
        }
    }

    void cpu(int workers, bool sme, int repeats) {
        auto compute = ^(size_t index) {
            int start = int(index)*count/workers, end = (int(index)+1)*count/workers;
            for (int r = 0; r < repeats; ++r) {
                for (int p = start; p < end; ++p) {
                    auto input = x.data()+p*M*K;
                    if (sme) {
                        auto tiles = temp.data()+p*M*K;
                        mp::sme2::pack_rows_u16(input,M,K,tiles);
                        mp::sme2::gemm_nt_packed_f16(M,stride,K,tiles,packed.data()+p*stride*K,
                                                     false,c.data()+p*M*stride);
                    } else {
                        mp::sme2::neon_gemm_nn_f16(M,width,K,input,transposed.data()+p*width*K,
                                                   false,c.data()+p*M*width);
                    }
                }
                std::atomic_signal_fence(std::memory_order_seq_cst);
            }
        };
        if (workers==1) compute(0);
        else dispatch_apply(workers,dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),compute);
    }
};

void projection(GPU& d, Pipeline pipeline, int n, int width) {
    Work w(n,width);
    auto x = d.make(w.x.size()*2,w.x.data());
    auto b = d.make(w.weights.size()*2,w.weights.data());
    auto c = d.make(w.ref.size()*4);
    auto bind = [&](id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:x offset:0 atIndex:0];
        [enc setBuffer:b offset:0 atIndex:1];
        [enc setBuffer:c offset:0 atIndex:2];
        [enc setBytes:&width length:4 atIndex:3];
    };
    struct Option { int workers; bool sme; };
    std::vector<Option> options{{0,false},{1,false}};
    for (int threads : {4,10}) if (threads<=n) options.push_back({threads,false});
    if (mp::sme2::available_f16())
        for (int threads : {1,2,4}) if (threads<=n) options.push_back({threads,true});
    std::mt19937 rng(20261223);
    // One validation warmup per shape. Rotate contender order each pass.
    for (int rep = -1; rep < 5; ++rep) {
        std::shuffle(options.begin(),options.end(),rng);
        for (auto o : options) {
            int count = rep<0 ? 1 : std::max(64,65536/n);
            double seconds;
            if (o.workers) {
                std::fill(w.c.begin(),w.c.end(),12345.f);
                auto start = clockNow();
                w.cpu(o.workers,o.sme,count);
                seconds = clockNow()-start;
                w.validate(w.c.data(),o.sme ? w.stride : width);
            } else {
                std::memset(c.contents,0xff,c.length);
                seconds = d.measure(pipeline,MTLSizeMake(width/16,n,1),64,count,bind);
                w.validate((float*)c.contents,width);
            }
            const char* kind = !o.workers ? "metal" : o.sme ? "sme2" : "neon";
            std::printf("{\"probe\":\"projection\",\"method\":\"%s\",\"workers\":%d,\"rep\":%d,"
                        "\"policies\":%d,\"in\":%d,\"hidden\":%d,\"padded\":%d,\"rows\":%d,"
                        "\"repeats\":%d,\"seconds\":%.9f,\"exact\":true}\n",kind,o.workers,rep,n,K,
                        width,o.sme ? w.stride : width,M,count,seconds);
            std::fflush(stdout);
        }
    }
}

constexpr int LaneCount = 512*16;
constexpr int Iterations = 8;
constexpr Word Seed = 2'986'001;
using Counters = std::array<Word,4>;

struct Boards {
    mg::Spec spec;
    std::vector<mg::World> initial,expected;
    std::vector<Counters> counts;

    explicit Boards(int task) : spec(mg::registry[task].spec), initial(LaneCount),
        expected(LaneCount), counts(LaneCount) {
        for (int i = 0; i < LaneCount; ++i) {
            Word key = Seed+i/M, lane = i%M;
            mg::reset(spec,initial[i],learners::gameSeed(key,lane,0,false));
            auto& w = expected[i] = initial[i];
            auto& check = counts[i];
            for (int t = 0; t < Iterations*64; ++t) {
                int a = int(learners::sample01(key,lane,check[0]++)*spec.actions);
                mg::step(spec,w,a);
                check[2] = 31u*check[2] + Word(w.result+1+4*w.term+8*w.trunc+16*w.t);
                expect(!w.error,"Host step");
                if (w.term || w.trunc) {
                    mg::reset(spec,w,learners::gameSeed(key,lane,++check[1],false));
                    expect(!w.error,"Host reset");
                }
            }
        }
    }

    size_t used() const { return offsetof(mg::World,cells)+2*spec.w*spec.h; }
};

enum Operation { Normal, Compact, Private, Columns, Total };
constexpr const char* tags[] = {"aos","compact","thread","soa"};

struct Version {
    Pipeline pipeline;
    int words;
    double compile;
    Buffer memory;

    void setup(GPU& d, int index, const Boards& boards) {
        auto start = clockNow();
        auto src = learners::gridSource(d.root);
        expect(learners::appendFile(src,d.root,@"src/learners/types.h"),"Read world types");
        if (index!=Normal) {
            auto value = [NSString stringWithFormat:@"MaxCells = %d",boards.spec.w*boards.spec.h];
            auto count = [src replaceOccurrencesOfString:@"MaxCells = 625" withString:value
                                                 options:0 range:NSMakeRange(0,src.length)];
            expect(count==1,"World specialization pattern");
        }
        if (index>=Private) {
            auto count = [src replaceOccurrencesOfString:@"#define MG_GLOBAL device"
                                              withString:@"#define MG_GLOBAL thread" options:0
                                                   range:NSMakeRange(0,src.length)];
            expect(count==1,"Address space specialization pattern");
        }
        [src appendFormat:@"\n#define TRANSPOSE %d\n#define PRIVATE_WORLD %d\n",
                          int(index==Columns),int(index>=Private)];
        pipeline = d.build(src,@"bench/learners/probes/worlds.metal",@"steps");
        compile = clockNow()-start;
        words = int(index==Normal ? sizeof(mg::World) : (boards.used()+7)&~size_t(7))/4;
        memory = d.make(LaneCount*words*4);
    }

    // Convert only at measurement boundaries. All kernels keep their
    // chosen representation for every device-to-device round.
    void copy(bool write, bool columns, const Boards& boards) {
        auto bytes = static_cast<char*>(memory.contents);
        for (int i = 0; i < LaneCount; ++i) {
            const auto& source = write ? boards.initial[i] : boards.expected[i];
            auto data = reinterpret_cast<const char*>(&source);
            for (int j = 0; j < words; ++j) {
                auto target = bytes+4*(columns ? j*LaneCount+i : i*words+j);
                if (write) std::memcpy(target,data+4*j,4);
                else if (size_t(j*4)<boards.used())
                    expect(!std::memcmp(data+4*j,target,std::min(size_t(4),boards.used()-4*j)),
                           "World or RNG mismatch");
            }
        }
    }
};

void transport(GPU& d, int task) {
    Boards boards(task);
    auto counters = d.make(LaneCount*sizeof(Counters));
    Version cases[Total];
    std::array<int,Total> order{};
    std::iota(order.begin(),order.end(),0);
    std::mt19937 rng(20261224);
    for (int i : order) cases[i].setup(d,i,boards);
    for (int rep = -1; rep < 5; ++rep) {
        std::shuffle(order.begin(),order.end(),rng);
        for (int i : order) {
            Version& v = cases[i];
            v.copy(true,i==Columns,boards);
            std::memset(counters.contents,0,counters.length);
            double seconds = d.measure(v.pipeline,MTLSizeMake(LaneCount/128,1,1),128,Iterations,
                [&](id<MTLComputeCommandEncoder> enc) {
                    [enc setBuffer:v.memory offset:0 atIndex:0];
                    [enc setBuffer:counters offset:0 atIndex:1];
                    [enc setBytes:&boards.spec length:sizeof(boards.spec) atIndex:2];
                    [enc setBytes:&Seed length:sizeof(Seed) atIndex:3];
                });
            expect(!std::memcmp(counters.contents,boards.counts.data(),counters.length),"Stream or return mismatch");
            v.copy(false,i==Columns,boards);
            std::printf("{\"probe\":\"worlds\",\"method\":\"%s\",\"task\":%d,\"rep\":%d,"
                        "\"bytes_per_lane\":%d,\"lanes\":%d,\"ticks\":%d,\"compile_s\":%.8f,"
                        "\"seconds\":%.9f,\"exact\":true}\n",
                        tags[i],task,rep,4*v.words,LaneCount,Iterations*64,v.compile,seconds);
            std::fflush(stdout);
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        GPU d;
        bool both = argc==1;
        if (argc>2 || (!both && std::strcmp(argv[1],"worlds") && std::strcmp(argv[1],"projection"))) {
            std::fprintf(stderr,"usage: probe [worlds|projection]\n");
            return 2;
        }
        if (both || std::strcmp(argv[1],"projection")==0) {
            auto src = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"];
            auto pipeline = d.build(src,@"bench/learners/probes/probe.metal",@"projection");
            for (int n : {1,16,512}) for (int h : {16,32,64}) {
                @autoreleasepool { projection(d,pipeline,n,h); }
            }
        }
        if (both || std::strcmp(argv[1],"worlds")==0) {
            for (int i : {mg::Empty8,mg::FourRooms,mg::DynamicObstacles}) {
                @autoreleasepool { transport(d,i); }
            }
        }
    }
}
