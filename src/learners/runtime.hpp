#pragma once
#include "config.hpp"
#include "source.hpp"
#include "warm.h"
#include <mach-o/dyld.h>
#include <mach/mach.h>
#include <sys/resource.h>
#include <chrono>
#include <deque>
#include <filesystem>

namespace learners {

inline double now() {
    using Clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

inline NSString* str(const std::string& s) { return [NSString stringWithUTF8String:s.c_str()]; }

inline NSString* sourceRoot() {
    auto fm = NSFileManager.defaultManager;
    auto rel = @"shaders/learners/layout.metal";
    if ([fm fileExistsAtPath:rel]) return fm.currentDirectoryPath;
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr,&size);
    std::vector<char> exe(size);
    if (_NSGetExecutablePath(exe.data(),&size)) fail("Could not locate executable");
    NSString* dir = str(exe.data()).stringByResolvingSymlinksInPath.stringByDeletingLastPathComponent;
    if (![fm fileExistsAtPath:[dir stringByAppendingPathComponent:rel]])
        fail("Run from the MetalPuffer checkout containing shaders/learners");
    return dir;
}

struct Memory {
    size_t peakFootprint = 0, peakRSS = 0, peakGPU = 0;
    void sample(id<MTLDevice> dev) {
        struct rusage ru{};
        if (getrusage(RUSAGE_SELF,&ru) == 0) peakRSS = std::max(peakRSS,size_t(ru.ru_maxrss));
        task_vm_info_data_t info{};
        mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
        if (task_info(mach_task_self(),TASK_VM_INFO,reinterpret_cast<task_info_t>(&info),&count)
                == KERN_SUCCESS) {
            peakFootprint = std::max(peakFootprint,size_t(info.phys_footprint));
            peakFootprint = std::max(peakFootprint,size_t(info.ledger_phys_footprint_peak));
        }
        peakGPU = std::max(peakGPU,size_t(dev.currentAllocatedSize));
    }
};

enum Stage { Init, Roll, Replay, Gae, Loss, Weight, Activation, Temporal, Adam, Orthogonal,
             Eval, StepOnly, Fixed, Pose, Project, Indexed, Warm, OneReplay, OneFirst, StageCount };
inline constexpr const char* stageNames[StageCount] = {
    "initialize","rollout","rescore","advantages","ppo_loss","weight_backward",
    "activation_backward","temporal_backward","adamw","muon","evaluate","step_only","fixed_observations",
    "pose_features","project_poses","indexed_rollout","warm_levels","replay_update","first_update"
};

struct Device {
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> kernels[StageCount]{};
    Memory memory;
    explicit Device() {
        gpu = MTLCreateSystemDefaultDevice();
        if (!gpu) fail("No Metal device available");
        queue = [gpu newCommandQueue];
        if (!queue) fail("Cannot create Metal command queue");
    }

    void build(const Config& c, const Shape& s) {
        @autoreleasepool {
            auto root = sourceRoot();
            auto src = gridSource(root);
            if (!src || !appendFile(src,root,@"src/learners/types.h") || !appendFile(src,root,@"src/learners/warm.h") ||
                !appendFile(src,root,@"src/learners/compact.h"))
                fail("Missing grid or ABI source");
            [src appendFormat:@"\n#define LP_H %d\n#define LP_D %d\n#define LP_N %d\n"
                               "#define LP_A %d\n#define LP_E %d\n#define LP_T %d\n"
                               "#define LP_REC %d\n#define LP_HALF %d\n#define LP_OBS %d\n"
                               "#define LP_ENC %d\n#define LP_ROLL_GROUPS %d\n",
                               s.h,s.d,s.n,s.a,c.envs,c.horizon,int(c.recurrent),int(c.half),
                               c.obs,c.encoding,c.rollGroups()];
            [src appendFormat:@"#define LP_WM %d\n#define LP_WN %d\n#define LP_DN %d\n",
                              c.tileRows,c.tileColumns,c.backColumns];
            [src appendFormat:@"#define LP_CACHE %d\n",int(c.cachePoses())];
            [src appendFormat:@"#define LP_MEMORY_CAMERA %d\n",int(c.memoryCamera())];
            [src appendFormat:@"#define LP_WARM %d\n",int(c.prepareLevels())];
            [src appendFormat:@"#define LP_PAD %d\n",int(c.paddedColumns())];
            [src appendFormat:@"#define LP_HEAD_BLOCK %d\n",c.headBlock()];
            [src appendFormat:@"#define LP_OBS_LANES %d\n",c.observationLanes()];
            [src appendFormat:@"#define LP_X %d\n#define LP_COMPACT %d\n",s.x,int(s.compactInputs())];
            [src appendFormat:@"#define LP_LIVE_D %d\n",std::min(s.x,c.denseInputs(s.d))];
            [src appendFormat:@"#define LP_FUSE %d\n",int(c.batches == 1)];
            [src appendFormat:@"#define LP_REFRESH %d\n",int(c.refresh)];
            [src appendFormat:@"#define LP_ONE_PASS %d\n",s.passLevel];
            [src appendFormat:@"#define LP_ITEMS %d\n",int(c.items)];
            [src appendFormat:@"#define LP_TRACE %d\n",int(c.traceEval)];
            [src appendFormat:@"#define LP_HISTORY %d\n",int(c.history)];
            [src appendFormat:@"#define LP_JOIN %d\n",int(c.joinTemporal())];
            [src appendFormat:@"#define LP_TAB %d\n",int(c.projectPoses())];
            [src appendFormat:@"#define LP_FOLD %d\n#define LP_DUMP %d\n#define LP_SPLIT %d\n",
                              c.foldedGroups(),int(!c.dump.empty()),int(c.splitReplay())];
            const bool room = c.task == mg::MultiRoom && c.obs == Full && c.encoding != Compact &&
                              (c.mode == Train || c.mode == Evaluate);
            if (room) [src appendString:@"#define LP_ROOM_INDEX 1\n"];
            if (c.mode == Train || c.task == mg::DynamicObstacles || room) {
                auto g = c.game();
                [src appendFormat:@"#define LP_FIXED_GAME {%d,%d,%d,%d,%d,%d}\n",
                                  g.task,g.w,g.h,g.limit,g.actions,g.transparent];
            }
            for (NSString* f in @[@"tanh",@"layout",@"observe",@"rollout",@"ppo",@"update",@"one_pass"]) {
                auto file = [NSString stringWithFormat:@"shaders/learners/%@.metal",f];
                if (!appendFile(src,root,file)) fail("Missing Metal training source");
            }
            auto lib = compile(gpu,src);
            if (!lib) fail("Metal compilation failed");
            for (int i = 0; i < StageCount; ++i) {
                if (i == Temporal && !c.recurrent) continue;
                if (i == Activation && (c.joinTemporal() || c.foldedGroups() || c.headBlock())) continue;
                if (i == Orthogonal && !s.muon) continue;
                if ((i == Loss || i == Replay) && !c.usesReplay()) continue;
                if (i == Eval && !c.episodes) continue;
                if ((i == OneReplay && !s.passLevel) || (i == OneFirst && s.passLevel < 2)) continue;
                if (i == Loss && c.refresh) continue;
                if (i == Pose && !c.cachePoses()) continue;
                if (i == Warm && !c.prepareLevels()) continue;
                if ((i == Project || i == Indexed) && !c.projectPoses()) continue;
                if ((i == Roll || i == Replay) && c.projectPoses()) continue;
                if (i == Fixed && c.mode != Inference) continue;
                if (i == StepOnly && c.mode != Environments) continue;
                if (i >= Replay && i <= Orthogonal && c.mode != Train) continue;
                if (i == Roll && c.mode != Train && c.mode != Inference) continue;
                auto k = pipeline(gpu,lib,str(stageNames[i]));
                if (!k || k.threadExecutionWidth != 32) fail("Need 32-lane Metal SIMD groups");
                kernels[i] = k;
            }
        }
    }
};

using Buffer = id<MTLBuffer>;
inline constexpr const char* bufferNames[BufferCount] = {
    "args","hyper","stats","worlds","streams","hidden","actors","weights","m","v",
    "grad","x","delta","gates","heads","records","rewards","scores","atlas","matrix",
    "gram","residual","poses","geometry","poseact","poseids","context","items","eval_actions","levels"
};

// Every tensor in one process shares this budget. It also keeps each FP32
// element index in the shaders below 2^31.
inline constexpr size_t MemoryBudget = 7500000000ull;
// A long evaluation blocks the display and can hit the GPU watchdog.
inline constexpr int EvaluationSlice = 2048;

struct Arena {
    // First-class evaluation buffers. An audit cannot change a training
    // RNG counter, the next training observation or recurrent carry.
    std::array<size_t,BufferCount> bytes{}, extra{};
    Buffer buf[BufferCount]{}, eval[BufferCount]{};
    std::array<NSUInteger,BufferCount> evalOffset{};
    bool reusesActivations = false;
    size_t total = 0;

    Arena(const Config& c, const Shape& s) {
        size_t L = c.learners;
        size_t n = s.rows*L;
        size_t e = round16(c.episodes)*L;
        size_t r = c.half ? 2 : 4;
        size_t params = s.params*L;
        bool train = c.mode == Train;
        bool policy = train || c.mode == Inference;
        bytes[Hyperparameters] = L*sizeof(Hyper);
        bytes[State] = L*sizeof(Stats);
        bytes[Worlds] = n*sizeof(mg::World);
        bytes[Streams] = n*sizeof(Stream);
        if (c.prepareLevels()) bytes[Levels] = n*LevelRing*sizeof(Level);
        if (c.items) {
            bytes[Items] = n*sizeof(ItemTrace);
            extra[Items] = e*sizeof(ItemTrace);
        }
        if (c.history) {
            bytes[Contexts] = n*sizeof(Context);
            extra[Contexts] = e*sizeof(Context);
        }
        bytes[Hidden] = n*s.hidden*4;
        bytes[Master] = params*4;
        bytes[Actors] = params*r;
        bytes[Rewards] = (c.game().limit+1)*4;
        bytes[Atlas] = c.obs >= RGB ? mg::AtlasRows*mg::TileBytes : 0;
        bytes[Evaluation] = std::max(n,e)*sizeof(Score);
        if (c.traceEval) bytes[EvalActions] = e*c.game().limit;
        if (train || !c.resume.empty() || !c.save.empty())
            bytes[Momentum] = bytes[Variance] = params*4;
        if (train) {
            bytes[Gradient] = params*4;
            bytes[Derivatives] = L*s.deltas*r;
            if (c.recurrent && !c.joinTemporal()) bytes[Residual] = L*s.b*s.h*4;
            if (s.muon) {
                bytes[MatrixTemp] = params*8;
                bytes[MatrixGram] = L*s.h*s.h*8;
            }
        }
        if (c.cachePoses()) {
            size_t entries = c.poses();
            if (c.projectPoses()) {
                bytes[PoseAct] = L*entries*s.h*s.n*r;
                bytes[Heads] = L*entries*8*4;
                bytes[PoseIDs] = L*s.slots*sizeof(mg::ushort);
            }
            bytes[Poses] = entries*s.d*r;
            bytes[PoseWorlds] = entries*sizeof(mg::World);
        }
        if (policy) {
            if (!c.projectPoses()) {
                bytes[Activations] = L*s.acts*r;
                bytes[Heads] = L*s.slots*8*4;
            }
            bytes[Records] = L*s.slots*sizeof(Record);
            if (c.recurrent) bytes[Recurrent] = L*(s.n-1)*s.b*(c.joinTemporal() ? 1 : 5)*s.h*4;
        }
        extra[Worlds] = e*sizeof(mg::World);
        extra[Streams] = e*sizeof(Stream);
        extra[Hidden] = e*s.hidden*4;
        extra[Activations] = e*s.x*r;
        reuseActivations(c,s);
        for (int i = 1; i < BufferCount; ++i)
            total += std::max(size_t(4),bytes[i])+extra[i];
    }

    // Every rollout rewrites the activations it reads, and evaluation only
    // runs between rollouts. Its games and inputs can borrow that memory.
    // A dump records the activations, so it keeps separate buffers.
    void reuseActivations(const Config& c, const Shape& s) {
        size_t worlds = (extra[Worlds]+255)&~size_t(255);
        // Fewer stored inputs can leave this buffer a little too small to
        // lend. Growing it costs far less than a second set of games.
        if (s.compactInputs() && c.episodes)
            bytes[Activations] = std::max(bytes[Activations],worlds+extra[Activations]);
        if (c.mode != Train || !c.episodes || !c.dump.empty() ||
            worlds+extra[Activations] > bytes[Activations]) return;
        reusesActivations = true;
        evalOffset[Activations] = worlds;
        extra[Worlds] = extra[Activations] = 0;
    }

    bool fits(id<MTLDevice> gpu) const {
        if (total > std::min<size_t>(MemoryBudget,gpu.recommendedMaxWorkingSetSize)) return false;
        for (int i = 1; i < BufferCount; ++i)
            if (std::max(bytes[i],extra[i]) > gpu.maxBufferLength) return false;
        return true;
    }

    void allocate(Device& dev) {
        if (!fits(dev.gpu)) fail("Requested Metal buffers exceed the working-set budget");
        for (int i = 1; i < BufferCount; ++i) {
            auto make = [&](size_t n) -> Buffer {
                Buffer b = [dev.gpu newBufferWithLength:std::max(n,size_t(4))
                                                options:MTLResourceStorageModeShared];
                if (!b) fail(std::string("Allocation failed for ")+bufferNames[i]);
                b.label = str(bufferNames[i]);
                return b;
            };
            buf[i] = make(bytes[i]);
            eval[i] = extra[i] ? make(extra[i]) : buf[i];
        }
        if (reusesActivations) eval[Worlds] = eval[Activations] = buf[Activations];
        // Pose features depend only on the cohort shape. The scheduler
        // builds them once per arena, so zero padding here and preserve
        // the populated table when evolution resets the learner state.
        if (bytes[Poses]) std::memset(buf[Poses].contents,0,bytes[Poses]);
        dev.memory.sample(dev.gpu);
    }
    template<class T> T* get(int id) const { return static_cast<T*>(buf[id].contents); }
    template<class T> static void compactWeights(T* x, const float* w, const Shape& s) {
        for (int row = 0; row < s.h; ++row)
            for (int slot = 0; slot < s.x; ++slot) x[row*s.x+slot] = T(w[row*s.d+liveColumn(slot)]);
    }
    void refresh(const Config& c, const Shape& s, int l) {
        auto w = get<float>(Master)+l*s.params;
        if (c.half) {
            auto x = get<__fp16>(Actors)+l*s.params;
            for (int i = 0; i < s.params; ++i) x[i] = __fp16(w[i]);
        } else std::memcpy(get<float>(Actors)+l*s.params,w,s.params*sizeof(float));
        if (!s.compactInputs()) return;
        if (c.half) compactWeights(get<__fp16>(Actors)+l*s.params,w,s);
        else compactWeights(get<float>(Actors)+l*s.params,w,s);
    }
    // Optional, task-independent prior for the seven-action interface.
    // Seed four trainable channels with the public front-cell features
    // of the primitive interactions. No condition on mission, pose,
    // inventory, map or level. There is no masking or runtime override.
    static void interactionInit(float* w, const Shape& s, const std::array<float,4>& gain, bool items) {
        std::fill_n(w,4*s.d,0.f);
        for (int k : {mg::Empty,mg::Goal,mg::Floor,mg::Lava}) w[37+k] = 2.f;
        w[156+mg::Open] = 2.f;
        if (items) {
            w[s.d+171] = 2.f;
            w[2*s.d+172] = 2.f;
        } else {
            for (int k : {mg::Key,mg::Ball,mg::Box}) w[s.d+37+k] = 2.f;
            w[2*s.d+37+mg::Empty] = 2.f;
        }
        w[3*s.d+37+mg::Box] = 2.f;
        w[3*s.d+156+mg::Closed] = w[3*s.d+156+mg::Locked] = 2.f;
        auto head = w+s.headParam;
        for (int a = mg::Forward; a <= mg::Done; ++a) head[8*s.h+a] = -2.f;
        for (int j = 0; j < 4; ++j) head[(mg::Forward+j)*s.h+j] = gain[j];
    }
    void init(const Config& c, const Shape& s) {
        // Initialize every persistent slot on both fresh and reused arenas.
        // This includes biases, optimizer state and unused snapshot padding.
        for (int b : {State,Master,Momentum,Variance,Worlds,Streams,Hidden,Contexts,Items,Evaluation,Levels})
            if (bytes[b]) std::memset(buf[b].contents,0,bytes[b]);
        // Only unreachable feature columns are skipped in the folded
        // derivative. No other kernel writes to this gradient buffer.
        if (s.passLevel > 1 || c.foldedGroups() || s.compactInputs()) std::memset(buf[Gradient].contents,0,bytes[Gradient]);
        if (s.rows != c.envs) {
            // A padded matrix row must be safe to gather even though its
            // loss is zero. Only the indexed path reads padded IDs.
            if (bytes[PoseIDs]) std::memset(buf[PoseIDs].contents,0,bytes[PoseIDs]);
            if (c.mode == Inference)
                for (int l = 0; l < c.learners; ++l)
                    std::memset(static_cast<uint8_t*>(buf[Activations].contents)+l*(bytes[Activations]/c.learners),
                                0,s.rows*s.d*(c.half ? 2 : 4));
        }
        std::memcpy(buf[Hyperparameters].contents,c.hyper.data(),bytes[Hyperparameters]);
        for (int t = 0; t <= c.game().limit; ++t)
            get<float>(Rewards)[t] = float(mg::successReward(c.game(),t));
        if (bytes[Atlas]) {
            auto atlas = mg::makeAtlas();
            std::memcpy(buf[Atlas].contents,atlas.data(),atlas.size());
        }
        for (int l = 0; l < c.learners; ++l) {
            auto& st = get<Stats>(State)[l];
            st.beta1Product = st.beta2Product = 1.f;
            float* w = get<float>(Master)+l*s.params;
            for (int i = 0; i <= s.n; ++i) {
                int k = s.inDim(i), m = s.outDim(i);
                int off = s.matrix(i);
                for (int a = 0; a < m; ++a) {
                    float gain = i != s.n ? 1.2f : a == 7 ? float(!c.zeroValue) : a < s.a ? .01f : 0.f;
                    float scale = gain*std::sqrt(3.f/float(k));
                    for (int b = 0; b < k; ++b) {
                        int j = off+a*k+b;
                        w[j] = scale*(2.f*sample01(c.hyper[l].seed,0x30000000u,uint(j))-1.f);
                    }
                }
            }
            if (c.interaction) interactionInit(w,s,c.initialGain,c.items);
            for (size_t a = 0; a < c.actionBias.size(); ++a)
                w[s.headParam+8*s.h+a] = c.actionBias[a];
            refresh(c,s,l);
        }
    }
};

// Stop before compiling or training. Name the largest population of the
// same shape that this Mac accepts.
inline void requireMemory(const Config& c, const Shape& s, const Arena& arena, id<MTLDevice> gpu) {
    if (arena.fits(gpu)) return;
    Config smaller = c;
    int lo = 0, hi = c.learners;
    while (hi-lo > 1) {
        smaller.learners = lo+(hi-lo)/2;
        if (Arena(smaller,s).fits(gpu)) lo = smaller.learners;
        else hi = smaller.learners;
    }
    char text[320];
    double cap = std::min<double>(double(MemoryBudget),double(gpu.recommendedMaxWorkingSetSize));
    std::snprintf(text,sizeof(text),
        "%d learners need %.2f GB of Metal buffers, over the %.2f GB working-set budget or the %.2f GB limit for one buffer. "
        "At most %d learners of this shape fit. Use fewer learners, a shorter horizon or a smaller network",
        c.learners,arena.total/1e9,cap/1e9,gpu.maxBufferLength/1e9,lo);
    fail(text);
}

struct Accounting {
    double gpu[StageCount]{};
    uint64_t dispatches[StageCount]{};
    uint64_t commands = 0, gradientSamples = 0;
    uint64_t optimizerSteps = 0;    // per policy. A learning pass can contain its own Adam step
    // Seconds with at least one command on the GPU. The gap to wall time is dispatch overhead.
    double busy = 0, lastEnd = 0;
};

// About a million decisions per command buffer, and at least one rollout.
inline int rolloutsPerCommand(const Config& c, int active) {
    return c.chunk ? c.chunk :
        int(std::clamp<int64_t>(1048576/(int64_t(active)*c.envs*c.horizon),1,32));
}

struct Submission {
    id<MTLCommandBuffer> command;
    int stage;
};

// The queue is serial. Multiple committed command buffers can be in
// flight while the CPU encodes the next chunk. Profiling deliberately
// uses separate buffers so stage times include any dispatch bubbles.
struct Scheduler {
    Device& dev;
    Arena& arena;
    const Config& c;
    const Shape& s;
    Accounting account;
    std::deque<Submission> inFlight;
    id<MTLCommandBuffer> cmd = nil;
    id<MTLComputeCommandEncoder> encoder = nil;
    Args p{};

    Scheduler(Device& device, Arena& a, const Config& config, const Shape& shape) :
        dev(device),arena(a),c(config),s(shape) {
        p.game = c.game();
        p.learners = p.physical = c.learners;
        p.limit = c.steps;
        p.evaluate = c.episodes;
        p.random = c.random;
        p.blocks = s.rows/16;
        p.mode = c.mode;
    }

    void waitOne() {
        Submission item = inFlight.front();
        inFlight.pop_front();
        auto work = item.command;
        [work waitUntilCompleted];
        if (work.status != MTLCommandBufferStatusCompleted)
            fail(std::string("Metal execution failed: ")+work.error.localizedDescription.UTF8String);
        if (item.stage >= 0) account.gpu[item.stage] += work.GPUEndTime-work.GPUStartTime;
        account.busy += std::max(0.0,work.GPUEndTime-std::max(work.GPUStartTime,account.lastEnd));
        account.lastEnd = std::max(account.lastEnd,work.GPUEndTime);
    }
    void commit(int stage = -1) {
        if (!encoder) return;
        [encoder endEncoding];
        [cmd commit];
        ++account.commands;
        inFlight.push_back({cmd,stage});
        cmd = nil;
        encoder = nil;
        if (int(inFlight.size()) >= c.queue) waitOne();
    }
    void drain() {
        commit();
        while (!inFlight.empty()) waitOne();
        dev.memory.sample(dev.gpu);
    }

    void launch(Stage stage, int x, int y, int threads, bool flat = false) {
        if (!encoder) {
            cmd = [dev.queue commandBuffer];
            encoder = [cmd computeCommandEncoder];
            if (!encoder) fail("Could not start Metal encoder");
            const std::array<NSUInteger,BufferCount> start{};
            bool eval = p.mode == Evaluate;
            [encoder setBuffers:(eval ? arena.eval : arena.buf)+1
                        offsets:(eval ? arena.evalOffset : start).data()+1
                      withRange:NSMakeRange(1,BufferCount-1)];
        }
        auto kernel = dev.kernels[stage];
        if (!kernel || NSUInteger(threads) > kernel.maxTotalThreadsPerThreadgroup)
            fail(std::string("Unsupported threads per group for ")+stageNames[stage]);
        [encoder setComputePipelineState:kernel];
        [encoder setBytes:&p length:sizeof(p) atIndex:Arguments];
        MTLSize grid = MTLSizeMake(x,y,1), block = MTLSizeMake(threads,1,1);
        if (flat) [encoder dispatchThreads:grid threadsPerThreadgroup:block];
        else [encoder dispatchThreadgroups:grid threadsPerThreadgroup:block];
        ++account.dispatches[stage];
        if (c.profile) commit(stage);
    }
    void initialize() {
        launch(Init,p.mode == Evaluate ? c.episodes : c.envs,p.learners,64,true);
        if (p.mode == Inference) launch(Fixed,c.envs,p.learners,64,true);
        drain();
    }
    void evaluate() {
        p.mode = Evaluate;
        p.blocks = round16(c.episodes)/16;
        const int first = p.base, count = p.learners;
        for (int done = 0; done < count; done += p.learners) {
            p.base = first+done;
            p.learners = std::min(EvaluationSlice,count-done);
            launch(Init,c.episodes,p.learners,64,true);
            launch(Eval,p.blocks,p.learners,32*c.rollGroups());
            commit();
        }
        drain();
        p.base = first;
        p.learners = count;
        p.blocks = s.rows/16;
        p.mode = c.mode;
    }
    void update(int valid, int progress) {
        p.valid = valid;
        p.ticks = (valid+c.envs-1)/c.envs;
        if (p.mode == Environments) {
            launch(StepOnly,c.envs,p.learners,64,true);
            return;
        }
        // Charge lookup table generation to the first training interval.
        if (c.cachePoses() && !account.dispatches[Pose]) launch(Pose,c.poses(),1,64,true);
        if (c.prepareLevels()) launch(Warm,c.envs,p.learners,64,true);
        if (c.projectPoses()) {
            launch(Project,c.poses()/16,p.learners,32*c.rollGroups());
            launch(Indexed,c.envs,p.learners,64,true);
        } else launch(Roll,p.blocks,p.learners,32*c.rollGroups());
        if (p.mode == Inference) return;
        if (c.refresh) p.epoch = 0;
        if (s.passLevel < 3) launch(Gae,p.learners,1,128);    // else the first pass does it
        int length = c.horizon/c.batches;
        p.chunks = (p.ticks+length-1)/length;
        int epochs = c.epochsAt(progress);
        account.gradientSamples += uint64_t(valid)*epochs*p.learners;
        for (p.epoch = 0; p.epoch < epochs; ++p.epoch) {
            for (p.sequence = 0; p.sequence < p.chunks; ++p.sequence) {
                p.first = p.sequence*length;
                p.count = std::min(length,p.ticks-p.first);
                p.samples = std::min(valid-p.first*c.envs,p.count*c.envs);
                ++account.optimizerSteps;
                if (s.passLevel > int(p.epoch == 0)) {
                    launch(p.epoch ? OneReplay : OneFirst,p.learners,1,128);
                    if (s.passLevel < 3) launch(Adam,p.learners,1,256);
                    if (s.muon) launch(Orthogonal,p.learners,1,256);
                    continue;
                }
                // The projection is per learner and per weight version.
                // Refresh it after *every* optimizer step before rescoring.
                if (p.sequence || p.epoch) {
                    if (c.projectPoses()) launch(Project,c.poses()/16,p.learners,c.rollGroups()*32);
                    else {
                        int ticks = p.count+int(c.refresh);
                        int parts = c.splitReplay() ? (ticks+ReplaySpan-1)/ReplaySpan : 1;
                        launch(Replay,p.blocks*parts,p.learners,c.rollGroups()*32);
                    }
                }
                if (p.epoch && c.refresh) launch(Gae,p.learners,1,128);
                else if (p.epoch || c.batches != 1) launch(Loss,p.learners,1,128);
                if (int groups = c.foldedGroups()) launch(Weight,groups,p.learners,32);
                else for (p.layer = s.n; p.layer >= 0; --p.layer) {
                    if (c.recurrent && p.layer > 0 && p.layer < s.n) {
                        if (c.joinTemporal()) launch(Temporal,s.rows/8,p.learners,32);
                        else launch(Temporal,s.rows*s.h,p.learners,128,true);
                    }
                    if (p.layer == s.n && c.headBlock()) {
                        launch(Weight,s.h/c.headBlock(),p.learners,32);
                        continue;
                    }
                    if (p.layer == 0 && s.compactInputs()) {
                        launch(Weight,(s.h/LiveTileRows)*((LiveInputs+LiveTileColumns-1)/LiveTileColumns),p.learners,32);
                        continue;
                    }
                    int k = s.inDim(p.layer), m = s.outDim(p.layer);
                    int cols = p.layer == 0 && c.paddedColumns() ?
                        (k+c.tileColumns-1)/c.tileColumns : k/fitTile(k,c.tileColumns);
                    launch(Weight,cols*(m/fitTile(m,c.tileRows)),p.learners,32);
                    if (p.layer > 0 && !c.joinTemporal()) launch(Activation,(p.count*s.rows/16)*(s.h/fitTile(s.h,c.backColumns)),p.learners,32);
                }
                launch(Adam,p.learners,1,256);
                if (s.muon) launch(Orthogonal,p.learners,1,256);
            }
        }
    }
    void interval(int begin, int end) {
        int chunk = rolloutsPerCommand(c,p.learners);
        int at = begin;
        while (at < end) {
            @autoreleasepool {
                for (int i = 0; i < chunk && at < end; ++i) {
                    int valid = std::min(end-at,c.envs*c.horizon);
                    update(valid,at);
                    at += valid;
                }
                commit();
            }
        }
        drain();
    }
};
} // namespace learners
