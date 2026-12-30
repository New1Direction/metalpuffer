#include "drive.hpp"
#include "entry.hpp"
#include <mach/mach.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unordered_set>

namespace drive {

const char* const kScenes[3] = { "open", "stopped-lead", "stopped-lead-traffic" };
const char* const kEvents[4] = { "live", "crash", "offroad", "goal" };

std::vector<DriveAction> lattice() {
    std::vector<DriveAction> a(kLanes);
    for (uint32_t id = 0; id < kLanes; ++id) {
        const int i = int(id / kSide), j = int(id % kSide);
        a[id].accel = i <= 72 ? float(i - 72) / 72.0f : float(i - 72) / 27.0f;
        a[id].steer = j <= 50 ? float(j - 50) / 50.0f : float(j - 50) / 49.0f;
    }
    return a;
}

static id<MTLComputePipelineState> pipeline(id<MTLDevice> d, id<MTLLibrary> lib, NSString* name, std::string* err) {
    id<MTLFunction> f = [lib newFunctionWithName:name];
    NSError* e = nil;
    id<MTLComputePipelineState> p = f ? [d newComputePipelineStateWithFunction:f error:&e] : nil;
    if (!p && err) *err = std::string("no pipeline for ") + name.UTF8String;
    return p;
}

bool Timeline::init(id<MTLDevice> d, id<MTLCommandQueue> q, id<MTLLibrary> lib, std::string* err) {
    queue_ = q;
    begin_ = pipeline(d, lib, @"drive_begin", err);
    advance_ = pipeline(d, lib, @"drive_advance", err);
    live_ = [d newBufferWithLength:sizeof(DriveWorld) options:MTLResourceStorageModeShared];
    log_ = [d newBufferWithLength:kLog * sizeof(DriveWorld) options:MTLResourceStorageModeShared];
    return begin_ && advance_ && live_ && log_;
}

bool Timeline::run(id<MTLComputePipelineState> p, const void* args, size_t n) {
    id<MTLCommandBuffer> cb = [queue_ commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:p];
    [e setBuffer:live_ offset:0 atIndex:0];
    [e setBytes:args length:n atIndex:1];
    [e setBuffer:log_ offset:0 atIndex:2];
    [e dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted;
}

bool Timeline::begin(uint32_t scene, uint32_t seed, uint32_t driver) {
    const uint32_t args[4] = { scene, seed, driver, 0 };
    return run(begin_, args, sizeof args);
}

bool Timeline::advance(uint32_t ticks, std::vector<DriveWorld>* log, bool auto_reset) {
    if (ticks == 0 || ticks > kLog) return false;
    const DriveAdvance p = { ticks, 1u, auto_reset ? 1u : 0u, { 0.0f, 0.0f } };
    if (!run(advance_, &p, sizeof p)) return false;
    const auto* w = static_cast<const DriveWorld*>(log_.contents);
    if (log) log->insert(log->end(), w, w + ticks);
    return true;
}

bool Session::open(std::string* err) {
    ctx.device = MTLCreateSystemDefaultDevice();
    ctx.queue = [ctx.device newCommandQueue];
    if (!ctx.queue) { *err = "no Metal device"; return false; }
    ctx.device_name = ctx.device.name.UTF8String;
    ctx.shader_dir = ctx.locate_shader_dir();
    if (!plugin.load(ctx, ctx.shader_dir + "/../examples/gpu_drive.metal", false)) { *err = "the Drive plugin did not load"; return false; }
    return true;
}

bool Session::engine(futures::Engine* e, uint32_t lanes, uint32_t trace_lanes, uint32_t horizon, std::string* err, id<MTLLibrary> lib) {
    const futures::Layout l = { "drive", sizeof(DriveWorld), sizeof(DriveConfig), sizeof(DriveAction), sizeof(DriveResult), sizeof(DriveTrace) };
    return e->init(ctx.device, ctx.queue, lib ? lib : plugin.lib, l, lanes, trace_lanes, horizon, err);
}

bool Session::fixture(futures::Engine* e, std::string* err, id<MTLLibrary> lib) {
    const futures::Layout l = { "fixture", sizeof(FixtureRoot), sizeof(uint32_t), sizeof(DriveAction), sizeof(FixtureRow), 8 };
    return e->init(ctx.device, ctx.queue, lib ? lib : plugin.lib, l, kLanes + 1, 1, kHorizon, err);
}

bool check_world(const DriveWorld& w, std::string* err) {
    const auto bad = [&](const char* why) { *err = why; return false; };
    if (w.actors == 0 || w.actors > DRIVE_ACTORS) return bad("root has an invalid vehicle count");
    if (w.lanes == 0 || w.lanes > 1024 || w.scene >= host::DRIVE_SCENES || w.status > host::DRIVE_GOAL) return bad("root has an invalid scene");
    uint32_t seen = 0;
    for (uint32_t i = 0; i < w.actors; ++i) {
        const DriveActor& a = w.a[i];
        const float f[] = { a.x, a.y, a.yaw, a.v, a.accel, a.steer, a.v_des, a.headway, a.pending[0], a.pending[1], a.pending[2], a.pending[3] };
        for (float x : f) if (!std::isfinite(x)) return bad("root contains a value that is not finite");
        if (a.v < 0 || a.v_des <= 0) return bad("root has an invalid speed");
        if (a.reaction >= DRIVE_QUEUE || a.lane >= w.lanes || a.id >= DRIVE_ACTORS || (seen >> a.id & 1u)) return bad("root has an invalid vehicle");
        seen |= 1u << a.id;
    }
    if (w.a[0].kind != host::DRIVE_EGO || w.a[0].id != 0) return bad("the first vehicle must be the ego");
    if (!std::isfinite(w.goal_x) || !std::isfinite(w.min_clear)) return bad("root contains a value that is not finite");
    return true;
}

struct RootHeader { uint32_t magic = 0x5244504Du, version = DRIVE_VERSION, bytes = sizeof(DriveWorld), spare = 0; uint64_t digest = 0; };

bool save_root(const std::string& path, const DriveWorld& w) {
    RootHeader h;
    h.digest = futures::digest(&w, sizeof w);
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) return false;
    const bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 && std::fwrite(&w, sizeof w, 1, f) == 1;
    return std::fclose(f) == 0 && ok;
}

bool load_root(const std::string& path, DriveWorld* w, std::string* err) {
    RootHeader h, want;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { *err = "cannot open " + path; return false; }
    const bool whole = std::fread(&h, sizeof h, 1, f) == 1 && std::fread(w, sizeof *w, 1, f) == 1 && std::fgetc(f) == EOF;
    std::fclose(f);
    if (!whole || h.magic != want.magic) { *err = "not a Drive root file"; return false; }
    if (h.version != want.version || h.bytes != want.bytes) { *err = "root file is from another version"; return false; }
    if (h.digest != futures::digest(w, sizeof *w)) { *err = "root file is damaged"; return false; }
    return check_world(*w, err);
}

DriveResult cpu_branch(const DriveWorld& root, DriveAction act, DriveConfig cfg, uint32_t id, uint32_t horizon, std::vector<DriveWorld>* log) {
    using namespace host;
    DriveWorld w = root;
    DriveScan q;
    w.min_clear = DRIVE_CLEAR_MAX;
    drive_scan(w, q);
    const float start = q.cx[0];
    float effort = 0, time = 0, impact = 0, last = w.a[0].accel;
    uint32_t hit = 0, steps = 0;
    if (w.status == DRIVE_LIVE && drive_touching(w, hit)) { w.status = DRIVE_CRASH; w.min_clear = 0; }
    if (log) log->push_back(w);
    while (w.status == DRIVE_LIVE && steps < horizon) {
        const DriveAction u = (cfg.driver == DRIVE_HOLD || steps < cfg.hold) ? act : drive_scripted(w, q);
        const float steer = w.a[0].steer;
        const DriveTick r = drive_tick(w, q, u);
        effort += std::fabs(w.a[0].accel - last) + 20.0f * std::fabs(w.a[0].steer - steer);
        last = w.a[0].accel;
        time += r.frac * DRIVE_DT;
        hit = r.hit; impact = r.impact;
        drive_scan(w, q);
        ++steps;
        if (log) log->push_back(w);
    }
    return { id, w.status, steps, hit, time, q.cx[0], q.cy[0], w.a[0].yaw, w.a[0].v, w.min_clear, impact, effort,
             drive_score(w.status, q.cx[0] - start, w.min_clear, effort), act.accel, act.steer, drive_fingerprint(w) };
}

Distinct distinct(const futures::Engine& e, uint32_t lanes) {
    std::unordered_set<std::string> asked, controls, paths;  // compares whole strings, so a hash collision cannot merge two
    const DriveResult* r = e.results<DriveResult>();
    for (uint32_t id = 0; id < lanes; ++id) {
        const DriveTrace* t = e.path<DriveTrace>(id);
        std::string c, p;
        for (uint32_t s = 1; s <= r[id].steps; ++s) {
            c.append(reinterpret_cast<const char*>(&t[s].accel), 8);
            const int32_t q[3] = { int32_t(std::lround(t[s].x * 100)), int32_t(std::lround(t[s].y * 100)), int32_t(std::lround(t[s].yaw * 1800 / M_PI)) };
            p.append(reinterpret_cast<const char*>(q), sizeof q);
        }
        asked.emplace(reinterpret_cast<const char*>(&r[id].accel), 8);
        controls.insert(std::move(c));
        paths.insert(std::move(p));
    }
    return { asked.size(), controls.size(), paths.size() };
}

Memory memory() {
    task_vm_info_data_t v{};
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&v), &n);
    xsw_usage s{};
    size_t len = sizeof s;
    sysctlbyname("vm.swapusage", &s, &len, nullptr, 0);
    return { double(v.phys_footprint) / 1048576, double(v.ledger_phys_footprint_peak) / 1048576, double(s.xsu_used) / 1048576 };
}

double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[size_t(std::ceil(p * double(v.size()))) - (p > 0 ? 1 : 0)];
}

int run(int argc, char** argv) {
    const std::string verb = argc > 2 ? argv[2] : "";
    const bool policy = verb == "train" || verb == "plan";
    std::string out = "runs/drive/" + verb, only;
    for (int i = 3; i < argc; i += 2) {
        const std::string key = argv[i];
        if (i + 1 == argc || !argv[i + 1][0] || !std::strncmp(argv[i + 1], "--", 2)) {
            std::fprintf(stderr, "%s needs a value\n", key.c_str());
            return 2;
        }
        if (key == "--out") out = argv[i + 1];
        else if (verb == "check" && key == "--only") only = argv[i + 1];
        else if (verb != "inspect" && !policy) {
            std::fprintf(stderr, "unknown option %s for drive %s\n", key.c_str(), verb.c_str());
            return 2;
        }
    }
    NSError* e = nil;
    if ((verb == "check" || verb == "inspect" || verb == "bench" || policy) &&
        ![[NSFileManager defaultManager] createDirectoryAtPath:@(out.c_str()) withIntermediateDirectories:YES attributes:nil error:&e]) {
        std::fprintf(stderr, "cannot write to %s: %s\n", out.c_str(), e.localizedDescription.UTF8String);
        return 1;
    }
    if (policy) return policy_command(argc, argv, out);
    if (verb == "check") return checks(out, only);
    if (verb == "inspect") return inspect(argc, argv, out);
    if (verb == "bench") return bench(out);
    std::fprintf(stderr, "usage: metalpuffer drive inspect [--scene open|stopped-lead|stopped-lead-traffic] [--seed N] [--root file]\n"
                         "                                 [--futures N] [--horizon N] [--hold N] [--controller scripted|fixed] [--out dir]\n"
                         "       metalpuffer drive train [--iterations N] [--seed N] [--out dir]\n"
                         "       metalpuffer drive plan --policy file.mpw [--proposals N] [--seed N] [--back metres] [--out dir]\n"
                         "       metalpuffer drive bench [--out dir]\n"
                         "       metalpuffer drive check [--only physics|parity|fan-out|trainer|mutants] [--out dir]\n");
    return 2;
}

}  // namespace drive
