// Drive on the host: the Metal session, the live parent timeline, saved roots, the command
// lattice, and the same transition code compiled for the CPU.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include "../metal_ctx.hpp"
#include "../futures/futures.hpp"

namespace drive {

namespace host {  // shaders/drive.h in C++, for a like-for-like CPU timing
using std::min; using std::max; using std::clamp;
using std::sin; using std::cos; using std::tan; using std::atan; using std::atan2; using std::sqrt; using std::fabs; using std::floor;
#include "../../shaders/drive.h"
}  // namespace host
using host::DriveWorld; using host::DriveAction; using host::DriveConfig; using host::DriveResult; using host::DriveTrace;
using host::DriveActor; using host::DriveAdvance;
#include "reference.h"
constexpr uint32_t kLanes = 10000, kSide = 100, kHorizon = 60, kHold = 4, kRootTick = 40;
extern const char* const kScenes[3];
extern const char* const kEvents[4];

static_assert(sizeof(DriveActor) == 64 && sizeof(DriveWorld) == 640 && sizeof(DriveResult) == 64 && sizeof(DriveTrace) == 24);

struct FixtureRow { int32_t id, candidate, scenario, steps, hit, ego_x, lead_x, ego_v, lead_v, min_gap; };
struct FixtureRoot { int32_t ego_v = 8000, lead_v = 4800, gap = 104001; };

// 100 longitudinal by 100 steering commands. Full brake, coasting, full throttle, straight
// ahead and both full turns are all present, and every pair is distinct.
std::vector<DriveAction> lattice();

// The live world. It advances only through advance() and is copied out by capture().
class Timeline {
public:
    bool init(id<MTLDevice> d, id<MTLCommandQueue> q, id<MTLLibrary> lib, std::string* err);
    bool begin(uint32_t scene, uint32_t seed, uint32_t driver);
    bool advance(uint32_t ticks, std::vector<DriveWorld>* log = nullptr, bool auto_reset = false);
    DriveWorld capture() const { return *static_cast<const DriveWorld*>(live_.contents); }
    void restore(const DriveWorld& w) { std::memcpy(live_.contents, &w, sizeof w); }
private:
    static constexpr uint32_t kLog = 512;
    bool run(id<MTLComputePipelineState> p, const void* args, size_t n);
    id<MTLCommandQueue> queue_ = nil;
    id<MTLComputePipelineState> begin_ = nil, advance_ = nil;
    id<MTLBuffer> live_ = nil, log_ = nil;
};

struct Session {
    mp::MetalCtx ctx;
    mp::GpuMetalPlugin plugin;
    bool open(std::string* err);  // device, queue and plugin only: the trainer's shaders are not needed
    bool engine(futures::Engine* e, uint32_t lanes, uint32_t trace_lanes, uint32_t horizon, std::string* err, id<MTLLibrary> lib = nil);
    bool fixture(futures::Engine* e, std::string* err, id<MTLLibrary> lib = nil);
};

bool check_world(const DriveWorld& w, std::string* err);
bool save_root(const std::string& path, const DriveWorld& w);
bool load_root(const std::string& path, DriveWorld* w, std::string* err);
DriveResult cpu_branch(const DriveWorld& root, DriveAction act, DriveConfig cfg, uint32_t id, uint32_t horizon, std::vector<DriveWorld>* log = nullptr);

struct Distinct { size_t requested = 0, controls = 0, paths = 0; };
Distinct distinct(const futures::Engine& e, uint32_t lanes);  // needs a traced batch in ID order

struct Memory { double footprint_mb, peak_mb, swap_mb; };
Memory memory();
double percentile(std::vector<double> v, double p);

int checks(const std::string& out, const std::string& only);     // checks.mm; only one part if named
int inspect(int argc, char** argv, const std::string& out);      // inspect.mm
int bench(const std::string& out);                               // bench.mm
bool write_replay(const std::string& path, const std::string& title, const DriveWorld& root, const std::vector<DriveWorld>& parent,
                  const futures::Engine& batch, DriveConfig cfg, uint32_t chosen, uint32_t horizon);  // replay.mm
}  // namespace drive
