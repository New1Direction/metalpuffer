// Check that no two learners share a random stream. Uses the trainer's own
// generators from src/learners/types.h and envs/minigrid/random.h.
//
//   clang++ -O2 -std=c++20 bench/learners/tests/streams.cpp -o /tmp/streams
//   /tmp/streams FIRST_SEED LEARNERS
#include "../../../src/learners/types.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace learners;
using Wide = std::array<uint64_t,2>;

namespace {
constexpr uint Lanes = 16, Games = 100, Epochs = 4;
constexpr uint Window = 128;    // consecutive action draws compared per training lane
constexpr uint Episodes = 32;   // consecutive resets compared per training lane
constexpr uint MaxLanes = 256;
constexpr uint MaxEpisode = (1u<<23)-1;

[[noreturn]] void stop(const char* message) {
    std::fprintf(stderr,"%s\n",message);
    std::exit(1);
}

template<class T> void unique(std::vector<T>& values, const char* name) {
    std::sort(values.begin(),values.end());
    if (std::adjacent_find(values.begin(),values.end()) != values.end()) stop(name);
}

uint64_t pairAt(uint seed, uint stream, uint t) {
    return (uint64_t(randomWord(seed,stream,t)) << 32) | randomWord(seed,stream,t+1);
}

// Undo gameSeed field by field at the limits the command line allows.
void packing(uint seed) {
    for (uint lane : {0u,1u,Lanes-1,MaxLanes-1}) for (uint episode : {0u,1u,MaxEpisode}) for (bool eval : {false,true}) {
        uint64_t key = gameSeed(seed,lane,episode,eval);
        if (uint(key >> 32) != seed || bool((key >> 31)&1) != eval ||
            uint((key >> 23)&255) != lane || uint(key&MaxEpisode) != episode)
            stop("game seed fields overlap");
    }
}
}

int main(int argc, char** argv) {
    if (argc != 3) stop("Usage: streams FIRST_SEED LEARNERS");
    uint first = uint(std::strtoul(argv[1],nullptr,10));
    uint count = uint(std::strtoul(argv[2],nullptr,10));
    if (!count || count > 16384) stop("Check 1..16384 learners");

    // Any pair of consecutive draws at any offset. Equal pairs would mean
    // that one lane replays part of another lane's stream.
    std::vector<uint64_t> actions;
    std::vector<Wide> domains, increments;
    std::vector<uint64_t> resets;
    actions.reserve(size_t(count)*Lanes*Window);
    for (uint l = 0; l < count; ++l) {
        uint seed = first+l;
        packing(seed);
        auto domain = [&](uint stream) { domains.push_back({pairAt(seed,stream,0),pairAt(seed,stream,2)}); };
        for (uint e = 0; e < Lanes; ++e) {
            for (uint t = 0; t < Window; ++t) actions.push_back(pairAt(seed,e,t));
            domain(e);
        }
        for (uint e = 0; e < Games; ++e) domain(0x10000000u|e);
        for (uint e = 0; e < Epochs; ++e) domain(0x20000000u+e);
        domain(0x30000000u);
        auto game = [&](uint lane, uint episode, bool eval) {
            uint64_t key = gameSeed(seed,lane,episode,eval);
            mg::Random r;
            mg::seed(r,key);
            resets.push_back(key);
            increments.push_back({r.incLo,r.incHi});
        };
        for (uint e = 0; e < Lanes; ++e) for (uint i = 0; i < Episodes; ++i) game(e,i,false);
        for (uint e = 0; e < Games; ++e) game(e,0,true);
    }
    size_t n[] = {actions.size(),domains.size(),resets.size(),increments.size()};
    unique(actions,"two lanes share consecutive action draws");
    unique(domains,"two random streams start the same way");
    unique(resets,"two games share a reset seed");
    unique(increments,"two games share a level generator stream");
    std::printf("{\"first_seed\":%u,\"learners\":%u,\"action_windows\":%zu,\"streams\":%zu,"
                "\"reset_seeds\":%zu,\"level_streams\":%zu,\"collisions\":0}\n",
                first,count,n[0],n[1],n[2],n[3]);
}
