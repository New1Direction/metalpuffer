// Check that a prepared FourRooms level is the level the game would have built itself.
//
//   clang++ -O2 -std=c++20 bench/learners/tests/warm.cpp -o /tmp/warm
//   /tmp/warm FIRST_SEED LEVELS
//
// Two copies of one game play the same random actions. One resets with mg::reset, the other swaps in a prepared
// level. Every byte of both games must agree after each reset, including the random generator and the walls.
#include "../../../envs/minigrid/step.h"
#include "../../../src/learners/types.h"
#include "../../../src/learners/warm.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace learners;

namespace {
constexpr uint Lanes = 16, EpisodesPerLane = 64;

[[noreturn]] void stop(const char* message, uint seed, uint lane, uint episode) {
    std::fprintf(stderr,"%s: seed %u, lane %u, episode %u\n",message,seed,lane,episode);
    std::exit(1);
}
}

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr,"Usage: warm FIRST_SEED LEVELS\n"); return 2; }
    uint first = uint(std::strtoul(argv[1],nullptr,10));
    unsigned long long wanted = std::strtoull(argv[2],nullptr,10), levels = 0;
    const mg::Spec spec = mg::registry[mg::FourRooms].spec;
    for (uint seed = first; levels < wanted; ++seed) for (uint lane = 0; lane < Lanes; ++lane) {
        mg::World slow, fast;
        // Bytes past the 19x19 board must stay as they were.
        std::memset(&slow,0xa5,sizeof(slow));
        mg::reset(spec,slow,gameSeed(seed,lane,0,false));
        fast = slow;
        Level ring[LevelRing]{};
        uint draws = 0;
        for (uint episode = 1; episode <= EpisodesPerLane; ++episode, ++levels) {
            for (int t = 0; t < 40 && !slow.term && !slow.trunc; ++t) {
                int action = int(sample01(seed,lane,draws++)*7);
                mg::step(spec,slow,action);
                mg::step(spec,fast,action);
            }
            Level& old = ring[(episode-1)%LevelRing];
            Level& next = ring[episode%LevelRing];
            prepare(spec,old,gameSeed(seed,lane,episode-1,false));
            prepare(spec,next,gameSeed(seed,lane,episode,false));
            if (!ready(next,gameSeed(seed,lane,episode,false))) stop("not prepared",seed,lane,episode);
            if (ready(next,gameSeed(seed+1,lane,episode,false)) || ready(next,gameSeed(seed,lane,episode+LevelRing,false)))
                stop("a level answered to another game's seed",seed,lane,episode);
            mg::reset(spec,slow,gameSeed(seed,lane,episode,false));
            swapLevel(spec,fast,old,next);
            if (std::memcmp(&slow,&fast,sizeof(slow))) stop("levels differ",seed,lane,episode);
            for (int i = 0, objects = 0; i < spec.w*spec.h; ++i)
                if (mg::kind(slow.cells[i]) >= mg::Door && (objects++ || i != next.goal))
                    stop("the goal is not the only object",seed,lane,episode);
        }
    }
    std::printf("PASS %llu levels identical\n",levels);
}
