#include <cstring>
#include <vector>
#include "metal_runner.hpp"
#include "physics_sizes.h"
#include "physics_cases.h"

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc < 2 || argc > 3) return 2;
        int first = argc == 3 ? std::atoi(argv[2]) : 0;
        if (first < 0 || first >= MH_CASES) return 2;
        int end = argc == 3 ? first+1 : MH_CASES;
        std::vector<Sample> rows(MH_CASES * MH_SAMPLES);
        if (!std::strcmp(argv[1],"cpu")) {
            for (int id = first; id < end; ++id)
                simulate(id, rows.data() + MH_SAMPLES*id);
        } else if (!std::strcmp(argv[1],"metal") || !std::strcmp(argv[1],"compile")) {
            MetalRunner runner(@"physics_cases", {"physics_sizes.h","physics_cases.h"});
            if (!std::strcmp(argv[1],"compile")) return 0;
            size_t bytes = rows.size()*sizeof(Sample);
            auto output = runner.buffer(bytes);
            auto start = runner.buffer(sizeof(first));
            std::memcpy(start.contents, &first, sizeof(first));
            runner.run(end-first,{output,start});
            std::memcpy(rows.data(), output.contents, bytes);
        } else return 2;
        for (int id = first; id < end; ++id) {
            for (int i = 0; i < steps(id); ++i) {
                const auto& a = rows[id*MH_SAMPLES+i];
                if (!a.ok) {
                    std::fprintf(stderr, "Solver failed in case %d at substep %d\n", id,i+1);
                    return 1;
                }
                std::printf("%d,%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,"
                            "%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n",id,i+1,
                            a.x,a.y,a.z,a.vx,a.vy,a.vz,a.q[0],a.q[1],a.q[2],
                            a.dq[0],a.dq[1],a.dq[2],a.normal);
            }
        }
    }
}
