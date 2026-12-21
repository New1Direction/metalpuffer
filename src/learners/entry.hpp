#pragma once
#include <cstring>

namespace learners {
int run(int argc, char** argv);

inline bool requested(int argc, char** argv) {
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i],"--learners") || !std::strcmp(argv[i],"--minigrid-help") ||
            !std::strcmp(argv[i],"--parallel-sweep") ||
            (!std::strcmp(argv[i],"--env") && i+1 < argc && !std::strncmp(argv[i+1],"minigrid-",9)))
            return true;
    return false;
}
} // namespace learners
