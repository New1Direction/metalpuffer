#pragma once
#include <cstring>

namespace drive {
int run(int argc, char** argv);
inline bool requested(int argc, char** argv) { return argc > 1 && !std::strcmp(argv[1], "drive"); }
}  // namespace drive
