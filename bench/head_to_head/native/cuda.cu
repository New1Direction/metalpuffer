#define main old_parity_main
#include "breakout_parity_cuda.cu"
#undef main
#include "audit.hpp"

int main(int argc, char** argv) {
    CudaEnv m;
    return replay_audit::replay(m, argc, argv);
}
