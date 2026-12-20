// Reuse the existing plugin dispatch, storage, synchronization and log drain.
#define main old_parity_main
#include "breakout_parity.mm"
#undef main
#include "audit.hpp"

int main(int argc, char** argv) {
    @autoreleasepool {
        MetalEnv m;
        return replay_audit::replay(m, argc, argv);
    }
}
