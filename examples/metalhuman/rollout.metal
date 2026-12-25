// Run one 20 ms interval in each independent world. The host uses the
// same frozen PufferNet inference runtime for this kernel and MuJoCo.
#include "metalhuman.h"
static_assert(sizeof(MhState) == 352, "incorrect CPU/Metal state layout");
kernel void rollout(device MhState* states [[buffer(0)]],
                    device const MhAction* actions [[buffer(1)]],
                    uint tid [[thread_position_in_grid]]) {
    MhState s = states[tid];
    if (s.failure) return;
    X3Model m;
    mh_model(m);
    MhAction a = actions[tid];
    mh_advance(m,s,a);
    states[tid] = s;
}
