// Run the unmodified evaluator repeatedly in small SIMD-aligned groups.
// Only the two keyed draws need global lane IDs. No episode restarts.
#define _POSIX_C_SOURCE 200809L
#include "eval_protocol.h"
static uint64_t first_lane;
#define eval_unit_draw(seed,env,step) eval_unit_draw(seed, (env)+first_lane, step)
#define eval_env_rng(seed,env) eval_env_rng(seed, (env)+first_lane)
#define main reference_main
#include "breakout_eval.c"
#undef main

int main(int argc, char** argv) {
    if (argc != 9) return 2;
    int worker = atoi(argv[1]), workers = atoi(argv[2]), count = atoi(argv[3]);
    if (worker < 0 || worker >= workers || count < 4 || count%4) return 2;
    char file[4096];
    for (int i=4*worker; i<count; i+=4*workers) {
        first_lane = (uint64_t)i;
        int n = snprintf(file,sizeof(file),"%s/%d.csv",argv[4],i);
        if (n < 0 || n >= (int)sizeof(file)) return 2;
        char* cmd[] = {"breakout_eval","--envs","4","--episodes-per-env","1","--max-steps","36000",
            "--policy",argv[5],"--seed",argv[6],"--puffer-hidden",argv[7],"--puffer-layers",argv[8],
            "--episodes-csv",file,NULL};
        int rc = reference_main(sizeof(cmd)/sizeof(cmd[0])-1,cmd);
        if (rc) return rc;
    }
    return 0;
}
