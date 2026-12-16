// Policies the Breakout evaluator can run, each through its own engine's CPU inference code:
//   uniform        all logits zero (a uniform random policy; a fixed point both formats reach with zero weights)
//   puffer:<path>  a PufferLib 5.0 checkpoint (flat fp32 tensors), run by upstream's src/puffercpu.c
//   mpw:<path>     a MetalPuffer policy converted with `metalpuffer --convert <ckpt> <path>.mpw`, run by
//                  MetalPuffer's runtime/puffernet.h
// The evaluator only takes logits from a policy; it samples actions itself, the same way for every policy.
#pragma once
#include <stddef.h>
#include <stdint.h>

#define EVAL_OBS 118
#define EVAL_ACTIONS 3

#ifdef __cplusplus
extern "C" {
#endif

typedef struct EvalPolicy EvalPolicy;

#define EVAL_PUFFER_DEFAULT_HIDDEN 32  // breakout.ini's [policy] hidden_size and num_layers
#define EVAL_PUFFER_DEFAULT_LAYERS 4

typedef struct {
    int puffer_hidden;  // PufferLib's [policy] hidden_size and num_layers (breakout.ini: 32 and 4)
    int puffer_layers;
} EvalPolicyOptions;

// Returns NULL and writes a message into err on failure.
EvalPolicy* eval_policy_open(const char* spec, int n_envs, const EvalPolicyOptions* opt, char* err, size_t err_len);
// obs: [n][EVAL_OBS]; first[i] = 1 when obs i starts an episode (recurrent state is cleared first);
// logits: [n][EVAL_ACTIONS] out.
void eval_policy_forward(EvalPolicy* p, const float* obs, const uint8_t* first, float* logits);
const char* eval_policy_kind(const EvalPolicy* p);  // "uniform", "pufferlib" or "metalpuffer"
void eval_policy_close(EvalPolicy* p);

// Backends, dispatched on the spec prefix by eval_policy.c. Each keeps its engine's code in its own translation unit.
typedef struct PufferPolicy PufferPolicy;
PufferPolicy* puffer_policy_open(const char* path, int n_envs, int hidden, int layers, char* err, size_t err_len);
void puffer_policy_forward(PufferPolicy* p, const float* obs, const uint8_t* first, float* logits);
void puffer_policy_close(PufferPolicy* p);

typedef struct MpwPolicy MpwPolicy;
MpwPolicy* mpw_policy_open(const char* path, int n_envs, char* err, size_t err_len);
void mpw_policy_forward(MpwPolicy* p, const float* obs, const uint8_t* first, float* logits);
void mpw_policy_close(MpwPolicy* p);

#ifdef __cplusplus
}
#endif
