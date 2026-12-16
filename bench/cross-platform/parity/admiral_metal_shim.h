// Lets examples/puffer_admiral.metal compile as C++ for the CPU, so its logic can be checked against the reference
// where no Metal GPU may run (parity/admiral_metal_cpu.cpp). Force-included before the .metal file (-include).
//
// Metal's address-space qualifiers are defined away and the Metal library functions the port calls take their C
// library meaning: precise::sin, precise::cos, asin and sqrt are the host libm's, which the reference calls too.
// So this build checks the port's logic, layout and arithmetic order, not Metal's math library, the Metal
// compiler or a GPU. The real Metal build is compiled and checked by parity/admiral_parity.mm.
//
// No C++ math header may come before the port: <cmath> declares float overloads of sqrt, fmin and the rest, which
// would collide with the ones below.
#pragma once

#define kernel
#define device
#define constant const
#define thread

typedef unsigned int uint;
typedef unsigned char uchar;

extern "C" {
float sinf(float);
float cosf(float);
float asinf(float);
float sqrtf(float);
float fminf(float, float);
float fmaxf(float, float);
float fabsf(float);
}

template <typename T, typename U>
inline T as_type(U u) {
    static_assert(sizeof(T) == sizeof(U), "as_type needs types of one size");
    T t;
    __builtin_memcpy(&t, &u, sizeof(t));
    return t;
}

// One libm call per function, as the reference makes them: clang on Apple platforms would otherwise fuse sinf and
// cosf of one argument into __sincosf_stret, whose results can differ by an ulp (cuda/emu/cuda_runtime.h).
namespace precise {
__attribute__((noinline)) inline float sin(float x) { return ::sinf(x); }
__attribute__((noinline)) inline float cos(float x) { return ::cosf(x); }
}  // namespace precise

inline float asin(float x) { return ::asinf(x); }
inline float sqrt(float x) { return ::sqrtf(x); }
inline float fmin(float a, float b) { return ::fminf(a, b); }
inline float fmax(float a, float b) { return ::fmaxf(a, b); }
inline float fabs(float x) { return ::fabsf(x); }

// admiral_metal_cpu.cpp runs a kernel's threads one after another in index order, so a game's lane 0 has finished
// its reset before the game's other lanes start: the barrier has nothing to wait for.
enum class mem_flags { mem_none, mem_device, mem_threadgroup };
inline void threadgroup_barrier(mem_flags) {}
