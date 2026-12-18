// CPU stand-in for the CUDA declarations breakout.cu uses, so the upstream file compiles unchanged as C11.
// Kernels become plain functions; breakout_ref.c runs every thread of a launch in index order.
#pragma once
#include <stdbool.h>
#include <stddef.h>

#define __device__
#define __host__
#define __global__ static
#define __constant__ static
#define __forceinline__ static inline __attribute__((always_inline))
#define __restrict__ restrict

typedef struct {
    unsigned int x, y, z;
} puf_emu_dim3;
static puf_emu_dim3 blockIdx, threadIdx, blockDim;

// Threads run one after another and an env's lane 0 runs before its other lanes, so a warp barrier is a no-op.
#define __syncwarp() ((void)0)

typedef void* cudaStream_t;
