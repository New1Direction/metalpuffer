// Host emulation of the CUDA runtime, for testing the CUDA parity harness where there is no NVIDIA GPU.
//
// "Device" memory is host memory and a kernel launch runs every thread of the grid in index order, as the
// portable reference does (an env's lane 0 runs before its other lanes, so __syncwarp is a no-op). The launches
// in breakout.cu, admiral.cu and the harness are rewritten mechanically by the Makefile (EMU_SED) from
//   kernel<<<grid, block[, shmem, stream]>>>(args)   to   puf_emu_launch(kernel, puf_emu_cfg{grid, block, ...})(args)
// Nothing else changes. This tests the harness and PufferLib's host path (puf_vec_create, puf_reset, puf_step)
// on the CPU; it says nothing about a real GPU, whose results only the real CUDA build measures.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <vector>

// sinf/cosf through separate calls, as the reference makes them (breakout_ref.c). Otherwise clang on Apple
// platforms fuses a sinf/cosf pair of the same argument into __sincosf_stret, whose results can differ by an ulp.
// <cmath> comes first so the declarations in math.h are not renamed by these macros.
__attribute__((noinline)) inline float puf_emu_sinf(float x) { return ::sinf(x); }
__attribute__((noinline)) inline float puf_emu_cosf(float x) { return ::cosf(x); }
#define sinf(x) puf_emu_sinf(x)
#define cosf(x) puf_emu_cosf(x)

#define __device__
#define __host__
#define __global__ static
// No storage class: admiral.cu declares "static __constant__", which "static" here would double. breakout.cu's
// plain __constant__ needs no internal linkage either: one translation unit of a build compiles breakout.cu.
#define __constant__
#define __forceinline__ inline __attribute__((always_inline))

struct puf_emu_dim3 {
    unsigned int x = 0, y = 0, z = 0;
};
// One instance in the program (C++17 inline variables). puf_emu_launcher<K>::run, which sets them, is a template
// the linker keeps one copy of when two translation units launch kernels of the same type, as the Admiral
// reference and the emulated Admiral harness do; with static variables each kernel would read its own unit's
// copy, which that run never set.
inline puf_emu_dim3 blockIdx, threadIdx, blockDim;
#define __syncwarp() ((void)0)

typedef void* cudaStream_t;
typedef int cudaError_t;
enum { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2, cudaMemcpyDeviceToDevice = 3 };

struct cudaDeviceProp {
    char name[256];
};

inline cudaError_t cudaMalloc(void** p, size_t n) {
    *p = std::calloc(n ? n : 1, 1);
    return *p ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaFree(void* p) {
    std::free(p);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void* dst, const void* src, size_t n, cudaMemcpyKind) {
    std::memmove(dst, src, n);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void* dst, int v, size_t n) {
    std::memset(dst, v, n);
    return cudaSuccess;
}
template <typename T>
cudaError_t cudaMemcpyToSymbol(T& symbol, const void* src, size_t n) {
    std::memcpy(&symbol, src, n);
    return cudaSuccess;
}
template <typename T>
cudaError_t cudaMemcpyFromSymbol(void* dst, const T& symbol, size_t n) {
    std::memcpy(dst, &symbol, n);
    return cudaSuccess;
}
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline const char* cudaGetErrorString(cudaError_t e) { return e == cudaSuccess ? "no error" : "emulated error"; }
inline cudaError_t cudaGetDevice(int* d) {
    *d = 0;
    return cudaSuccess;
}
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    std::strncpy(p->name, "host emulation (not a GPU)", sizeof(p->name) - 1);
    p->name[sizeof(p->name) - 1] = '\0';
    return cudaSuccess;
}

// Streams and graphs, enough for the harness's speed mode: while a stream is being captured, a launch is recorded,
// with its arguments copied as CUDA copies kernel parameters, and a graph launch replays the records in order.
struct puf_emu_graph {
    std::vector<std::function<void()>> nodes;
};
typedef puf_emu_graph* cudaGraph_t;
typedef puf_emu_graph* cudaGraphExec_t;
enum cudaStreamCaptureMode { cudaStreamCaptureModeGlobal = 0, cudaStreamCaptureModeThreadLocal = 1,
                             cudaStreamCaptureModeRelaxed = 2 };
enum { cudaStreamNonBlocking = 1 };
inline puf_emu_graph* puf_emu_capture = nullptr;
inline int puf_emu_stream_token = 0;
inline cudaError_t cudaStreamCreateWithFlags(cudaStream_t* s, unsigned int) {
    *s = &puf_emu_stream_token;
    return cudaSuccess;
}
inline cudaError_t cudaStreamBeginCapture(cudaStream_t, cudaStreamCaptureMode) {
    puf_emu_capture = new puf_emu_graph();
    return cudaSuccess;
}
inline cudaError_t cudaStreamEndCapture(cudaStream_t, cudaGraph_t* graph) {
    *graph = puf_emu_capture;
    puf_emu_capture = nullptr;
    return cudaSuccess;
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long) {
    *exec = new puf_emu_graph(*graph);
    return cudaSuccess;
}
inline cudaError_t cudaGraphLaunch(cudaGraphExec_t exec, cudaStream_t) {
    for (auto& node : exec->nodes) node();
    return cudaSuccess;
}
inline cudaError_t cudaGraphDestroy(cudaGraph_t graph) {
    delete graph;
    return cudaSuccess;
}

struct puf_emu_cfg {
    long grid = 1, block = 1, shmem = 0;
    cudaStream_t stream = nullptr;
};

template <typename K>
struct puf_emu_launcher {
    K* kernel;
    puf_emu_cfg cfg;
    template <typename... A>
    void operator()(A... args) const {
        if (puf_emu_capture) {
            const puf_emu_launcher self = *this;
            puf_emu_capture->nodes.push_back([self, args...]() { self.run(args...); });
            return;
        }
        run(args...);
    }
    template <typename... A>
    void run(A... args) const {
        blockDim.x = (unsigned)cfg.block;
        for (long b = 0; b < cfg.grid; b++) {
            blockIdx.x = (unsigned)b;
            for (long t = 0; t < cfg.block; t++) {
                threadIdx.x = (unsigned)t;
                kernel(args...);
            }
        }
    }
};

template <typename K>
puf_emu_launcher<K> puf_emu_launch(K* kernel, puf_emu_cfg cfg) {
    return {kernel, cfg};
}
