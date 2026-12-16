// Accuracy of CUDA's sinf/cosf on every angle Breakout uses, compiled with the options PufferLib's build.sh uses
// for its envs (no fast math, so these are the full-precision library functions). Prints JSON with the same
// fields as the Metal check (parity/trig_check.mm); see parity/trig_common.hpp. Usage: trig_check_cuda [--samples N]
#include <cuda_runtime.h>

#include "trig_common.hpp"

__global__ void trig_kernel(const float* x, float* s, float* c, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        s[i] = sinf(x[i]);
        c[i] = cosf(x[i]);
    }
}

__global__ void folded_kernel(float* out) {
    float direction = 3.14159265358979323846f / 3.25f;  // as breakout.cu writes the launch angle
    out[0] = sinf(direction);
    out[1] = cosf(direction);
}

static void check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "trig_check_cuda: %s: %s\n", what, cudaGetErrorString(err));
        std::exit(2);
    }
}

int main(int argc, char** argv) {
    const long n = trig::samples_from_args(argc, argv);
    const std::vector<float> xs = trig::arguments(n);
    const long m = (long)xs.size();
    const size_t bytes = sizeof(float) * (size_t)m;
    float *dx = nullptr, *ds = nullptr, *dc = nullptr, *df = nullptr;
    check(cudaMalloc((void**)&dx, bytes), "malloc");
    check(cudaMalloc((void**)&ds, bytes), "malloc");
    check(cudaMalloc((void**)&dc, bytes), "malloc");
    check(cudaMalloc((void**)&df, 2 * sizeof(float)), "malloc");
    check(cudaMemcpy(dx, xs.data(), bytes, cudaMemcpyHostToDevice), "copy");
    trig_kernel<<<(unsigned)((m + 255) / 256), 256>>>(dx, ds, dc, m);
    folded_kernel<<<1, 1>>>(df);
    check(cudaGetLastError(), "launch");
    check(cudaDeviceSynchronize(), "sync");
    std::vector<float> sv((size_t)m), cv((size_t)m);
    float fo[2];
    check(cudaMemcpy(sv.data(), ds, bytes, cudaMemcpyDeviceToHost), "copy back");
    check(cudaMemcpy(cv.data(), dc, bytes, cudaMemcpyDeviceToHost), "copy back");
    check(cudaMemcpy(fo, df, sizeof(fo), cudaMemcpyDeviceToHost), "copy back");
    int dev = 0;
    cudaDeviceProp prop;
    check(cudaGetDevice(&dev), "device");
    check(cudaGetDeviceProperties(&prop, dev), "properties");
    trig::report("cuda", prop.name, xs, sv.data(), cv.data(), fo[0], fo[1]);
    return 0;
}
