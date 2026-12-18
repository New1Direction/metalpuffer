#pragma once

#import <Metal/Metal.h>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <string>
#include <vector>

namespace mp {

static inline size_t align256(size_t n) {
    return (n + 255u) & ~size_t(255u);
}

// Lightweight POD-style tensor descriptor bound into a static contiguous UMA Arena.
struct Tensor {
    uint32_t      shape[4]     = {0, 0, 0, 0};
    uint32_t      ndim         = 0;
    size_t        offset_bytes = 0;
    size_t        numel        = 0;
    size_t        elem_bytes   = 4;
    id<MTLBuffer> buf          = nil;
    float*        host_ptr     = nullptr;
    void*         raw_ptr      = nullptr;

    inline size_t byte_size() const { return numel * elem_bytes; }
    inline int32_t* i32_ptr() const { return reinterpret_cast<int32_t*>(raw_ptr); }
    inline uint32_t* u32_ptr() const { return reinterpret_cast<uint32_t*>(raw_ptr); }
    inline uint8_t* u8_ptr() const { return reinterpret_cast<uint8_t*>(raw_ptr); }

    template <typename T>
    inline T* ptr() const { return reinterpret_cast<T*>(raw_ptr); }
};

// Two-phase static contiguous bump allocator backed by a single MTLBuffer.
// Supports both MTLResourceStorageModeShared (CPU+GPU zero-copy UMA) and
// MTLResourceStorageModePrivate (GPU-private lossless memory compression, ~2x MPS GEMM speed!).
struct Arena {
    std::string          name;
    id<MTLBuffer>        buf           = nil;
    size_t               total_bytes   = 0;
    size_t               logical_elems = 0;
    bool                 is_private    = false;
    std::vector<Tensor*> registered;

    void reset() {
        buf = nil;
        total_bytes = 0;
        logical_elems = 0;
        is_private = false;
        registered.clear();
    }

    void reg(Tensor& t, std::initializer_list<uint32_t> dims, size_t elem_bytes = sizeof(float),
             size_t tail_pad_bytes = 0) {
        t = Tensor{};
        t.ndim = static_cast<uint32_t>(dims.size());
        size_t n = 1;
        uint32_t i = 0;
        for (uint32_t d : dims) {
            if (i < 4) t.shape[i++] = d;
            n *= static_cast<size_t>(d);
        }
        t.numel = n;
        t.elem_bytes = elem_bytes;
        t.offset_bytes = align256(total_bytes);
        total_bytes = t.offset_bytes + n * elem_bytes + tail_pad_bytes;
        logical_elems += n;
        registered.push_back(&t);
    }

    void reg_bytes(Tensor& t, size_t num_bytes) {
        t = Tensor{};
        t.ndim = 1;
        t.shape[0] = static_cast<uint32_t>(num_bytes);
        t.numel = num_bytes;
        t.elem_bytes = 1;
        t.offset_bytes = align256(total_bytes);
        total_bytes = t.offset_bytes + num_bytes;
        registered.push_back(&t);
    }

    void finalize(id<MTLDevice> device, const char* label, bool private_mode = false) {
        name = label ? label : "arena";
        is_private = private_mode;
        total_bytes = align256(total_bytes);
        if (total_bytes == 0) total_bytes = 256;
        MTLResourceOptions opts = private_mode ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared;
        buf = [device newBufferWithLength:total_bytes options:opts];
        if (!buf) {
            std::fprintf(stderr, "[metalpuffer] FATAL: failed to allocate %s arena '%s' (%zu bytes)\n",
                         private_mode ? "Private" : "Shared", name.c_str(), total_bytes);
            std::exit(1);
        }
        buf.label = [NSString stringWithUTF8String:name.c_str()];
        if (!private_mode) {
            std::memset(buf.contents, 0, total_bytes);
            uint8_t* base = reinterpret_cast<uint8_t*>(buf.contents);
            for (Tensor* t : registered) {
                t->buf = buf;
                t->raw_ptr = base + t->offset_bytes;
                t->host_ptr = reinterpret_cast<float*>(t->raw_ptr);
            }
        } else {
            for (Tensor* t : registered) {
                t->buf = buf;
                t->raw_ptr = nullptr;
                t->host_ptr = nullptr;
            }
        }
    }

    void clear_gpu(id<MTLCommandBuffer> cmd) const {
        if (!buf || total_bytes == 0) return;
        id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
        [blit fillBuffer:buf range:NSMakeRange(0, total_bytes) value:0];
        [blit endEncoding];
    }

    inline float* host_f32() const {
        return (buf && !is_private) ? reinterpret_cast<float*>(buf.contents) : nullptr;
    }

    inline size_t padded_f32_count() const {
        return total_bytes / sizeof(float);
    }

    inline double mb() const {
        return static_cast<double>(total_bytes) / (1024.0 * 1024.0);
    }
};

} // namespace mp
