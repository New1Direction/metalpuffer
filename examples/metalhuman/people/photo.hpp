// The photo look. A small network repaints whoever is up close, every frame, to look photographed. It learned from
// pictures of these same people that a large image model had repainted; see README.md. Weights: photo/look.bin.
#pragma once
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>
#include <algorithm>
#include <stdexcept>
#include <string>

struct Photo {
    static constexpr int Fold = 4, Wide = 48, Deep = 4;  // 4x4 pixels go in as one; how many numbers it keeps for each; blocks in the middle
    static constexpr float Tall = 1024/0.8973f;          // it learned from windows this many pixels tall
    int width, height;                                   // the part of the picture it looks at
    id<MTLBuffer> in, out;
    id<MTLTexture> change;                               // what it wants to add to the picture
    id<MTLComputePipelineState> ask, answer;
    MPSGraphExecutable* net;
    MPSGraphTensorData *question, *reply;

    Photo(id<MTLDevice> device, id<MTLLibrary> code, const std::string& path, int w = 704, int h = 896) : width(w), height(h) {
        NSError* e = nil;
        NSData* file = [NSData dataWithContentsOfFile:@(path.c_str()) options:0 error:&e];
        if (!file) throw std::runtime_error("cannot open "+path);
        for (auto [p,name] : {std::pair{&ask,@"photo_ask"},{&answer,@"photo_answer"}})
            if (!(*p = [device newComputePipelineStateWithFunction:[code newFunctionWithName:name] error:&e])) throw std::runtime_error(e.localizedDescription.UTF8String);
        const int c = Fold*Fold*3, b = Wide, H = h/Fold, W = w/Fold;
        auto g = [MPSGraph new];
        size_t at = 0;
        auto take = [&](size_t n, NSArray<NSNumber*>* shape) {
            if (at+n*2 > file.length) throw std::runtime_error(path+" is too short");
            auto t = [g constantWithData:[file subdataWithRange:NSMakeRange(at,n*2)] shape:shape dataType:MPSDataTypeFloat16];
            at += n*2;
            return t;
        };
        using T = MPSGraphTensor*;
        auto conv = [&](T x, int from, int to, int step = 1) {
            auto d = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:NSUInteger(step) strideInY:NSUInteger(step) dilationRateInX:1 dilationRateInY:1 groups:1
                paddingLeft:1 paddingRight:1 paddingTop:1 paddingBottom:1 paddingStyle:MPSGraphPaddingStyleExplicit dataLayout:MPSGraphTensorNamedDataLayoutNHWC weightsLayout:MPSGraphTensorNamedDataLayoutOIHW];
            T weights = take(size_t(from*to*9),@[@(to),@(from),@3,@3]), bias = take(size_t(to),@[@1,@1,@1,@(to)]);
            return [g additionWithPrimaryTensor:[g convolution2DWithSourceTensor:x weightsTensor:weights descriptor:d name:nil] secondaryTensor:bias name:nil];
        };
        auto on = [&](T x) { return [g reLUWithTensor:x name:nil]; };
        auto add = [&](T x, T y) { return [g additionWithPrimaryTensor:x secondaryTensor:y name:nil]; };
        auto twice = [&](T x, int m, int n) { return [g resizeTensor:x size:@[@(m),@(n)] mode:MPSGraphResizeBilinear centerResult:YES alignCorners:NO layout:MPSGraphTensorNamedDataLayoutNHWC name:nil]; };
        // In the order the weights are stored
        auto shape = @[@1,@(H),@(W),@(c)];
        T x = [g placeholderWithShape:shape dataType:MPSDataTypeFloat16 name:nil];
        T fine = on(conv(x,c,b));
        fine = on(conv(fine,b,b));
        T half = on(conv(fine,b,2*b,2));
        half = on(conv(half,2*b,2*b));
        T deep = on(conv(half,2*b,4*b,2));
        for (int i = 0; i < Deep; ++i) {
            T t = on(conv(deep,4*b,4*b));
            deep = add(deep,on(conv(t,4*b,4*b)));
        }
        T u = add(on(conv(twice(deep,H/2,W/2),4*b,2*b)),half);
        u = on(conv(u,2*b,2*b));
        T v = add(on(conv(twice(u,H,W),2*b,b)),fine);
        v = on(conv(v,b,b));
        T o = conv(v,b,c);
        if (at != file.length) throw std::runtime_error(path+" is too long");
        net = [g compileWithDevice:[MPSGraphDevice deviceWithMTLDevice:device] feeds:@{x:[[MPSGraphShapedType alloc] initWithShape:shape dataType:MPSDataTypeFloat16]} targetTensors:@[o] targetOperations:nil compilationDescriptor:nil];
        in = [device newBufferWithLength:size_t(W*H*c*2) options:MTLResourceStorageModePrivate];
        out = [device newBufferWithLength:size_t(W*H*c*2) options:MTLResourceStorageModePrivate];
        question = [[MPSGraphTensorData alloc] initWithMTLBuffer:in shape:shape dataType:MPSDataTypeFloat16];
        reply = [[MPSGraphTensorData alloc] initWithMTLBuffer:out shape:shape dataType:MPSDataTypeFloat16];
        auto d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:NSUInteger(w) height:NSUInteger(h) mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead|MTLTextureUsageShaderWrite;
        d.storageMode = MTLStorageModePrivate;
        change = [device newTextureWithDescriptor:d];
    }

    struct Place { simd_float2 corner, size; float much; };  // where its part of the picture starts, in pixels; how large; how strongly it shows
    Place place(float w, float h, float much) const {
        float k = h/Tall;  // the head sits in the middle, a little above the centre
        simd_float2 size = simd_make_float2(float(width),float(height))*k;
        return {simd_make_float2(std::round((w-size.x)/2),std::round(h*0.0513f)),size,much};
    }

    // Reads the finished picture; leaves what to add in change. The queue may start on cmd early and hand back a new one.
    void look(id<MTLCommandBuffer> __strong& cmd, id<MTLTexture> picture, const Place& at) {
        auto e = [cmd computeCommandEncoder];
        [e setComputePipelineState:ask];
        [e setTexture:picture atIndex:0];
        [e setBuffer:in offset:0 atIndex:0];
        [e setBytes:&at length:sizeof at atIndex:1];
        uint32_t size[] = {uint32_t(width),uint32_t(height)};
        [e setBytes:size length:sizeof size atIndex:2];
        [e dispatchThreads:MTLSizeMake(size[0],size[1],1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
        [e endEncoding];
        auto c = [MPSCommandBuffer commandBufferWithCommandBuffer:cmd];
        [net encodeToCommandBuffer:c inputsArray:@[question] resultsArray:@[reply] executionDescriptor:nil];
        cmd = c.rootCommandBuffer;
        e = [cmd computeCommandEncoder];
        [e setComputePipelineState:answer];
        [e setTexture:change atIndex:0];
        [e setBuffer:out offset:0 atIndex:0];
        [e setBytes:size length:sizeof size atIndex:1];
        [e dispatchThreads:MTLSizeMake(size[0],size[1],1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
        [e endEncoding];
    }
};
