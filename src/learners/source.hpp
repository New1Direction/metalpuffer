#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>

namespace learners {

// Runtime compilation keeps the exact same task implementation on the
// host and GPU. Report compiler errors at the original source locations.
inline bool appendFile(NSMutableString* src, NSString* root, NSString* rel) {
    NSError* error = nil;
    NSString* file = [root stringByAppendingPathComponent:rel];
    NSString* text = [NSString stringWithContentsOfFile:file
                         encoding:NSUTF8StringEncoding error:&error];
    if (!text) {
        std::fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
        return false;
    }
    text = [text stringByReplacingOccurrencesOfString:@"#pragma once" withString:@""];
    [src appendFormat:@"\n#line 1 \"%@\"\n%@\n",rel,text];
    return true;
}

inline NSMutableString* gridSource(NSString* root) {
    auto src = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\n"];
    for (NSString* name in @[@"random.h", @"grid.h", @"levels.h", @"step.h", @"observe.h", @"rgb.h"])
        if (!appendFile(src,root,[@"envs/minigrid" stringByAppendingPathComponent:name])) return nil;
    return src;
}

inline id<MTLLibrary> compile(id<MTLDevice> dev, NSString* src) {
    if (!dev || !src) return nil;
    MTLCompileOptions* opt = [MTLCompileOptions new];
    if (@available(macOS 15.0, *)) {
        opt.mathMode = MTLMathModeSafe;
        opt.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opt.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }
    NSError* error = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opt error:&error];
    if (!lib) std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);
    return lib;
}

inline id<MTLComputePipelineState> pipeline(id<MTLDevice> dev, id<MTLLibrary> lib, NSString* name) {
    auto fn = [lib newFunctionWithName:name];
    if (!fn) { std::fprintf(stderr,"Missing Metal function %s\n",name.UTF8String); return nil; }
    NSError* error = nil;
    auto p = [dev newComputePipelineStateWithFunction:fn error:&error];
    if (!p) std::fprintf(stderr,"%s\n",error.localizedDescription.UTF8String);
    return p;
}
} // namespace learners
