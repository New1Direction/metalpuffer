// The parts of Foundation, Metal and MPS that the engine's training path calls, for running it on Linux.
// apple.mm implements them. No kernel runs: every command the engine sends to the GPU is written down.
#pragma once
#include <mutex>
#include <stddef.h>
#include <stdint.h>
#include <string>
#include <sys/types.h>

#define nil nullptr
typedef signed char BOOL;
typedef long NSInteger;
typedef unsigned long NSUInteger;
typedef double CFTimeInterval;
#define YES ((BOOL)1)
#define NO ((BOOL)0)
typedef struct _NSRange { NSUInteger location, length; } NSRange;
static inline NSRange NSMakeRange(NSUInteger a, NSUInteger b) { return {a, b}; }
typedef struct { unsigned long state; id __unsafe_unretained* itemsPtr; unsigned long* mutationsPtr; unsigned long extra[5]; } NSFastEnumerationState;

@protocol NSObject
@end
__attribute__((objc_root_class)) @interface NSObject <NSObject> { Class isa; }
+ (instancetype)new;
+ (instancetype)alloc;
- (instancetype)init;
- (void)dealloc;
@end
@interface NSString : NSObject { @public std::string text; }
@property(readonly) const char* UTF8String;
+ (instancetype)stringWithUTF8String:(const char*)s;
- (BOOL)isEqualToString:(NSString*)s;
@end
@interface NSConstantString : NSString
@end
@interface NSError : NSObject { @public NSString* what; }
@property(readonly) NSString* localizedDescription;
@end
@interface NSURL : NSObject { @public NSString* path; }
+ (NSURL*)fileURLWithPath:(NSString*)p;
@end
@interface NSData : NSObject
@property(readonly) const void* bytes;
@property(readonly) NSUInteger length;
@end
@interface NSArray<T> : NSObject
@property(readonly) NSUInteger count;
+ (instancetype)arrayWithObjects:(const T[])o count:(NSUInteger)n;
- (unsigned long)countByEnumeratingWithState:(NSFastEnumerationState*)s objects:(id __unsafe_unretained[])b count:(unsigned long)n;
@end
@interface NSDictionary : NSObject { @public NSUInteger n; }
@property(readonly) NSUInteger count;
@end
@interface NSProcessInfo : NSObject
+ (NSProcessInfo*)processInfo;
@property(readonly) unsigned long long physicalMemory;
@property(readonly) NSString* operatingSystemVersionString;
@end
@interface NSFileManager : NSObject
+ (NSFileManager*)defaultManager;
- (BOOL)fileExistsAtPath:(NSString*)p;
@end

typedef struct { NSUInteger width, height, depth; } MTLSize;
static inline MTLSize MTLSizeMake(NSUInteger a, NSUInteger b, NSUInteger c) { return {a, b, c}; }
typedef NSUInteger MTLResourceOptions;
enum : NSUInteger { MTLResourceStorageModeShared = 0, MTLResourceStorageModePrivate = 32, MTLStorageModeShared = 0 };
enum : NSUInteger { MTLPipelineOptionNone = 0 };
enum : NSUInteger { MTLDispatchTypeSerial, MTLDispatchTypeConcurrent };
enum : NSUInteger { MTLBarrierScopeBuffers = 1 };
enum : NSUInteger { MTLCommandBufferStatusCompleted = 4 };
enum : NSUInteger { MTLDataTypeUInt = 33 };
enum : NSUInteger { MTLPixelFormatBGRA8Unorm = 80 };
enum : NSUInteger { MTLCounterSamplingPointAtStageBoundary = 0 };
enum : NSUInteger { MTLLanguageVersion3_1 = (3 << 16) + 1 };
enum : NSInteger { MTLMathModeSafe = 0, MTLMathModeRelaxed, MTLMathModeFast };
enum : NSInteger { MTLMathFloatingPointFunctionsFast = 0, MTLMathFloatingPointFunctionsPrecise };
typedef struct { uint64_t timestamp; } MTLCounterResultTimestamp;
typedef uint64_t MTLTimestamp;
#define MTLCounterErrorValue (~0ull)
extern NSString* const MTLCommonCounterSetTimestamp;

@interface MTLCompileOptions : NSObject
@property NSUInteger languageVersion;
@property NSInteger mathMode, mathFloatingPointFunctions;
@property BOOL fastMathEnabled;
@end
@interface MTLFunctionConstantValues : NSObject { @public std::string values; }
- (void)setConstantValue:(const void*)v type:(NSUInteger)t atIndex:(NSUInteger)i;
@end
@protocol MTLFunction <NSObject>
@property(readonly) NSDictionary* functionConstantsDictionary;
@end
@protocol MTLLibrary <NSObject>
- (id<MTLFunction>)newFunctionWithName:(NSString*)n;
- (id<MTLFunction>)newFunctionWithName:(NSString*)n constantValues:(MTLFunctionConstantValues*)v error:(NSError**)e;
@end
@protocol MTLResource <NSObject>
@property(copy) NSString* label;
@end
@protocol MTLBuffer <MTLResource>
@property(readonly) NSUInteger length;
@property(readonly) void* contents;
@end
@protocol MTLTexture <MTLResource>
@end
@protocol MTLBinaryArchive;
@interface MTLComputePipelineDescriptor : NSObject
@property id<MTLFunction> computeFunction;
@property BOOL threadGroupSizeIsMultipleOfThreadExecutionWidth, supportIndirectCommandBuffers;
@property NSUInteger maxTotalThreadsPerThreadgroup;
@property NSArray* binaryArchives;
@end
@protocol MTLComputePipelineState <NSObject>
@property(readonly) NSUInteger maxTotalThreadsPerThreadgroup, threadExecutionWidth, staticThreadgroupMemoryLength;
@end
@interface MTLBinaryArchiveDescriptor : NSObject
@property NSURL* url;
@end
@protocol MTLBinaryArchive <NSObject>
- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor*)d error:(NSError**)e;
- (BOOL)serializeToURL:(NSURL*)u error:(NSError**)e;
@end
@protocol MTLSharedEvent <NSObject>
@property uint64_t signaledValue;
- (BOOL)waitUntilSignaledValue:(uint64_t)v timeoutMS:(uint64_t)t;
@end
@protocol MTLCounterSet <NSObject>
@property(readonly) NSString* name;
@end
@protocol MTLCounterSampleBuffer <NSObject>
- (NSData*)resolveCounterRange:(NSRange)r;
@end
@interface MTLCounterSampleBufferDescriptor : NSObject
@property id<MTLCounterSet> counterSet;
@property NSUInteger storageMode, sampleCount;
@end
@interface MTLComputePassSampleBufferAttachmentDescriptor : NSObject
@property id<MTLCounterSampleBuffer> sampleBuffer;
@property NSUInteger startOfEncoderSampleIndex, endOfEncoderSampleIndex;
@end
@interface MTLComputePassSampleBufferAttachmentDescriptorArray : NSObject
- (MTLComputePassSampleBufferAttachmentDescriptor*)objectAtIndexedSubscript:(NSUInteger)i;
@end
@interface MTLComputePassDescriptor : NSObject
+ (MTLComputePassDescriptor*)computePassDescriptor;
@property NSUInteger dispatchType;
@property(readonly) MTLComputePassSampleBufferAttachmentDescriptorArray* sampleBufferAttachments;
@end
@protocol MTLCommandEncoder <NSObject>
- (void)endEncoding;
@end
@protocol MTLComputeCommandEncoder <MTLCommandEncoder>
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p;
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i;
- (void)setBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i;
- (void)setBytes:(const void*)b length:(NSUInteger)l atIndex:(NSUInteger)i;
- (void)setTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i;
- (void)setThreadgroupMemoryLength:(NSUInteger)l atIndex:(NSUInteger)i;
- (void)dispatchThreadgroups:(MTLSize)a threadsPerThreadgroup:(MTLSize)b;
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)b indirectBufferOffset:(NSUInteger)o threadsPerThreadgroup:(MTLSize)t;
- (void)dispatchThreads:(MTLSize)a threadsPerThreadgroup:(MTLSize)b;
- (void)memoryBarrierWithScope:(NSUInteger)s;
@end
@protocol MTLBlitCommandEncoder <MTLCommandEncoder>
- (void)fillBuffer:(id<MTLBuffer>)b range:(NSRange)r value:(uint8_t)v;
- (void)copyFromBuffer:(id<MTLBuffer>)a sourceOffset:(NSUInteger)o toBuffer:(id<MTLBuffer>)b destinationOffset:(NSUInteger)p size:(NSUInteger)n;
@end
@protocol MTLCommandBuffer <NSObject>
@property(readonly) NSUInteger status;
@property(readonly) NSError* error;
@property(readonly) CFTimeInterval GPUStartTime, GPUEndTime;
- (id<MTLComputeCommandEncoder>)computeCommandEncoder;
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(NSUInteger)t;
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor*)d;
- (id<MTLBlitCommandEncoder>)blitCommandEncoder;
- (void)encodeSignalEvent:(id<MTLSharedEvent>)e value:(uint64_t)v;
- (void)encodeWaitForEvent:(id<MTLSharedEvent>)e value:(uint64_t)v;
- (void)enqueue;
- (void)commit;
- (void)waitUntilCompleted;
@end
@protocol MTLCommandQueue <NSObject>
- (id<MTLCommandBuffer>)commandBuffer;
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences;
@end
@protocol MTLDevice <NSObject>
@property(readonly) NSString* name;
@property(readonly) NSArray<id<MTLCounterSet>>* counterSets;
- (BOOL)supportsCounterSampling:(NSUInteger)p;
- (id<MTLCounterSampleBuffer>)newCounterSampleBufferWithDescriptor:(MTLCounterSampleBufferDescriptor*)d error:(NSError**)e;
- (void)sampleTimestamps:(MTLTimestamp*)c gpuTimestamp:(MTLTimestamp*)g;
- (id<MTLCommandQueue>)newCommandQueue;
- (id<MTLSharedEvent>)newSharedEvent;
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)l options:(MTLResourceOptions)o;
- (id<MTLLibrary>)newLibraryWithURL:(NSURL*)u error:(NSError**)e;
- (id<MTLLibrary>)newLibraryWithSource:(NSString*)s options:(MTLCompileOptions*)o error:(NSError**)e;
- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor*)d error:(NSError**)e;
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)f error:(NSError**)e;
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)d options:(NSUInteger)o reflection:(void*)r error:(NSError**)e;
@end
extern "C" id<MTLDevice> MTLCreateSystemDefaultDevice(void);

typedef NSUInteger MPSDataType;
enum : NSUInteger { MPSDataTypeFloat16 = 16, MPSDataTypeFloat32 = 32 };
@interface MPSMatrixDescriptor : NSObject { @public std::string shape; }
+ (MPSMatrixDescriptor*)matrixDescriptorWithRows:(NSUInteger)r columns:(NSUInteger)c rowBytes:(NSUInteger)b dataType:(MPSDataType)t;
@end
@interface MPSMatrix : NSObject { @public std::string shape; }
@property(readonly) id<MTLBuffer> data;
@property(readonly) NSUInteger offset;
- (instancetype)initWithBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o descriptor:(MPSMatrixDescriptor*)d;
@end
@interface MPSMatrixMultiplication : NSObject { @public std::string shape; }
- (instancetype)initWithDevice:(id<MTLDevice>)d transposeLeft:(BOOL)l transposeRight:(BOOL)r resultRows:(NSUInteger)m resultColumns:(NSUInteger)n
               interiorColumns:(NSUInteger)k alpha:(double)a beta:(double)b;
- (void)encodeToCommandBuffer:(id<MTLCommandBuffer>)c leftMatrix:(MPSMatrix*)a rightMatrix:(MPSMatrix*)b resultMatrix:(MPSMatrix*)r;
@end

typedef void* dispatch_queue_t;
#define QOS_CLASS_USER_INTERACTIVE 0x21
static inline dispatch_queue_t dispatch_get_global_queue(long, unsigned long) { return nullptr; }
static inline void dispatch_apply(size_t n, dispatch_queue_t, void (^f)(size_t)) { for (size_t i = 0; i < n; ++i) f(i); }
static inline int pthread_set_qos_class_self_np(int, int) { return 0; }
static inline int _NSGetExecutablePath(char* b, uint32_t* n) { if (!b) { *n = 32; return -1; } __builtin_strcpy(b, "/nowhere/metalpuffer"); return 0; }
static inline int sysctlbyname(const char*, void*, size_t*, void*, size_t) { return -1; }
static inline uint64_t mach_absolute_time() { return 0; }
typedef struct { uint32_t numer, denom; } mach_timebase_info_data_t;
static inline int mach_timebase_info(mach_timebase_info_data_t* t) { *t = {1, 1}; return 0; }
typedef struct { uint64_t h[4]; } CC_SHA256_CTX;
typedef uint32_t CC_LONG;
#define CC_SHA256_DIGEST_LENGTH 32
static inline int CC_SHA256_Init(CC_SHA256_CTX* c) { *c = {{1469598103934665603ull, 2, 3, 4}}; return 1; }
static inline int CC_SHA256_Update(CC_SHA256_CTX* c, const void* p, CC_LONG n) { for (CC_LONG i = 0; i < n; ++i) c->h[0] = (c->h[0] ^ ((const uint8_t*)p)[i]) * 1099511628211ull; return 1; }
static inline int CC_SHA256_Final(unsigned char* o, CC_SHA256_CTX* c) { __builtin_memcpy(o, c->h, 32); return 1; }
