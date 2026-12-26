// See apple.h. The log has one line per event, in the order the engine caused it:
//   L library   P pipeline   C one command buffer, with everything encoded in it
// Set FAKE_METAL_LOG to a file name. FAKE_METAL_COST=1 makes libraries, pipelines and the device take about as long
// as they did on an M4, to see what overlaps. That is a model and proves nothing about a Mac.
#import "apple.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <set>
#include <thread>
#include <unistd.h>
#include <vector>
extern "C" {
id class_createInstance(Class, size_t);
id object_dispose(id);
id objc_retain_fast_np(id);
void objc_release_fast_np(id);
id objc_autorelease(id);
}
using std::string;
using std::to_string;

static std::mutex gate;
static void note(const string& s) {
    static FILE* f = getenv("FAKE_METAL_LOG") ? fopen(getenv("FAKE_METAL_LOG"), "w") : nullptr;
    std::lock_guard<std::mutex> hold(gate);
    if (f) fputs((s + "\n").c_str(), f), fflush(f);
}
static string hash(const void* p, size_t n) {
    uint64_t h = 1469598103934665603ull ^ n, w = 0;
    const uint8_t* b = (const uint8_t*)p;
    for (; n >= 8; n -= 8, b += 8) memcpy(&w, b, 8), h = (h ^ w) * 1099511628211ull, h ^= h >> 29;
    for (; n; --n) h = (h ^ *b++) * 1099511628211ull;
    char s[20];
    snprintf(s, sizeof s, "%016llx", (unsigned long long)h);
    return s;
}
using Clock = std::chrono::steady_clock;
static void cost(double ms, Clock::time_point from = Clock::now()) {
    static const bool on = getenv("FAKE_METAL_COST") != nullptr;
    const auto until = from + std::chrono::duration<double, std::milli>(ms);
    if (on && ms > 1) std::this_thread::sleep_until(until);
    while (on && Clock::now() < until) {}  // a sleep takes far longer than the 32 us of a pipeline
}
static NSError* error(const string& s) { NSError* e = [NSError new]; e->what = [NSString stringWithUTF8String:s.c_str()]; return e; }

@implementation NSObject
+ (instancetype)alloc { return class_createInstance(self, 0); }
+ (instancetype)new { return [[self alloc] init]; }
- (instancetype)init { return self; }
- (void)_ARCCompliantRetainRelease {}
- (void)dealloc { object_dispose(self); }
@end
@implementation NSString
+ (instancetype)stringWithUTF8String:(const char*)s { NSString* r = [NSString new]; r->text = s; return r; }
- (const char*)UTF8String { return text.c_str(); }
- (BOOL)isEqualToString:(NSString*)s { return !strcmp(self.UTF8String, s.UTF8String); }
@end
struct Literal { void* isa; uint32_t flags, length, size, hash; const char* data; };  // clang's layout for @"..."
@implementation NSConstantString
- (const char*)UTF8String { return ((__bridge Literal*)self)->data; }
@end
@implementation NSError
- (NSString*)localizedDescription { return what; }
@end
@implementation NSURL
+ (NSURL*)fileURLWithPath:(NSString*)p { NSURL* u = [NSURL new]; u->path = p; return u; }
@end
@implementation NSData
- (const void*)bytes { return nullptr; }
- (NSUInteger)length { return 0; }
@end
@implementation NSArray { std::vector<id> items; }
+ (instancetype)arrayWithObjects:(const id[])o count:(NSUInteger)n { NSArray* a = [NSArray new]; a->items.assign(o, o + n); return a; }
- (NSUInteger)count { return items.size(); }
- (unsigned long)countByEnumeratingWithState:(NSFastEnumerationState*)s objects:(id __unsafe_unretained[])b count:(unsigned long)n {
    static unsigned long same = 0;
    unsigned long k = 0;
    s->mutationsPtr = &same;
    s->itemsPtr = b;
    for (; k < n && s->state < items.size(); ++k) b[k] = items[s->state++];
    return k;
}
@end
@implementation NSDictionary
- (NSUInteger)count { return n; }
@end
@implementation NSProcessInfo
+ (NSProcessInfo*)processInfo { return [NSProcessInfo new]; }
- (unsigned long long)physicalMemory { return 16ull << 30; }
- (NSString*)operatingSystemVersionString { return [NSString stringWithUTF8String:"fake"]; }
@end
@implementation NSFileManager
+ (NSFileManager*)defaultManager { return [NSFileManager new]; }
- (BOOL)fileExistsAtPath:(NSString*)p { return access(p.UTF8String, F_OK) == 0; }
@end

NSString* const MTLCommonCounterSetTimestamp = @"timestamp set";
@implementation MTLCompileOptions
- (instancetype)init {  // Apple's defaults
    self.mathMode = MTLMathModeFast;
    self.fastMathEnabled = YES;
    return self;
}
@end
@implementation MTLFunctionConstantValues
- (void)setConstantValue:(const void*)v type:(NSUInteger)t atIndex:(NSUInteger)i { values += " " + to_string(i) + ":" + to_string(t) + "=" + to_string(*(const uint32_t*)v); }
@end
@interface Function : NSObject <MTLFunction> { @public string what; NSUInteger optional; }
@end
@implementation Function
- (NSDictionary*)functionConstantsDictionary { NSDictionary* d = [NSDictionary new]; d->n = optional; return d; }
@end
@interface Library : NSObject <MTLLibrary> { @public string source, key; std::set<string> kernels; bool optional; }
- (void)index;
@end
static bool word(char c) { return isalnum((unsigned char)c) || c == '_'; }
@implementation Library
// Every name that follows "kernel void", also inside the macros that define a kernel for each number format.
- (void)index {
    for (size_t at = 0; (at = source.find("kernel void ", at)) != string::npos;) {
        size_t a = at += 12, b = a;
        while (b < source.size() && word(source[b])) ++b;
        kernels.insert(source.substr(a, b - a));
    }
    optional = source.find("function_constant(") != string::npos;
    // MACRO(NAME, ...) at the start of a line
    for (size_t at = 0; (at = source.find('\n', at)) != string::npos;) {
        size_t a = ++at, b;
        while (a < source.size() && word(source[a])) ++a;
        if (a == at || source[a] != '(') continue;
        for (++a; a < source.size() && source[a] != ')' && source[a] != '\n'; a = b + (b == a)) {
            for (b = a; b < source.size() && word(source[b]); ++b) {}
            if (b > a) kernels.insert(source.substr(a, b - a));
        }
    }
}
- (id<MTLFunction>)newFunctionWithName:(NSString*)n {
    const string s = n.UTF8String;
    if (!kernels.count(s)) return nil;
    Function* f = [Function new];
    f->what = s + "@" + key;
    f->optional = optional;
    return f;
}
- (id<MTLFunction>)newFunctionWithName:(NSString*)n constantValues:(MTLFunctionConstantValues*)v error:(NSError**)e {
    Function* f = (Function*)[self newFunctionWithName:n];
    if (f) f->what += "{" + v->values + " }";
    else if (e) *e = error(string("no function ") + n.UTF8String);
    return f;
}
@end
@interface Buffer : NSObject <MTLBuffer> { @public string name; void* data; NSUInteger bytes; bool hidden; }
@end
@implementation Buffer
@synthesize label;
- (NSUInteger)length { return bytes; }
- (void*)contents { return hidden ? nullptr : data; }
- (void)dealloc { free(data); }
@end
@implementation MTLComputePipelineDescriptor
@end
@interface Pipeline : NSObject <MTLComputePipelineState> { @public string what; }
@end
@implementation Pipeline
- (NSUInteger)maxTotalThreadsPerThreadgroup { return 1024; }
- (NSUInteger)threadExecutionWidth { return 32; }
- (NSUInteger)staticThreadgroupMemoryLength { return 0; }
@end
@implementation MTLBinaryArchiveDescriptor
@end
@interface Archive : NSObject <MTLBinaryArchive> { @public std::set<string> held; }
@end
@implementation Archive
- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor*)d error:(NSError**)e { held.insert(((Function*)d.computeFunction)->what); return YES; }
- (BOOL)serializeToURL:(NSURL*)u error:(NSError**)e {
    FILE* f = fopen(u->path.UTF8String, "w");
    if (!f) return NO;
    for (const string& s : held) fprintf(f, "%s\n", s.c_str());
    fclose(f);
    return YES;
}
@end
@interface Event : NSObject <MTLSharedEvent>
@end
@implementation Event
@synthesize signaledValue;
- (BOOL)waitUntilSignaledValue:(uint64_t)v timeoutMS:(uint64_t)t { return self.signaledValue >= v; }
@end
@implementation MTLCounterSampleBufferDescriptor
@end
@implementation MTLComputePassSampleBufferAttachmentDescriptor
@end
@implementation MTLComputePassSampleBufferAttachmentDescriptorArray
- (MTLComputePassSampleBufferAttachmentDescriptor*)objectAtIndexedSubscript:(NSUInteger)i { return nil; }
@end
@implementation MTLComputePassDescriptor
+ (MTLComputePassDescriptor*)computePassDescriptor { return [MTLComputePassDescriptor new]; }
- (MTLComputePassSampleBufferAttachmentDescriptorArray*)sampleBufferAttachments { return nil; }
@end

static string size(MTLSize s) { return to_string(s.width) + "x" + to_string(s.height) + "x" + to_string(s.depth); }
@interface Commands : NSObject <MTLCommandBuffer> { @public string log; std::map<string, Buffer*> used; std::vector<std::pair<id<MTLSharedEvent>, uint64_t>> signals; }
@end
@interface Encoder : NSObject <MTLComputeCommandEncoder, MTLBlitCommandEncoder> { @public Commands* to; }
@end
static string use(Commands* c, id<MTLBuffer> b, NSUInteger o) {
    if (!b) return "none";
    Buffer* f = (Buffer*)b;
    c->used[f->name] = f;
    return f->name + "+" + to_string(o);
}
@implementation Encoder
- (void)endEncoding { to->log += "\n  end"; }
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p { to->log += "\n  pipeline " + (p ? ((Pipeline*)p)->what : string("NONE")); }
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i { to->log += "\n  buffer " + to_string(i) + " " + use(to, b, o); }
- (void)setBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i { to->log += "\n  offset " + to_string(i) + " " + to_string(o); }
- (void)setBytes:(const void*)b length:(NSUInteger)l atIndex:(NSUInteger)i { to->log += "\n  bytes " + to_string(i) + " " + to_string(l) + " " + hash(b, l); }
- (void)setTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i { to->log += "\n  texture"; }
- (void)setThreadgroupMemoryLength:(NSUInteger)l atIndex:(NSUInteger)i { to->log += "\n  local " + to_string(i) + " " + to_string(l); }
- (void)dispatchThreadgroups:(MTLSize)a threadsPerThreadgroup:(MTLSize)b { to->log += "\n  groups " + size(a) + " of " + size(b); }
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)b indirectBufferOffset:(NSUInteger)o threadsPerThreadgroup:(MTLSize)t {
    to->log += "\n  indirect groups " + use(to, b, o) + " of " + size(t);
}
- (void)dispatchThreads:(MTLSize)a threadsPerThreadgroup:(MTLSize)b { to->log += "\n  threads " + size(a) + " by " + size(b); }
- (void)memoryBarrierWithScope:(NSUInteger)s { to->log += "\n  barrier " + to_string(s); }
- (void)fillBuffer:(id<MTLBuffer>)b range:(NSRange)r value:(uint8_t)v {
    to->log += "\n  fill " + use(to, b, r.location) + " " + to_string(r.length) + " " + to_string(v);
    memset((char*)((Buffer*)b)->data + r.location, v, r.length);
}
- (void)copyFromBuffer:(id<MTLBuffer>)a sourceOffset:(NSUInteger)o toBuffer:(id<MTLBuffer>)b destinationOffset:(NSUInteger)p size:(NSUInteger)n {
    to->log += "\n  copy " + use(to, a, o) + " " + use(to, b, p) + " " + to_string(n);
    memmove((char*)((Buffer*)b)->data + p, (char*)((Buffer*)a)->data + o, n);
}
@end
@implementation Commands
- (id)encoder:(string)kind { log += "\n " + kind; Encoder* e = [Encoder new]; e->to = self; return e; }
- (id<MTLComputeCommandEncoder>)computeCommandEncoder { return [self encoder:"compute"]; }
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(NSUInteger)t { return [self encoder:"compute, type " + to_string(t)]; }
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor*)d { return [self encoder:"compute, sampled"]; }
- (id<MTLBlitCommandEncoder>)blitCommandEncoder { return [self encoder:"blit"]; }
- (void)encodeSignalEvent:(id<MTLSharedEvent>)e value:(uint64_t)v { log += "\n signal " + to_string(v); signals.push_back({e, v}); }
- (void)encodeWaitForEvent:(id<MTLSharedEvent>)e value:(uint64_t)v { log += "\n wait " + to_string(v); }
- (void)enqueue { note("Q"); }
- (void)commit {
    // What the engine itself wrote into every buffer this command buffer may read.
    for (auto& [name, b] : used) log += "\n holds " + name + " " + hash(b->data, b->bytes);
    note("C" + log);
    for (auto& [e, v] : signals) e.signaledValue = v;
    used.clear();
}
- (void)waitUntilCompleted {}
- (NSUInteger)status { return MTLCommandBufferStatusCompleted; }
- (NSError*)error { return nil; }
- (CFTimeInterval)GPUStartTime { return 0; }
- (CFTimeInterval)GPUEndTime { return 0; }
@end
@interface Queue : NSObject <MTLCommandQueue>
@end
@implementation Queue
- (id<MTLCommandBuffer>)commandBuffer { return [Commands new]; }
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences { return [Commands new]; }
@end
@interface Device : NSObject <MTLDevice>
@end
@implementation Device
- (NSString*)name { return [NSString stringWithUTF8String:"Fake M4"]; }
- (NSArray*)counterSets { return nil; }
- (BOOL)supportsCounterSampling:(NSUInteger)p { return NO; }
- (id<MTLCounterSampleBuffer>)newCounterSampleBufferWithDescriptor:(MTLCounterSampleBufferDescriptor*)d error:(NSError**)e { return nil; }
- (void)sampleTimestamps:(MTLTimestamp*)c gpuTimestamp:(MTLTimestamp*)g { *c = *g = 0; }
- (id<MTLCommandQueue>)newCommandQueue { return [Queue new]; }
- (id<MTLSharedEvent>)newSharedEvent { return [Event new]; }
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)l options:(MTLResourceOptions)o {
    static int count = 0;
    Buffer* b = [Buffer new];
    b->name = "b" + to_string(count++) + ":" + to_string(l) + (o & MTLResourceStorageModePrivate ? "p" : "s");
    b->hidden = o & MTLResourceStorageModePrivate;
    b->data = calloc(1, (b->bytes = l));
    return b;
}
- (id<MTLLibrary>)newLibraryWithURL:(NSURL*)u error:(NSError**)e { return nil; }
- (id<MTLLibrary>)newLibraryWithSource:(NSString*)s options:(MTLCompileOptions*)o error:(NSError**)e {
    const auto from = Clock::now();
    Library* l = [Library new];
    l->source = s.UTF8String;
    [l index];
    l->key = hash(l->source.data(), l->source.size()) + "/v" + to_string(o.languageVersion) + "m" + to_string(o.mathMode) + "f" +
             to_string(o.mathFloatingPointFunctions) + "q" + to_string(o.fastMathEnabled);
    cost(l->source.size() * 8.1e-6, from);  // 1.02 MB in the six libraries took about 8 of the 9.5 ms, and reading the files the rest
    if (getenv("FAKE_METAL_BREAK") && l->source.find(getenv("FAKE_METAL_BREAK")) != string::npos) {
        if (e) *e = error("broken on purpose");
        return nil;
    }
    note("L " + to_string(l->source.size()) + " " + l->key);
    return l;
}
- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor*)d error:(NSError**)e { return [Archive new]; }
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)f error:(NSError**)e {
    MTLComputePipelineDescriptor* d = [MTLComputePipelineDescriptor new];
    d.computeFunction = f;
    return [self newComputePipelineStateWithDescriptor:d options:0 reflection:nullptr error:e];
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor*)d options:(NSUInteger)o reflection:(void*)r error:(NSError**)e {
    const auto from = Clock::now();
    Pipeline* p = [Pipeline new];
    p->what = ((Function*)d.computeFunction)->what + " w" + to_string(d.threadGroupSizeIsMultipleOfThreadExecutionWidth) + "t" + to_string(d.maxTotalThreadsPerThreadgroup);
    note("P " + p->what);
    cost(0.032, from);  // 5.94 ms for 187
    return p;
}
@end
id<MTLDevice> MTLCreateSystemDefaultDevice() { cost(16); return [Device new]; }

@implementation MPSMatrixDescriptor
+ (MPSMatrixDescriptor*)matrixDescriptorWithRows:(NSUInteger)r columns:(NSUInteger)c rowBytes:(NSUInteger)b dataType:(MPSDataType)t {
    MPSMatrixDescriptor* d = [MPSMatrixDescriptor new];
    d->shape = to_string(r) + "x" + to_string(c) + "/" + to_string(b) + "t" + to_string(t);
    return d;
}
@end
@implementation MPSMatrix
@synthesize data, offset;
- (instancetype)initWithBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o descriptor:(MPSMatrixDescriptor*)d { data = b, offset = o, shape = (b ? ((Buffer*)b)->name : "none") + "+" + to_string(o) + " " + d->shape; return self; }
@end
@implementation MPSMatrixMultiplication
- (instancetype)initWithDevice:(id<MTLDevice>)d transposeLeft:(BOOL)l transposeRight:(BOOL)r resultRows:(NSUInteger)m resultColumns:(NSUInteger)n
               interiorColumns:(NSUInteger)k alpha:(double)a beta:(double)b {
    shape = to_string(l) + to_string(r) + " " + to_string(m) + "x" + to_string(n) + "x" + to_string(k) + " " + to_string(a) + " " + to_string(b);
    return self;
}
- (void)encodeToCommandBuffer:(id<MTLCommandBuffer>)c leftMatrix:(MPSMatrix*)a rightMatrix:(MPSMatrix*)b resultMatrix:(MPSMatrix*)r {
    ((Commands*)c)->log += "\n mps " + shape + " | " + a->shape + " | " + b->shape + " | " + r->shape;
}
@end
