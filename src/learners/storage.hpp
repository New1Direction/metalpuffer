#pragma once
#include "runtime.hpp"
#include <fcntl.h>
#include <unistd.h>

namespace learners {

inline uint64_t digest(const void* p, size_t bytes, uint64_t h = 14695981039346656037ull) {
    auto s = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < bytes; ++i) h = (h^s[i])*1099511628211ull;
    return h;
}

inline NSString* hex64(uint64_t v) {
    return [NSString stringWithFormat:@"%016llx",static_cast<unsigned long long>(v)];
}

inline void newDirectory(const std::string& dir) {
    std::error_code ec;
    if (!std::filesystem::create_directories(dir,ec)) fail("Expected a fresh directory at "+dir);
}

inline FILE* newFile(const std::string& file) {
    int fd = ::open(file.c_str(),O_CREAT|O_WRONLY|O_EXCL,0644);
    FILE* output = fd < 0 ? nullptr : ::fdopen(fd,"wb");
    if (!output) fail("Could not create a new file at "+file);
    return output;
}

inline void writeBytes(FILE* f, const void* p, size_t n) {
    if (std::fwrite(p,1,n,f) != n) fail("Output write failed");
}

inline void closeFile(FILE* f) {
    if (std::fclose(f)) fail("Could not flush output file");
}

inline void dumpBuffers(const Config& c, const Arena& a) {
    if (c.dump.empty()) return;
    if (a.total > 268435456) fail("--dump is for small diagnostic batches (at most 256 MiB)");
    newDirectory(c.dump);
    for (int i = 1; i < BufferCount; ++i) {
        if (!a.bytes[i]) continue;
        FILE* f = newFile(c.dump+"/"+bufferNames[i]+".bin");
        if (i == Activations && c.observationLanes() > 1) {
            // x.bin always exposes ordinary sample-major rows. Reverse
            // the FP32 observation interleave in one small block at a time.
            Shape s(c);
            int lanes = c.observationLanes();
            std::vector<float> block(lanes*s.d);
            for (int l = 0; l < c.learners; ++l) {
                auto data = a.get<float>(Activations)+size_t(l)*s.acts;
                for (int j = 0; j < s.slots; j += lanes) {
                    for (int r = 0; r < lanes; ++r)
                        for (int k = 0; k < s.d; ++k)
                            block[r*s.d+k] = data[j*s.d+k*lanes+r];
                    writeBytes(f,block.data(),block.size()*sizeof(float));
                }
                int start = s.slots*s.d;
                writeBytes(f,data+start,(s.acts-start)*sizeof(float));
            }
        } else writeBytes(f,a.buf[i].contents,a.bytes[i]);
        closeFile(f);
    }
}

struct Snapshot {
    char magic[8];
    int32_t task, envs, width, layers, flags, horizon, epochs, batches;
    int32_t obs, encoder, steps, params;
    uint64_t checksum;
};
static_assert(sizeof(Snapshot) == 64);
inline constexpr Buffers saved[] = {
    Hyperparameters, State, Master, Momentum, Variance, Worlds, Streams, Hidden, Contexts, Items
};

inline Snapshot header(const Config& c, const Shape& s) {
    return { "MPIL001",c.task,c.envs,c.width,c.layers,int(c.half)+int(c.recurrent)*2+int(c.history)*4+int(c.items)*8+
             int(c.refresh)*16+int(!c.epochSchedule.empty())*32,
             c.horizon,c.epochs,c.batches,c.obs,c.encoding,c.steps,s.params,0 };
}

inline uint8_t* slice(const Arena& a, int buf, int l, int learners) {
    return static_cast<uint8_t*>(a.buf[buf].contents)+l*(a.bytes[buf]/learners);
}

inline std::string checkpointName(const Config& c, int l) {
    return "/seed-"+std::to_string(c.hyper[l].seed)+".ckpt";
}

inline uint64_t stateChecksum(const Config& c, const Shape& s, const Arena& a, int l) {
    auto h = header(c,s);
    uint64_t value = digest(&h,sizeof(h));
    for (const auto& entry : c.epochSchedule)
        value = digest(entry.data(),entry.size()*sizeof(int),value);
    for (int buf : saved) value = digest(slice(a,buf,l,c.learners),a.bytes[buf]/c.learners,value);
    return value;
}

inline void save(const Config& c, const Shape& s, const Arena& a, int active = -1) {
    if (c.save.empty()) return;
    if (active < 0) {
        newDirectory(c.save);
        active = c.learners;
    }
    for (int i = 0; i < active; ++i) {
        auto h = header(c,s);
        h.checksum = stateChecksum(c,s,a,i);
        auto name = c.save+checkpointName(c,i);
        FILE* f = newFile(name+".part");
        writeBytes(f,&h,sizeof(h));
        for (int buf : saved) writeBytes(f,slice(a,buf,i,c.learners),a.bytes[buf]/c.learners);
        closeFile(f);
        if (std::rename((name+".part").c_str(),name.c_str())) fail("Cannot publish "+name);
    }
}

inline int restore(const Config& c, const Shape& s, Arena& a) {
    int prior = 0;
    uint used = 0;
    for (int i = 0; i < c.learners; ++i) {
        auto name = c.resume+checkpointName(c,i);
        FILE* f = std::fopen(name.c_str(),"rb");
        if (!f) fail("Missing "+name);
        Snapshot h;
        auto expected = header(c,s);
        if (std::fread(&h,1,sizeof(h),f) != sizeof(h) ||
            std::memcmp(&h,&expected,offsetof(Snapshot,checksum))) fail("Checkpoint shape or schedule mismatch");
        for (int buf : saved) {
            size_t bytes = a.bytes[buf]/c.learners;
            if (std::fread(slice(a,buf,i,c.learners),1,bytes,f) != bytes)
                fail("Incomplete checkpoint "+name);
        }
        if (std::fgetc(f) != EOF || std::ferror(f) || h.checksum != stateChecksum(c,s,a,i))
            fail("Checkpoint checksum or length mismatch "+name);
        closeFile(f);
        const auto& st = a.get<Stats>(State)[i];
        if (std::memcmp(&a.get<Hyper>(Hyperparameters)[i],&c.hyper[i],sizeof(Hyper)) ||
            st.faults || st.steps > uint(c.steps) || (i && int(st.steps) != prior))
            fail("Inconsistent optimizer or progress in "+name);
        prior = int(st.steps);
        uint64_t total = 0;
        for (int j = 0; j < c.envs; ++j) {
            const auto& stream = a.get<Stream>(Streams)[i*s.rows+j];
            if (stream.episode > stream.draws || stream.draws >= (1u<<23))
                fail("Inconsistent lane counters in "+name);
            used = std::max(used,stream.draws);
            total += stream.draws;
        }
        if (total != st.steps) fail("Inconsistent checkpoint step count in "+name);
        a.refresh(c,s,i);
    }
    if (c.mode == Train && prior >= c.stopAt) fail("No remaining training steps after resume");
    if (c.mode == Train) validateLaneBudget(c,c.marks,prior,used);
    return prior;
}

struct Log {
    FILE* f;
    explicit Log(const Config& c) {
        f = c.json.empty() ? nullptr : c.json == "-" ? stdout : newFile(c.json);
    }
    ~Log() { if (f && f != stdout) closeFile(f); }

    void emit(NSDictionary* row) {
        if (!f) return;
        NSError* error = nil;
        NSData* data = [NSJSONSerialization dataWithJSONObject:row options:NSJSONWritingSortedKeys
                                      error:&error];
        if (!data) fail("Non-finite or invalid output");
        writeBytes(f,data.bytes,data.length);
        writeBytes(f,"\n",1);
    }
    void flush() { if (f && std::fflush(f)) fail("Cannot flush metrics"); }
};

inline NSDictionary* hyperJSON(const Hyper& h) {
    return @{@"seed":@(h.seed),@"optimizer":h.optimizer == AdamW ? @"adamw" : @"muon",
             @"decay":@(bool(h.decay)),@"normalize":@(bool(h.normalize)),
             @"lr":@(h.lr),@"clip":@(h.clip),@"entropy":@(h.entropy),@"gamma":@(h.gamma),
             @"gae_lambda":@(h.lambda),@"vf":@(h.vf),@"max_norm":@(h.maxNorm),
             @"weight_decay":@(h.weightDecay),@"beta1":@(h.beta1),@"beta2":@(h.beta2),
             @"epsilon":@(h.eps),@"momentum":@(h.momentum)};
}
} // namespace learners
