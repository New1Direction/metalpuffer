// Diagnostic only. The Python driver stages an augmented evaluation shader,
// writes the archived master weights and supplies one requested sample.
// Launch the entire population so dispatch shape and neighboring inputs agree.
#include "../../../src/learners/runtime.hpp"

using namespace learners;

int main(int argc, char** argv) {
    @autoreleasepool {
        const auto c = parse(argc,argv);
        Shape s(c);
        if (c.mode != Evaluate || !c.traceEval || c.random || c.episodes != 100 ||
            c.learners != 512 || c.recurrent || s.n != 1 || s.h != 32 || s.d != 96 ||
            !c.half || c.observationLanes() != 1 || s.a != 7)
            fail("Expected the recorded evaluation shape");
        static_assert(sizeof(Score)==16);
        Arena a(c,s);
        const size_t bytes = a.bytes[EvalActions];
        const size_t capture = 4*sizeof(uint32_t)+(s.d+s.h+2+3*s.a)*sizeof(float);
        if (bytes%4) fail("Unaligned action buffer");
        a.bytes[EvalActions] += capture;
        a.total += capture;
        Device dev;
        dev.build(c,s);
        a.allocate(dev);
        a.init(c,s);
        auto buffer = a.get<unsigned char>(EvalActions);
        auto target = reinterpret_cast<uint32_t*>(buffer+bytes);
        std::memset(target,0,capture);
        std::ifstream src("masters.bin",std::ios::binary);
        src.read(reinterpret_cast<char*>(target),3*sizeof(uint32_t));
        src.read(reinterpret_cast<char*>(a.get<float>(Master)),a.bytes[Master]);
        if (!src || src.peek()!=EOF || target[0]>=uint32_t(c.learners) ||
            target[1]>=uint32_t(c.episodes) || target[2]>=uint32_t(c.game().limit))
            fail("Invalid master arrays or diagnostic indices");
        for (int i=0; i<c.learners; ++i) a.refresh(c,s,i);
        Scheduler scheduler(dev,a,c,s);
        scheduler.evaluate();
        if (target[3]!=1) fail("Decision was never reached");
        std::ofstream out("observed.bin",std::ios::binary);
        out.write(reinterpret_cast<const char*>(target),capture);
        const auto scores = a.get<Score>(Evaluation);
        for (int i=0; i<c.learners; ++i) {
            for (int j=0; j<c.episodes; ++j) {
                int z = i*round16(c.episodes)+j;
                if (scores[z].error || scores[z].steps<=0 || scores[z].steps>c.game().limit)
                    fail("Invalid observed game");
                out.write(reinterpret_cast<const char*>(scores+z),sizeof(Score));
                out.write(reinterpret_cast<const char*>(buffer+size_t(z)*c.game().limit),scores[z].steps);
            }
        }
        out.close();
        if (!out) fail("Cannot write diagnostic output");
    }
    return 0;
}
