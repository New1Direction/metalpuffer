            float* logits=(float*)lp.contents+B;
            float draws[64];
            for(int e=0;e<64;e++) draws[e]=pcg32_uniform(&reference[e]);
            check(!std::memcmp(reference,rng.contents,sizeof reference),"different PCG state");
            check(fwrite(logits,12*B,1,out)==1 && fwrite(draws,4*B,1,out)==1,"sampler floats");
            check(fwrite(act.contents,4*B,1,out)==1,"sampled actions");
