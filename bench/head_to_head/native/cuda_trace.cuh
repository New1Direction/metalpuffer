// Diagnostic-only build. h2h_dec aliases the decoder output produced by
// pufferl_forward_step. No trained checkpoint is loaded by a timed run.
#include "eval_protocol.h"

// Peek at a copy of the native Philox state. Never advance the real stream.
__global__ void h2h_peek(curandStatePhilox4_32_10_t* states,float* draws) {
    const int i=threadIdx.x;
    auto copy=states[i];
    draws[i]=curand_uniform(&copy);
}

static void h2h_infer(PuffeRL* p) {
    int b = p->hypers.total_agents, l = p->hypers.num_layers;
    const char* dest = getenv("H2H_OUTPUT");
    bool speed = !strcmp(dest, "speed");
    FILE* f = fopen(getenv("H2H_INPUT"), "rb");
    FILE* out = speed ? nullptr : fopen(dest, "wb");
    assert(f && (speed || out) && p->hypers.num_buffers == 1 && !p->hypers.async);
    assert(b == (speed ? 4096 : 64) && l >= 1 && l <= 5 && p->hypers.hidden_size == 32);
    pufferl_load_policy(p, 0, getenv("H2H_CHECKPOINT"));
    cudaStream_t s = p->train_stream;
    auto env_obs = (obs_t*)malloc(b * 118 * sizeof(obs_t));
    auto input = (precision_t*)malloc(b * 118 * sizeof(precision_t));
    auto first = (float*)malloc(b * sizeof(float));
    auto st = p->policies[0].buffer_states[0];
    int nh = l*b*32;
    assert(cudaMemset(st.data, 0, nh * sizeof(precision_t)) == cudaSuccess);
    assert(cudaMemset(p->env.rewards.data, 0, b * sizeof(float)) == cudaSuccess);
    assert(cudaDeviceSynchronize() == cudaSuccess);
    float *device_draws=nullptr;
    bool action_probe=getenv("H2H_ACTION_PROBE")!=nullptr;
    if(action_probe) assert(!speed && cudaMalloc((void**)&device_draws,64*sizeof(float))==cudaSuccess);
    double err = 0.0;
    long long rounded = 0;
    for (int t=0; t<(speed ? 6 : 64); ++t) {
        float x[64*118], reset[64];
        assert(fread(x, sizeof x, 1, f)==1 && fread(reset, sizeof reset, 1, f)==1);
        for(int i=0;i<b;i++) {
            first[i] = reset[i%64];
            for(int j=0;j<118;j++) env_obs[i*118+j] = __float2bfloat16(x[(i%64)*118+j]);
        }
        assert(cudaMemcpy(p->env.obs.data,env_obs,b*118*sizeof(obs_t),cudaMemcpyHostToDevice)==cudaSuccess);
        assert(cudaMemcpy(p->env.terminals.data,first,b*4,cudaMemcpyHostToDevice)==cudaSuccess);
        assert(cudaDeviceSynchronize()==cudaSuccess);
        if (action_probe) h2h_peek<<<1,64,0,s>>>(p->rng_states[0],device_draws);
        long long begin = h2h::now();
        for(int r=0;r<(speed?128:1);r++) pufferl_forward_step(p,0,0,s);
        assert(cudaDeviceSynchronize()==cudaSuccess);
        if (speed) {
            printf("%.9f\n",(h2h::now()-begin)*1e-9);
            continue;
        }
        assert(h2h_dec.shape[0]==b && h2h_dec.shape[1]==4);
        precision_t dec[64*4], hidden[5*64*32];
        assert(cudaMemcpy(input,p->rollouts.observations.data,b*118*sizeof(precision_t),cudaMemcpyDeviceToHost)==cudaSuccess);
        assert(cudaMemcpy(dec,h2h_dec.data,sizeof dec,cudaMemcpyDeviceToHost)==cudaSuccess);
        assert(cudaMemcpy(hidden,st.data,nh*sizeof(precision_t),cudaMemcpyDeviceToHost)==cudaSuccess);
        for(int i=0;i<b*118;i++) {
            double diff=fabs((double)to_float(input[i])-x[i]);
            if(!isfinite(diff)) abort();
            err=fmax(err,diff);
            rounded+=diff>0;
        }
        float y[64*3], h[5*64*32];
        int32_t greedy[64], sampled[64];
        for(int i=0;i<nh;i++) h[i]=to_float(hidden[i]);
        for(int i=0;i<b;i++) {
            float* z = y+3*i;
            for(int j=0;j<3;j++) z[j]=to_float(dec[4*i+j]);
            assert(eval_logits_finite(z));
            greedy[i]=z[1]>z[0]?1:0;
            if (z[2]>z[greedy[i]]) greedy[i]=2;
            sampled[i]=eval_sample_action(z,eval_unit_draw(610003,i,t));
        }
        if (action_probe) {
            float draws[64], actions[64];
            assert(cudaMemcpy(draws,device_draws,sizeof draws,cudaMemcpyDeviceToHost)==cudaSuccess);
            assert(cudaMemcpy(actions,p->env.actions.data,sizeof actions,cudaMemcpyDeviceToHost)==cudaSuccess);
            int32_t native[64];
            for(int i=0;i<64;i++){native[i]=(int32_t)actions[i];assert(native[i]==actions[i]);}
            assert(fwrite(y,sizeof y,1,out)==1 && fwrite(draws,sizeof draws,1,out)==1);
            assert(fwrite(native,sizeof native,1,out)==1);
            continue;
        }
        assert(fwrite(y, sizeof y, 1,out)==1 && fwrite(h,nh*4,1,out)==1);
        assert(fwrite(greedy,sizeof greedy,1,out)==1 && fwrite(sampled,sizeof sampled,1,out)==1);
    }
    if (out) {
        assert(fclose(out)==0);
        printf("inputs %lld %.17g\n",rounded,err);
    }
    fclose(f);
    free(input); free(first); free(env_obs);
    exit(0);
}
