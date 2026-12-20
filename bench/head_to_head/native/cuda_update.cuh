// Dedicated diagnostic executable. No hook in either measured binary.
static void h2h_update(PuffeRL* p) {
    const char *dir=getenv("H2H_UPDATE");
    assert(dir && !USE_BF16 && p->hypers.total_agents==64 && p->hypers.horizon==32);
    assert(!p->hypers.async && p->hypers.minibatch_size==1024);
    char name[4096];
    snprintf(name,sizeof name,"%s/before.f32",dir);
    pufferl_load_policy(p,0,name);
    snprintf(name,sizeof name,"%s/batch.f32",dir);
    FILE* f=fopen(name,"rb");
    assert(f);
    auto load=[&](float* dst, int n, bool file) {
        float* data=(float*)malloc(4*n);
        assert(data);
        if (file) {assert(fread(data,4,n,f)==(size_t)n);}
        else for (int i=0;i<n;i++) data[i]=1;
        assert(cudaMemcpy(dst,data,4*n,cudaMemcpyHostToDevice)==cudaSuccess);
        free(data);
    };
    auto r=p->rollouts;
    for (auto b:{r.observations,r.logprobs,r.values,r.rewards,r.terminals})
        assert(b.data && numel(b.shape)==(b.data==r.observations.data?118:1)*2048);
    load(r.observations.data,118*2048,true);
    load(r.actions.data,2048,true);
    load(r.logprobs.data,2048,true);
    load(r.values.data,2048,true);
    load(r.rewards.data,2048,true);
    load(r.terminals.data,2048,true);
    load(r.action_mask.data,numel(r.action_mask.shape),false);
    assert(fgetc(f)==EOF);
    fclose(f);
    if (r.initial_states.data)
        assert(cudaMemset(r.initial_states.data,0,4*numel(r.initial_states.shape))==cudaSuccess);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    p->global_step+=2048;
    train_impl(p,NULL);
    assert(cudaDeviceSynchronize()==cudaSuccess);
    snprintf(name,sizeof name,"%s/after.f32",dir);
    puf_save_weights(p,name);
    float* host=(float*)malloc(16192*4);
    assert(host && numel(p->muon.mb.shape)==16192);
    assert(cudaMemcpy(host,p->muon.mb.data,16192*4,cudaMemcpyDeviceToHost)==cudaSuccess);
    snprintf(name,sizeof name,"%s/momentum.f32",dir);
    f=fopen(name,"wb");
    assert(f && fwrite(host,4,16192,f)==16192);
    assert(fclose(f)==0);
    free(host);
    exit(0);
}
