// Included only in the one-rollout diagnostic, outside all performance runs.
// Tensors in the fixture are fp32 [time, env, feature] in upstream order.
[curRoll waitUntilCompleted];
if (curRoll.error || it || B!=64u || T!=32u || total_iters!=1u) std::abort();
{
    auto& sample = slots[slot];
    if (!net.save_checkpoint(std::string(getenv("H2H_UPDATE"))+"/before.ck")) std::abort();
    auto file = std::fopen((std::string(getenv("H2H_UPDATE"))+"/batch.f32").c_str(),"rb");
    if (!file) std::abort();
    auto cmd = [ctx.queue commandBuffer];
    auto blit = [cmd blitCommandEncoder];
    auto set = [&](const Tensor& dst, size_t n, int which) {
        auto buffer = [ctx.device newBufferWithLength:dst.byte_size() options:MTLResourceStorageModeShared];
        if (!buffer || dst.elem_bytes!=4 || n>dst.numel) std::abort();
        std::memset(buffer.contents, 0, dst.byte_size());
        float* p = static_cast<float*>(buffer.contents);
        if (n && std::fread(p,4,n,file)!=n) std::abort();
        if (which==1) {
            for (size_t i=0;i<n;++i) {
                uint32_t a = (uint32_t)p[i];
                std::memcpy(p+i,&a,4);
            }
        }
        // The reward for action t is stored in CUDA[t+1], Metal[t].
        if (which==2) {
            std::memmove(p, p+B, (n-B)*4);
            std::memset(p+n-B,0,B*4);
        }
        [blit copyFromBuffer:buffer sourceOffset:0 toBuffer:dst.buf
           destinationOffset:dst.offset_bytes size:dst.byte_size()];
    };
    set(sample.obs, T*B*118,0);
    set(sample.actions,T*B,1);
    set(sample.logprobs,T*B,0);
    set(sample.values,T*B,0);
    set(sample.rewards,T*B,2);
    set(sample.dones,T*B,0);
    set(sample.h0_saved,0,0);
    if (std::fgetc(file)!=EOF) std::abort();
    std::fclose(file);
    [blit endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
    if (cmd.error) std::abort();
}
