// Single last development rollout. No feedback to the policy.
{
    const uint32_t last=zero_copy_boundary||any_lag ? (total_iters-1u)%num_slots : 0;
    auto& rewards=slots[last].rewards;
    auto dst=[ctx.device newBufferWithLength:rewards.byte_size() options:MTLResourceStorageModeShared];
    auto cmd=[ctx.queue commandBuffer];
    auto enc=[cmd blitCommandEncoder];
    [enc copyFromBuffer:rewards.buf sourceOffset:rewards.offset_bytes toBuffer:dst
             destinationOffset:0 size:rewards.byte_size()];
    [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
    if (cmd.error || rewards.elem_bytes!=4) std::abort();
    long counts[32]={};
    double total=0,clipped=0;
    for(size_t i=0;i<rewards.numel;i++) {
        float v=((float*)dst.contents)[i];
        if (!(v>=0 && v<32 && v==std::floor(v))) std::abort();
        counts[(int)v]++; total+=v; clipped+=std::min(1.f,v);
    }
    printf("reward_sample %zu %.0f %.0f",rewards.numel,total,clipped);
    for(auto count:counts) printf(" %ld",count);
    printf("\n");
}
