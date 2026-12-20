[curTrain waitUntilCompleted];
if (curTrain.error) std::abort();
{
    // Muon writes its clipped gradient + previous momentum into this buffer.
    auto arena = net.opt_m_arena.buf;
    auto dst = [ctx.device newBufferWithLength:arena.length options:MTLResourceStorageModeShared];
    auto cmd = [ctx.queue commandBuffer];
    auto blit = [cmd blitCommandEncoder];
    [blit copyFromBuffer:arena sourceOffset:0 toBuffer:dst destinationOffset:0 size:arena.length];
    [blit endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
    if (cmd.error) std::abort();
    auto file = std::fopen((std::string(getenv("H2H_UPDATE"))+"/momentum.f32").c_str(),"wb");
    if (!file) std::abort();
    auto extract = [&](const Tensor& x, int row, int count, int cols) {
        float* p = (float*)((char*)dst.contents+x.offset_bytes);
        for (int r=row;r<row+count;++r)
            if (std::fwrite(p+r*x.shape[1],4,cols,file)!=(size_t)cols) std::abort();
    };
    extract(net.W_enc,0,32,118);
    extract(net.W_actor,0,3,32);
    extract(net.W_critic,0,1,32);
    for (int l=0;l<4;l++) {
        const auto& block=net.layers[l].W_blk;
        extract(block,32,32,32);
        extract(block,0,32,32);
        extract(block,64,32,32);
    }
    if (std::fclose(file)) std::abort();
    if (!net.save_checkpoint(std::string(getenv("H2H_UPDATE"))+"/after.ck")) std::abort();
}
