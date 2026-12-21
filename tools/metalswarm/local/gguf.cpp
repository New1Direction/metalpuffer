// Local-only direct llama.cpp integration. One loaded file, one cleared context at a time.
#include <llama.h>
#include <ggml-backend.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

static void need(bool ok, const char *why) {
    if (!ok) { std::cerr << why << std::endl; std::exit(2); }
}

int main(int argc, char **argv) {
    need(argc==2,"expected a local GGUF file");
    llama_backend_init();
    auto params=llama_model_default_params();
    params.n_gpu_layers=0;
    params.use_mmap=true;
    auto *model=llama_model_load_from_file(argv[1],params);
    need(model,"local model load");
    const auto *vocab=llama_model_get_vocab(model);
    auto options=llama_context_default_params();
    options.n_ctx=4096; options.n_batch=512; options.n_ubatch=512;
    options.n_threads=3; options.n_threads_batch=3;
    auto *ctx=llama_init_from_model(model,options);
    need(ctx,"inference context");
    std::cout<<"READY "<<llama_model_n_params(model)<<std::endl;
    size_t size=0;
    uint32_t seed=0;
    int max_tokens=0;
    while(std::cin>>size>>seed>>max_tokens) {
        if(!size)break;
        need(size<=12288 && max_tokens>0 && max_tokens<=512 && std::cin.get()=='\n',"invalid request");
        std::string prompt(size,'\0');
        std::cin.read(prompt.data(),size);
        need(static_cast<size_t>(std::cin.gcount())==size,"short prompt");
        const char *format=llama_model_chat_template(model,nullptr);
        if(format) {
            llama_chat_message msg={"user",prompt.c_str()};
            std::vector<char> text(prompt.size()+8192);
            const int n=llama_chat_apply_template(format,&msg,1,true,text.data(),text.size());
            if(n>0 && n<(int)text.size())prompt.assign(text.data(),n);
        }
        std::vector<llama_token> tokens(4096);
        const int n=llama_tokenize(vocab,prompt.data(),prompt.size(),tokens.data(),tokens.size(),true,true);
        need(n>0 && n+max_tokens<=4096,"context too long");
        llama_memory_clear(llama_get_memory(ctx),true);
        for(int i=0;i<n;i+=512) {
            auto batch=llama_batch_get_one(tokens.data()+i,std::min(n-i,512));
            need(llama_decode(ctx,batch)==0,"prefill failed");
        }
        auto *sampler=llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(sampler,llama_sampler_init_top_k(32));
        llama_sampler_chain_add(sampler,llama_sampler_init_top_p(0.92,1));
        llama_sampler_chain_add(sampler,llama_sampler_init_temp(0.45));
        llama_sampler_chain_add(sampler,llama_sampler_init_dist(seed));
        std::string answer;
        int emitted=0;
        for(; emitted<max_tokens; ) {
            auto next=llama_sampler_sample(sampler,ctx,-1);
            if(llama_vocab_is_eog(vocab,next))break;
            char piece[2048];
            int len=llama_token_to_piece(vocab,next,piece,sizeof(piece),0,false);
            need(len>=0,"token decoding failed");
            answer.append(piece,len);
            ++emitted;
            if(llama_decode(ctx,llama_batch_get_one(&next,1))!=0)need(false,"generation failed");
        }
        llama_sampler_free(sampler);
        std::cout<<n<<" "<<emitted<<" "<<answer.size()<<"\n"<<answer<<std::flush;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
