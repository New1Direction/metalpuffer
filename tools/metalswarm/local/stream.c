// Optional DeepSeek-V2-Lite local text inference. This is never linked into MetalPuffer.
// Adapt the installed met4L CPU loader and attention primitives. The split Q4
// expert file is read one expert at a time, reusing it across the prompt batch.
#define _DARWIN_C_SOURCE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#undef I  // complex.h macro collides with the local model intermediate dimension
#include <arm_neon.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/stat.h>
#include <unistd.h>
#include "mn_dsv2.h"

static void check(int ok, const char *why) {
    if (!ok) { fprintf(stderr, "met4L adapter: %s\n", why); exit(2); }
}
static int fd;
static unsigned long long bytes;
static struct {
    mn_exp_header hdr;
    uint64_t offsets[26*64];
} shards;
static void *blob;
// A bounded, optional cache of immutable expert weights. No activations, KV
// tensors, completions, policies or benchmark output enter it. The per-request
// count state is reset together with the decoder so agents cannot share history.
enum { HOT_SLOTS=8 };
static void *hot;
static int slot[26][HOT_SLOTS];
static unsigned popularity[26][64];
static unsigned age[26];
static void clear_history(void) {
    memset(slot, -1, sizeof(slot));
    memset(popularity, 0, sizeof(popularity));
    memset(age, 0, sizeof(age));
}
enum { WINDOW=3072, BATCH=2560, BLOCK=512 };
static float weights[BLOCK*16384] __attribute__((aligned(64)));
static void read_at(void *buf, size_t n, off_t address) {
    check(pread(fd,buf,n,address)==(ssize_t)n,"short expert read");
    bytes += n;
}
static void open_shards(const char *file, const mn_dsv2_config *c) {
    fd = open(file,O_RDONLY);
    check(fd>=0,"expert shard missing");
    struct stat st;
    check(!fstat(fd,&st) && S_ISREG(st.st_mode),"shard stat");
    check(fcntl(fd,F_NOCACHE,1)==0,"cannot bypass file cache for routed experts");
    read_at(&shards,sizeof(shards),0);
    const mn_exp_header *h=&shards.hdr;
    check(!memcmp(h->magic,MN_EXP_MAGIC,8) && h->version==1 &&
          h->num_hidden_layers==27 && h->first_moe_layer==1 && h->num_moe_layers==26 &&
          h->num_experts==64 && h->hidden_size==2048 && h->moe_inter_size==1408 &&
          h->proj_q4_bytes==1622016 && h->expert_blob_bytes==4866048 &&
          h->gate_rel_off==0 && h->up_rel_off==1622016 && h->down_rel_off==3244032 &&
          h->page_align==16384 && h->data_start_off==16384,"unsupported shard version");
    check(c->num_hidden_layers==27 && c->first_k_dense_replace==1 && c->hidden_size==2048 &&
          c->moe_intermediate_size==1408 && c->num_experts_per_tok==6 && c->n_routed_experts==64,
          "not the expected DeepSeek-V2-Lite resident model");
    for (int i=0;i<26*64;i++)
        check(shards.offsets[i]==16384ull+(uint64_t)i*h->expert_blob_bytes &&
              shards.offsets[i]+h->expert_blob_bytes<=(uint64_t)st.st_size,"shard extent");
    check(!posix_memalign(&blob,16384,h->expert_blob_bytes),"expert buffer");
}

static void *read_expert(int layer, int expert, unsigned count) {
    const size_t extent=shards.hdr.expert_blob_bytes;
    const off_t offset=shards.offsets[(layer-1)*64+expert];
    if (!hot) {
        read_at(blob,extent,offset);
        return blob;
    }
    const int l=layer-1;
    unsigned *freq=popularity[l];
    freq[expert]+=count;
    int replace=0;
    char *base=(char *)hot+(size_t)l*HOT_SLOTS*extent;
    for (int i=0;i<HOT_SLOTS;i++) {
        int label=slot[l][i];
        if(label==expert) return base+(size_t)i*extent;
        if(label<0 || (slot[l][replace]>=0 && freq[label]<freq[slot[l][replace]])) replace=i;
    }
    void *dst=blob;
    if(slot[l][replace]<0 || freq[expert]>freq[slot[l][replace]]) {
        dst=base+(size_t)replace*extent;
        slot[l][replace]=expert;
    }
    read_at(dst,extent,offset);
    return dst;
}

static inline void unpack(float *dst, const mn_dsv2_tensor *w, int first, int n, int cols) {
    if(w->dtype!=MN_DT_Q4) {
        for (int i=0;i<n;i++) mn_dsv2_row(w,first+i,dst+(size_t)i*cols);
        return;
    }
    size_t count=1;
    for(int d=0;d<w->ndim;d++) count*=w->shape[d];
    check(cols%64==0 && ((size_t)first+n)*cols<=count,"bad Q4 view");
    const uint8_t *base=w->data;
    const __fp16 *scale=(const __fp16 *)(base+count/2);
    const __fp16 *bias=scale+count/64;
    size_t lo=(size_t)first*cols/64, hi=lo+(size_t)n*cols/64;
    const uint8x16_t mask=vdupq_n_u8(15);
    for(size_t g=lo;g<hi;g++){
        float32x4_t b=vdupq_n_f32((float)bias[g]);
        float32x4_t s=vdupq_n_f32((float)scale[g]);
        for(int k=0;k<2;k++){
            uint8x16_t z=vld1q_u8(base+g*32+16*k);
            uint8x16_t top=vshrq_n_u8(z,4),bot=vandq_u8(z,mask);
            uint8x16x2_t v=vzipq_u8(bot,top);
            for (int j=0;j<2;j++){
                uint16x8_t a=vmovl_u8(vget_low_u8(v.val[j]));
                uint16x8_t d=vmovl_u8(vget_high_u8(v.val[j]));
                uint32x4_t x[4]={vmovl_u16(vget_low_u16(a)),vmovl_u16(vget_high_u16(a)),
                                vmovl_u16(vget_low_u16(d)),vmovl_u16(vget_high_u16(d))};
                for(int m=0;m<4;m++){
                    vst1q_f32(dst,vfmaq_f32(b,s,vcvtq_f32_u32(x[m])));
                    dst+=4;
                }
            }
        }
    }
}

static void ms_wmat(float *out,const float *in,const mn_dsv2_tensor *w,int64_t start,int n,int i,int o) {
    check(w && w->data && w->nbytes && w->shape[w->ndim-1]==i && i<=16384 && n>0,"matrix shape");
    for(int row=0;row<o;row+=BLOCK) {
        int cnt=o-row>BLOCK?BLOCK:o-row;
        unpack(weights,w,(int)start+row,cnt,i);
        if(n==1)
            cblas_sgemv(CblasRowMajor,CblasNoTrans,cnt,i,1,weights,i,in,1,0,out+row,1);
        else
            cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,cnt,i,1,in,i,weights,i,0,out+row,o);
    }
}

// Contains the local project's unmodified routing, normalization, RoPE,
// shared experts, allocation and embedding lookup. Generated in a private
// build directory with audited replacement sites, never in the user's repo.
#include "stream_model.inc"

static void stream_experts(mn_dsv2_state *s,int l,int n) {
    const mn_dsv2_config *c=s->c;
    const layer_w *w=&s->L[l];
    const int E=64, H=2048, I=1408, k=6, Is=c->n_shared_experts*I;
    int *selected=s->topk+(size_t)l*s->max_batch*k;
    double (*coeff)[6]=calloc(n,sizeof(*coeff));
    float *group=malloc((size_t)n*H*sizeof(float));
    int *slots=malloc((size_t)n*sizeof(int));
    float *factors=malloc((size_t)n*sizeof(float));
    check(coeff && group && slots && factors && l>=1 && l<27,"router allocation");
    ms_wmat(s->router_p,s->xn,w->router,0,n,H,E);
    memset(s->moe_out,0,(size_t)n*H*sizeof(float));
    for(int t=0;t<n;t++){
        float *p=s->router_p+(size_t)t*E;
        double mx=-INFINITY,sum=0;
        for(int e=0;e<E;e++) if(p[e]>mx)mx=p[e];
        for(int e=0;e<E;e++){double v=exp(p[e]-mx);p[e]=v;sum+=v;}
        check(isfinite(sum) && sum>0,"nonfinite router");
        for(int e=0;e<E;e++)p[e]/=sum;
        route(c,p,selected+(size_t)t*k,coeff[t]);
    }
    if (hot && ++age[l-1]%32==0) {
        for (int e=0;e<E;e++) popularity[l-1][e] >>= 1;
    }
    for(int e=0;e<E;e++){
        int count=0;
        for(int t=0;t<n;t++) for(int r=0;r<k;r++){
            if(selected[t*k+r]!=e)continue;
            slots[count]=t;
            factors[count]=coeff[t][r];
            memcpy(group+(size_t)count*H,s->xn+(size_t)t*H,H*sizeof(float));
            count++;
        }
        if(!count)continue;
        void *expert=read_expert(l,e,(unsigned)count);
        mn_dsv2_tensor gate={.dtype=MN_DT_Q4,.ndim=2,.shape={I,H},.nbytes=1622016,.data=expert};
        mn_dsv2_tensor up=gate;
        up.data=(char*)expert+shards.hdr.up_rel_off;
        mn_dsv2_tensor down={.dtype=MN_DT_Q4,.ndim=2,.shape={H,I},.nbytes=1622016,
                             .data=(char*)expert+shards.hdr.down_rel_off};
        swiglu(s,s->y,group,&gate,&up,&down,0,0,count,H,I);
        for(int t=0;t<count;t++){
            float *dst=s->moe_out+(size_t)slots[t]*H;
            for(int h=0;h<H;h++)dst[h]+=factors[t]*s->y[(size_t)t*H+h];
        }
    }
    swiglu(s,s->y,s->xn,w->sh_gate,w->sh_up,w->sh_down,0,0,n,H,Is);
    for(size_t i=0;i<(size_t)n*H;i++)s->x[i]+=s->moe_out[i]+s->y[i];
    free(coeff);free(group);free(slots);free(factors);
}

// Compact line protocol. Each independent agent starts with a cleared KV state.
// Return top tokens only. No network stack or external service is involved.
int main(int argc,char **argv) {
    check(argc==3 || (argc==4 && !strcmp(argv[3],"--hot8")),"resident and expert files required");
    char error[512]={0};
    mn_dsv2 *m=mn_dsv2_open(argv[1],error,sizeof(error));
    check(m!=NULL,error);
    const mn_dsv2_config *c=mn_dsv2_get_config(m);
    check(!mn_dsv2_has_routed_experts(m),"expected stripped resident file");
    open_shards(argv[2],c);
    if(argc==4) {
        const size_t budget=26ull*HOT_SLOTS*shards.hdr.expert_blob_bytes;
        check(budget<=1024ull*1024*1024 && !posix_memalign(&hot,16384,budget),"model cache allocation");
    }
    clear_history();
    mn_dsv2_state *s=mn_dsv2_state_create(m,WINDOW,BATCH,MN_DSV2_ATTN_EXPAND);
    check(s!=NULL,"state allocation");
    int tokens[BATCH], n, reset;
    float *logits=calloc(c->vocab_size,sizeof(float));
    check(logits!=NULL,"logits");
    // Independent unpack sanity check against met4L's row decoder.
    float decoded[16384];
    for(int i=0;i<mn_dsv2_num_tensors(m);i++){
        const mn_dsv2_tensor *w=mn_dsv2_tensor_at(m,i);
        if(!w->data || !w->nbytes) {
            check(strstr(w->name,".exp_")!=NULL,"missing resident tensor");
            continue;
        }
        if(w->dtype!=MN_DT_Q4)continue;
        int cols=(int)w->shape[w->ndim-1];
        check(cols<=16384,"row length");
        mn_dsv2_row(w,0,decoded);
        unpack(weights,w,0,1,cols);
        check(!memcmp(weights,decoded,cols*sizeof(float)),"Q4 unpack mismatch");
    }
    printf("READY %d\n",c->vocab_size);fflush(stdout);
    while(scanf("%d %d",&reset,&n)==2) {
        if(n==0)break;
        check(n>=1 && n<=BATCH,"batch size");
        if(reset) { mn_dsv2_state_reset(s); clear_history(); }
        for(int i=0;i<n;i++)check(scanf("%d",&tokens[i])==1,"short input");
        bytes=0;
        check(!mn_dsv2_forward(s,tokens,n,logits),"invalid model call");
        printf("%llu",bytes);
        for(int k=0;k<32;k++){
            int best=0;
            for(int i=1;i<c->vocab_size;i++)if(logits[i]>logits[best])best=i;
            check(isfinite(logits[best]),"nonfinite logit");
            printf(" %d %.7g",best,logits[best]);
            logits[best]=-INFINITY;
        }
        printf("\n");fflush(stdout);
    }
    free(logits);free(hot);free(blob);close(fd);mn_dsv2_state_free(s);mn_dsv2_close(m);
    return 0;
}
