// Separate CPU portability diagnosis. Never linked into a trainer, scorer,
// GPU replay, or qualification test. Both sides consume the same actions.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
extern "C" {
#include "parity_common.h"
}

constexpr int N=128, T=36000;
struct Row {
    BrefState s;
    float reward, terminal, score, frames;
    uint16_t obs[118];
};
static_assert(sizeof(Row)==324 && sizeof(float)==4);

static void check(bool ok) {if (!ok) std::abort();}
static float number(uint16_t b) {
    uint32_t u=(uint32_t)b<<16;
    float v;
    memcpy(&v,&u,4);
    return v;
}
struct Error {
    double sum=0, max=0;
    long count=0, changed=0;
    void add(double a, double b) {
        double d=fabs(a-b);
        check(std::isfinite(d));
        ++count;
        sum+=d;
        changed+=d!=0;
        max=std::max(max,d);
    }
    void print() const {
        printf("{\"count\":%ld,\"changed\":%ld,\"mean_abs\":%.12g,\"max_abs\":%.12g}",count,changed,sum/count,max);
    }
};
struct First {
    int step=-1, lane, action, field;
    double a,b;
    void note(int t,int i,int u,int f,double ref,double obs) {
        if (step>=0) return;
        step=t;lane=i;action=u;field=f;a=ref;b=obs;
    }
    void print() const {
        if (step<0) {printf("null");return;}
        const char* extra[]={"reward","terminal","terminal_score","terminal_frames"};
        printf("{\"step\":%d,\"lane\":%d,\"action\":%d,\"field\":\"%s\",\"arm64\":%.12g,\"test\":%.12g}",
            step,lane,action,field<PAR_NUM_FIELDS?PAR_FIELDS[field].name:extra[field-PAR_NUM_FIELDS],a,b);
    }
};

int main(int argc,char**argv) {
    if (argc!=4) return 2;
    bool write=!strcmp(argv[1],"record"),lock=!strcmp(argv[1],"lockstep");
    bool diagnose=!strcmp(argv[2],"mac");
    check(!write || !diagnose);
    FILE *actions=fopen("long.raw","rb");
    check(actions!=nullptr);
    check(!bref_create(N,"reference/pufferlib/config/default.ini","reference/pufferlib/config/breakout.ini"));
    bref_reset_all();
    int angles=0,sin_diff=0,cos_diff=0;
    if (write) bref_trig_record(1);
    else {
        FILE *in=fopen(argv[3],"rb");
        check(in && fread(&angles,4,1,in)==1 && angles>0 && angles<(1<<20));
        std::vector<float> x(angles),s(angles),c(angles);
        for (float *v:{x.data(),s.data(),c.data()}) check(fread(v,4,angles,in)==(size_t)angles);
        check(fgetc(in)==EOF);
        fclose(in);
        for (int i=0;i<angles;i++) {sin_diff+=sinf(x[i])!=s[i];cos_diff+=cosf(x[i])!=c[i];}
        if (diagnose) bref_trig_override(angles,x.data(),s.data(),c.data());
    }
    std::vector<float> af(N);
    std::vector<Row> data(N);
    std::vector<BrefLog> prev(N);
    long state_errors=0,discrete=0,feedback=0,terminals=0,episodes=0,ref_episodes=0;
    std::array<long,PAR_NUM_FIELDS> field_diff{};
    Error state,obs,last;
    First first,first_discrete;
    for (int step=1;step<=T;step++) {
        for (auto& v:af) {
            int a=fgetc(actions);
            check(a>=0 && a<3);
            v=(float)a;
        }
        bref_step_all(af.data());
        if (!write) check(fread(data.data(),sizeof(Row),N,stdin)==N);
        for (int i=0;i<N;i++) {
            Row row{};
            bref_get_state(i,&row.s);
            row.reward=bref_rewards()[i];
            row.terminal=bref_terminals()[i];
            if (row.terminal) {
                BrefLog log;
                bref_get_log(i,&log);
                row.score=log.score-prev[i].score;
                row.frames=log.episode_length-prev[i].episode_length;
                prev[i]=log;
                ++episodes;
            }
            memcpy(row.obs,bref_obs_bits()+i*118,sizeof row.obs);
            if (write) {data[i]=row;continue;}
            auto& ref=data[i];
            ref_episodes+=ref.terminal!=0;
            bool changed=false,bad=false;
            for (int k=0;k<PAR_NUM_FIELDS;k++) {
                uint32_t a=par_field_bits(&ref.s,k),b=par_field_bits(&row.s,k);
                double x=a,y=b;
                if(k<8) {
                    x=par_field_float(&ref.s,k);
                    y=par_field_float(&row.s,k);
                    state.add(x,y);
                    if(step==T)last.add(x,y);
                }
                if (a==b) continue;
                field_diff[k]++;
                first.note(step,i,(int)af[i],k,x,y);
                changed=true;
                if (k>=8) {
                    bad=true;
                    first_discrete.note(step,i,(int)af[i],k,x,y);
                }
            }
            float a[]={ref.reward,ref.terminal,ref.score,ref.frames};
            float b[]={row.reward,row.terminal,row.score,row.frames};
            for(int k=0;k<4;k++) if(a[k]!=b[k]) {
                bad=true;
                first_discrete.note(step,i,(int)af[i],PAR_NUM_FIELDS+k,a[k],b[k]);
            }
            for(int k=0;k<118;k++) obs.add(number(ref.obs[k]),number(row.obs[k]));
            discrete+=bad;
            state_errors+=changed;
            feedback+=ref.reward!=row.reward;
            terminals+=ref.terminal!=row.terminal;
            if(lock) bref_set_state(i,&ref.s);
        }
        if (write) check(fwrite(data.data(),sizeof(Row),N,stdout)==N);
    }
    check(fgetc(actions)==EOF);
    fclose(actions);
    if(write) {
        const float* input=nullptr;
        int n=bref_trig_recorded(&input);
        check(n>0 && n<(1<<20));
        std::vector<float> x(input,input+n);
        std::sort(x.begin(),x.end());
        x.erase(std::unique(x.begin(),x.end()),x.end());
        n=(int)x.size();
        std::vector<float> s(n),c(n);
        for(int i=0;i<n;i++) {s[i]=sinf(x[i]);c[i]=cosf(x[i]);}
        FILE* out=fopen(argv[3],"wb");
        check(out && fwrite(&n,4,1,out)==1);
        for(auto v:{x.data(),s.data(),c.data()}) check(fwrite(v,4,n,out)==(size_t)n);
        check(!fclose(out) && !fflush(stdout));
    } else {
        check(getchar()==EOF);
        printf("{\"mode\":\"%s\",\"trig\":\"%s\",\"angles\":%d,\"sin_diff\":%d,\"cos_diff\":%d,\"misses\":%ld,"
               "\"steps\":%d,\"lanes\":%d,\"state_mismatch_steps\":%ld,\"discrete_mismatch_steps\":%ld,"
               "\"reward_mismatch_steps\":%ld,\"terminal_mismatch_steps\":%ld,\"episodes\":%ld,\"apple_episodes\":%ld,",
               argv[1],argv[2],angles,sin_diff,cos_diff,bref_trig_override_misses(),
               T,N,state_errors,discrete,feedback,terminals,episodes,ref_episodes);
        printf("\"state\":");state.print();
        printf(",\"observations\":");obs.print();
        printf(",\"last_state\":");last.print();
        printf(",\"first_state\":");first.print();
        printf(",\"first_discrete\":");first_discrete.print();
        printf(",\"field_mismatches\":{");
        for(int k=0;k<PAR_NUM_FIELDS;k++) printf("%s\"%s\":%ld",k?",":"",PAR_FIELDS[k].name,field_diff[k]);
        printf("}}\n");
    }
    bref_destroy();
}
